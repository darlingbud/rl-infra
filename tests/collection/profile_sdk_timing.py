"""Local simulation diagnostic only; instrument a source copy, not production files.

Run with deploy Python, PYTHONPATH=.. Writes JSON probes after shutdown.
"""
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

from rl_infra.cli import collect_sdk


class Probe:
    def __init__(self):
        self.rows = []
        self.row = None

    def begin(self, step):
        self.row = {'step': step}
        self.wall = self.origin = time.perf_counter()
        self.cpu = self.cpu_origin = time.thread_time()

    def mark(self, name):
        wall, cpu = time.perf_counter(), time.thread_time()
        self.row[name+'_wall_ms'] = (wall-self.wall)*1000
        self.row[name+'_cpu_ms'] = (cpu-self.cpu)*1000
        self.wall, self.cpu = wall, cpu

    def end(self, deadline):
        self.row['total_wall_ms'] = (time.perf_counter()-self.origin)*1000
        self.row['total_cpu_ms'] = (time.thread_time()-self.cpu_origin)*1000
        self.row['deadline_late_ms'] = max(0., time.monotonic()-deadline)*1000
        self.rows.append(self.row)
        self.row = None


class TimedLock:
    def __init__(self, name, probe):
        self.lock = threading.Lock()
        self.name, self.probe = name, probe

    def __enter__(self):
        enabled = threading.current_thread() is threading.main_thread() and self.probe.row is not None
        start = time.perf_counter() if enabled else 0.
        self.lock.acquire()
        if enabled:
            self.probe.row[self.name+'_wait_ms'] = (time.perf_counter()-start)*1000
        return self

    def __exit__(self, *args):
        self.lock.release()


def child(args):
    if args.switch_interval is not None:
        sys.setswitchinterval(args.switch_interval)
    # Diagnostic-only worker variants: preserve producer snapshots and enqueue.
    # Drain intentionally throws records away; null still formats CSV but does
    # not write a disk file. Neither is a valid collection.
    from rl_infra.collection import recorder as recording
    recorder_class = recording.AsyncRecorder if args.legacy_async or args.worker != 'full' else recording.Recorder
    collect_sdk.Recorder = recorder_class
    worker_stats = {}

    def worker_mark(name, wall, cpu):
        item = worker_stats.setdefault(name, [0, 0., 0.])
        item[0] += 1
        item[1] += time.perf_counter()-wall
        item[2] += time.thread_time()-cpu

    worker_source = inspect.getsource(recording.AsyncRecorder._worker)
    import textwrap
    worker_source = textwrap.dedent(worker_source)
    worker_source = worker_source.replace('            row = flatten(values)',
        "            wall, cpu = time.perf_counter(), time.thread_time()\n"
        "            row = flatten(values)\n"
        "            worker_mark('flatten', wall, cpu)")
    worker_source = worker_source.replace('            entry[1].writerow(row)',
        "            wall, cpu = time.perf_counter(), time.thread_time()\n"
        "            entry[1].writerow(row)\n"
        "            worker_mark('csv_write', wall, cpu)")
    worker_source = worker_source.replace('                entry[0].flush()',
        "                wall, cpu = time.perf_counter(), time.thread_time()\n"
        "                entry[0].flush()\n"
        "                worker_mark('flush', wall, cpu)")
    if args.worker == 'null':
        worker_source = worker_source.replace("(self.directory/(table+'.csv')).open('x', newline='')",
                                               "open('/dev/null', 'w', newline='')")
    if args.worker == 'drain':
        worker_source = worker_source.replace('            row = flatten(values)',
            "            self.writer_discarded += 1\n            continue\n            row = flatten(values)")
    if args.worker == 'flatonly':
        worker_source = worker_source.replace("            worker_mark('flatten', wall, cpu)",
            "            worker_mark('flatten', wall, cpu)\n            self.writer_discarded += 1\n            continue")
    worker_scope = dict(vars(recording), worker_mark=worker_mark)
    exec(compile(worker_source, '<diagnostic CSV worker>', 'exec'), worker_scope)
    if recorder_class is recording.AsyncRecorder:
        recorder_class._worker = worker_scope['_worker']
    probe = Probe()
    source = inspect.getsource(collect_sdk.run)
    replacements = [
        ('state_lock, command_lock = threading.Lock(), threading.Lock()',
         "state_lock, command_lock = TimedLock('state_lock', probe), TimedLock('command_lock', probe)"),
        ("for step in range(math.ceil(c['duration_s']/c['dt'])):\n            start", "for step in range(math.ceil(c['duration_s']/c['dt'])):\n            probe.begin(step)\n            start"),
        ('            selected_at = time.monotonic()', "            probe.mark('read_state')\n            selected_at = time.monotonic()"),
        ("            raw = policy.run(None, {'observation_history':obs})[0][0]", "            probe.mark('observation')\n            raw = policy.run(None, {'observation_history':obs})[0][0]\n            probe.mark('onnx')"),
        ('            send(target, step)', "            probe.mark('target')\n            send(target, step)\n            probe.mark('send_target')"),
        ("            recorder.write('control', row)", "            probe.mark('record_prepare')\n            recorder.write('control', row)\n            probe.mark('record_enqueue')"),
        ('            time.sleep(max(0., tick-time.monotonic()))', "            probe.mark('timing_enqueue')\n            probe.end(tick)\n            time.sleep(max(0., tick-time.monotonic()))"),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError('Instrumentation anchor changed: '+old)
        source = source.replace(old, new)
    scope = dict(vars(collect_sdk), probe=probe, TimedLock=TimedLock)
    exec(compile(source, '<diagnostic collect_sdk.run>', 'exec'), scope)
    outcome = 'error'
    try:
        scope['run'](SimpleNamespace(runtime=args.runtime, simulator=args.simulator,
                                    dry_run=False, stand_time=3., stand_kp=collect_sdk.STAND_PD[0],
                                    stand_kd=collect_sdk.STAND_PD[1], benchmark_discard=args.discard))
        outcome = 'completed'
    finally:
        keys = sorted(set().union(*(row.keys() for row in probe.rows)) - {'step'}) if probe.rows else []
        stats = {}
        for key in keys:
            values = np.array([row.get(key, 0.) for row in probe.rows])
            stats[key] = dict(mean=float(values.mean()), p99=float(np.percentile(values, 99)), max=float(values.max()))
        report = dict(status=outcome, discard=args.discard, samples=len(probe.rows),
                      worker=args.worker, worker_stats_count_wall_s_cpu_s=worker_stats,
                      recorder_class=recorder_class.__name__,
                      switch_interval_s=sys.getswitchinterval(), stats=stats,
                      work_over_20ms=sum(row['total_wall_ms'] > 20 for row in probe.rows),
                      deadline_misses=sum(row['deadline_late_ms'] > 0 for row in probe.rows),
                      caveat='Instrumented wall times include scheduling; wall minus main-thread CPU is not a GIL attribution. ONNX worker CPU is excluded from main-thread CPU.',
                      rows=probe.rows)
        (args.runtime.parent/'timing_profile.json').write_text(json.dumps(report, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path)
    parser.add_argument('--simulator', type=Path,
                        default=(Path(os.environ['SIM2REAL_UNITREE_MUJOCO'])
                                 if os.environ.get('SIM2REAL_UNITREE_MUJOCO') else None),
                        help='unitree_mujoco 可执行文件（也可用 SIM2REAL_UNITREE_MUJOCO；仿真器不在本仓库内）')
    parser.add_argument('--discard', action='store_true')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--worker', choices=('full', 'null', 'drain', 'flatonly'), default='full')
    parser.add_argument('--switch-interval', type=float)
    parser.add_argument('--isolation', action='store_true')
    parser.add_argument('--legacy-async', action='store_true', help='Explicit old writer, diagnostic only')
    args = parser.parse_args()
    if args.runtime:
        child(args)
        return
    if args.model is None or args.output is None:
        parser.error('Parent mode requires --model and --output')
    root = Path(__file__).resolve().parents[2]
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [('baseline_1', True, 'full', .005), ('full_1', False, 'full', .005),
             ('full_2', False, 'full', .005), ('baseline_2', True, 'full', .005)]
    if args.isolation:
        cases = [('full_5ms_1', False, 'full', .005), ('null_5ms', False, 'null', .005),
                 ('drain_5ms', False, 'drain', .005), ('full_1ms', False, 'full', .001),
                 ('full_5ms_2', False, 'full', .005)]
    for case, discard, worker, interval in cases:
        directory = args.output/case
        prepare = [str(Path.home()/'miniconda3/envs/m2kdr/bin/python'), '-m', 'rl_infra.cli.collect_sdk',
                   'prepare', str(args.model.resolve()), '--project-root', str(root), '--output', str(directory),
                   '--duration', '30' if args.isolation else '60', '--simulator', str(args.simulator)]
        run = [sys.executable, str(Path(__file__).resolve()), '--runtime', str(directory/'runtime.json'),
               '--simulator', str(args.simulator), '--worker', worker, '--switch-interval', str(interval)] + (['--discard'] if discard else [])
        if args.legacy_async or args.isolation:
            run += ['--legacy-async']
        print('START '+case, flush=True)
        with (args.output/(case+'.log')).open('w') as stream:
            subprocess.run(prepare, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=90)
            subprocess.run(run, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=120)
        report = json.loads((directory/'timing_profile.json').read_text())
        print(json.dumps(dict(case=case, samples=report['samples'], stats=report['stats'],
                              deadline_misses=report['deadline_misses'], work_over_20ms=report['work_over_20ms'])), flush=True)


if __name__ == '__main__':
    main()
