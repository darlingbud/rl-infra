"""Explicit local-only acceptance driver. Never executes the physical controller.

Run using env_isaaclab Python; each SDK verification subprocess uses m2kdr.
Evidence directories are exclusive and contain actual argv, logs and reports.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('isaac_final', 'sdk_final', 'isaac_baseline', 'sdk_baseline', 'isaac_interrupt', 'sdk_interrupt', 'real_offline'))
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stop-signal', choices=('SIGINT', 'SIGTERM'), default='SIGINT')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    backend = args.case.split('_')[0]
    entry = {'isaac':'collect_isaaclab.sh', 'sdk':'collect_sdk.sh', 'real':'collect_real.sh'}[backend]
    command = ['bash', str(root/'scripts'/entry), str(args.model.resolve()), '--output', str(output/'collection')]
    command += ['--dry-run'] if backend == 'real' else ['--duration', '60']
    if backend == 'isaac':
        command += ['--headless']
    if args.case.endswith('baseline'):
        command += ['--benchmark-discard']
    (output/'invocation.json').write_text(json.dumps({'argv':command, 'cwd':str(root)}, indent=2)+'\n')
    data = output/'collection' if backend == 'isaac' else output/'collection/data'
    started = time.monotonic()
    interrupted = False
    with (output/'stdout.log').open('w') as stream:
        process = subprocess.Popen(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                if args.case.endswith('interrupt') and not interrupted:
                    # Memory mode has no CSV until shutdown. The one-time marker
                    # is emitted only after 64 committed timing samples.
                    buffered = '[collection] 64 control samples buffered' in (output/'stdout.log').read_text(errors='replace')
                    legacy_flushed = (data/'timing.csv').exists() and (data/'timing.csv').stat().st_size > 100
                    if buffered or legacy_flushed:
                        os.killpg(process.pid, getattr(signal, args.stop_signal))
                        interrupted = True
                if time.monotonic()-started > 600:
                    raise TimeoutError('Local validation exceeded 600 seconds')
                time.sleep(.1)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    outcome = dict(exit_code=process.returncode, wall_seconds=time.monotonic()-started,
                   sent_sigint=interrupted and args.stop_signal == 'SIGINT',
                   sent_signal=args.stop_signal if interrupted else None)
    (output/'process_result.json').write_text(json.dumps(outcome, indent=2)+'\n')
    if backend == 'real':
        if process.returncode != 0:
            raise RuntimeError('Offline preflight failed; inspect stdout.log')
        return
    result = json.loads((data/'result.json').read_text())
    expected = 'interrupted' if args.case.endswith('interrupt') else 'completed'
    if result['status'] != expected:
        raise AssertionError((result['status'], expected))
    if not interrupted and process.returncode != 0:
        raise RuntimeError('Collection process failed')
    if args.case.endswith('baseline'):
        if result['table_rows'].get('timing') != 3000:
            raise AssertionError('Baseline did not reach 60 seconds')
        return
    python = sys.executable if backend == 'isaac' else str(Path.home()/'miniconda3/envs/m2kdr/bin/python')
    model = args.model.resolve() if backend == 'isaac' else Path(str(args.model.resolve())+'_onnx')
    env = dict(os.environ, PYTHONPATH=str(root/'src'))
    verify = [python, '-m', 'sim2real.collection.verify', str(data), '--model', str(model), '--project-root', str(root)]
    with (output/'verification.json').open('w') as stream:
        subprocess.run(verify, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
