"""Summarize the completed local acceptance cases; fails if any is missing."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--isaac-final', type=Path, help='Explicit newer final-run evidence, preserving old runs')
    parser.add_argument('--isaac-interrupt', type=Path, help='Explicit newer interrupt evidence, preserving failed runs')
    args = parser.parse_args()
    report = {}
    for backend in ('sdk', 'isaac'):
        comparisons = {}
        for kind in ('final', 'baseline', 'interrupt'):
            case = args.directory/(backend+'_'+kind)
            if backend == 'isaac' and kind == 'final' and args.isaac_final:
                case = args.isaac_final
            if backend == 'isaac' and kind == 'interrupt' and args.isaac_interrupt:
                case = args.isaac_interrupt
            data = case/'collection' if backend == 'isaac' else case/'collection/data'
            result = json.loads((data/'result.json').read_text())
            process = json.loads((case/'process_result.json').read_text())
            if result['status'] != ('interrupted' if kind=='interrupt' else 'completed'):
                raise ValueError(f'{case}: unexpected status')
            if result['queue_dropped_samples'] or result['writer_error']:
                raise ValueError(f'{case}: writer lost samples')
            with (data/'timing.csv').open() as stream:
                timing = list(csv.DictReader(stream))
            elapsed = np.array([float(r['control_elapsed_s']) for r in timing])*1000
            overrun = np.array([float(r['overrun_s']) for r in timing])
            if kind != 'interrupt' and len(timing) != 3000:
                raise ValueError('Expected 60 seconds / 3000 steps')
            row = dict(steps=len(timing), elapsed_mean_ms=float(elapsed.mean()),
                       evidence_directory=str(case),
                       elapsed_p99_ms=float(np.percentile(elapsed,99)), overrun_steps=int((overrun>0).sum()),
                       max_overrun_s=float(overrun.max()), wall_seconds=result['wall_seconds'],
                       queue_peak=result['queue_peak'], process_exit_code=process['exit_code'])
            if kind != 'baseline':
                numerical = json.loads((case/'verification.json').read_text())
                if numerical['status'] != 'numerical_replay_passed':
                    raise ValueError('Numerical replay did not pass')
                row['replay'] = numerical
            comparisons[kind] = row
        comparisons['recording_increment_mean_ms'] = comparisons['final']['elapsed_mean_ms']-comparisons['baseline']['elapsed_mean_ms']
        report[backend] = comparisons
    real = args.directory/'real_offline'
    if json.loads((real/'process_result.json').read_text())['exit_code'] != 0:
        raise ValueError('Real offline preflight failed')
    if '"DDS_initialized": false' not in (real/'stdout.log').read_text():
        raise ValueError('Missing offline-only evidence')
    report['real'] = {'offline_preflight':'passed', 'hardware_test':'not performed; operator responsibility'}
    report['baseline_scope'] = 'Same capture and policy path, records discarded before enqueue; isolates incremental queue/serialization/I/O effects, not all instrumentation cost. One run each, not a statistically controlled benchmark.'
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
