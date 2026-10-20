"""Read-only collection integrity checks, including pre/reset/frame pairing."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_table(directory, name):
    with (Path(directory)/(name+'.csv')).open(newline='') as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f'{name}: missing/duplicate header')
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f'{name}: empty table or malformed rows')
    return rows


def array(row, prefix):
    keys = [k for k in row if k.startswith(prefix+'_')]
    keys.sort(key=lambda k: tuple(int(x) for x in k[len(prefix)+1:].split('_')))
    return np.array([float(row[k]) for k in keys])


def check(directory):
    directory = Path(directory)
    metadata = json.loads((directory/'metadata.json').read_text())
    result = json.loads((directory/'result.json').read_text())
    tables = {}
    for name, count in result['table_rows'].items():
        rows = read_table(directory, name)
        if len(rows) != count:
            raise ValueError(f'{name}: row count differs from result')
        if 'host_monotonic_s' in rows[0]:
            stamps = np.array([float(r['host_monotonic_s']) for r in rows])
            if not np.isfinite(stamps).all() or np.any(np.diff(stamps) < 0):
                raise ValueError(f'{name}: nonmonotonic timestamps')
        tables[name] = rows
    controls = tables['control']
    for step, row in enumerate(controls):
        if int(row['step']) != step:
            raise ValueError('Noncontiguous policy steps')
        for name in ('obs', 'action', 'ref_q', 'measured_q', 'measured_dq'):
            value = array(row, name)
            if not len(value) or not np.isfinite(value).all():
                raise ValueError(f'{name}: missing/nonfinite required signal')
    if metadata['backend'] == 'isaaclab':
        posts = tables['post_physics']
        incomplete = len(controls)-len(posts)
        if incomplete != 0 and not (result['status']=='interrupted' and incomplete==1):
            raise ValueError('Unpaired control/post-physics samples')
        for before, after in zip(controls, posts):
            for key in ('step', 'episode', 'frame', 'cycle'):
                if before[key] != after[key]:
                    raise ValueError(f'Pre/post {key} mismatch')
            np.testing.assert_allclose(float(after['sim_time_s'])-float(before['sim_time_s']), metadata['control_dt'], atol=1e-10)
            np.testing.assert_array_equal(array(before, 'ref_q'), array(after, 'ref_q'))
            error = np.sqrt(np.mean((array(after, 'measured_q')-array(after, 'ref_q'))**2))
            np.testing.assert_allclose(error, float(after['joint_rms_rad']), atol=1e-7)
            components = [float(v) for k, v in after.items() if k.startswith('reward_')]
            if components:
                np.testing.assert_allclose(sum(components), float(after['reward']), atol=1e-6)
        for previous, following in zip(posts, controls[1:]):
            reset = previous['reset_after_sample'] == 'True'
            if int(following['episode']) != int(previous['episode'])+int(reset):
                raise ValueError('Episode transition mismatch')
            if not reset:
                np.testing.assert_array_equal(array(previous, 'measured_q'), array(following, 'measured_q'))
            elif int(following['episode_step']) != 0:
                raise ValueError('Reset did not restart the episode clock')
    else:
        feedback = tables['feedback']
        by_seq = {int(row['feedback_seq']):row for row in feedback}
        if len(by_seq) != len(feedback) or sorted(by_seq) != list(range(len(feedback))):
            raise ValueError('Native receive sequence is not unique/contiguous')
        for row in controls:
            sample = by_seq[int(row['feedback_seq'])]
            if float(sample['host_monotonic_s']) != float(row['feedback_host_monotonic_s']):
                raise ValueError('Feedback timestamp pairing mismatch')
            for field in ('measured_q', 'measured_dq', 'base_quat_w', 'gyro_b', 'accelerometer_b'):
                np.testing.assert_array_equal(array(sample, field), array(row, field))
        commands = tables['commands']
        if [int(row['publish_seq']) for row in commands] != list(range(len(commands))):
            raise ValueError('Publish sequence is not contiguous')
    timing = tables['timing']
    elapsed = np.array([float(row['control_elapsed_s']) for row in timing])
    overrun = np.array([float(row['overrun_s']) for row in timing])
    report = dict(status='integrity_passed', backend=metadata['backend'],
                run_status=result['status'], table_rows=result['table_rows'],
                policy_steps=len(controls),
                control_elapsed_ms=dict(zip(('mean','p50','p95','p99','max'),
                    [float(elapsed.mean()*1000), *map(float, np.percentile(elapsed,[50,95,99,100])*1000)])),
                overrun_steps=int((overrun>0).sum()), max_overrun_s=float(overrun.max()),
                caveat='Integrity checks do not establish physical accuracy or transport-level delivery.')
    if 'feedback' in tables:
        stamps = np.array([float(row['host_monotonic_s']) for row in tables['feedback']])
        intervals = np.diff(stamps)
        report['feedback_receive_interval_ms'] = dict(zip(('p50','p95','p99','max'), map(float,np.percentile(intervals,[50,95,99,100])*1000)))
        ticks = np.array([float(row['device_tick']) for row in tables['feedback']])
        if np.isfinite(ticks).all():
            report['device_tick_differences'] = {'zero_count':int((np.diff(ticks)==0).sum()),
                                                'negative_count':int((np.diff(ticks)<0).sum()),
                                                'max':float(np.diff(ticks).max()),
                                                'meaning':'Gap/duplicate indicators, not a proven packet-loss count'}
    if 'post_physics' in tables:
        posts = tables['post_physics']
        report['incomplete_final_control_steps'] = len(controls)-len(posts)
        report['termination_counts'] = {key:sum(r[key]=='True' for r in posts)
                                        for key in posts[0] if key.startswith('termination_') or key in ('failed','timeout')}
        report['reference_wraps'] = sum(int(b['cycle']) > int(a['cycle']) for a,b in zip(controls,controls[1:]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.directory), indent=2))


if __name__ == '__main__':
    main()
