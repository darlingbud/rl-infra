"""Prepare base + joint references for the minimal task, without foot FK."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from rl_infra.environment.robot.robot_asset import check_motion_asset, sha256
from rl_infra.environment.motion.validation import inspect_motion, validate_arrays, require, MotionInspection


def derivative(values, dt, periodic):
    if periodic:
        return (np.roll(values, -1, axis=0) - np.roll(values, 1, axis=0)) / (2*dt)
    return np.gradient(values, dt, axis=0, edge_order=2 if len(values) > 2 else 1)


def angular_velocity(quats, dt, periodic):
    """World angular velocity from relative rotations, never quaternion derivatives."""
    if periodic:
        left, right = np.roll(quats, 1, axis=0), np.roll(quats, -1, axis=0)
        span = np.full(len(quats), 2*dt)
    else:
        left, right = quats[np.maximum(np.arange(len(quats))-1, 0)], quats[np.minimum(np.arange(len(quats))+1, len(quats)-1)]
        span = np.full(len(quats), 2*dt)
        span[[0,-1]] = dt
    # right * inverse(left), a world-frame rotation increment.
    a, b = right[:, :1], right[:, 1:]
    c, d = left[:, :1], -left[:, 1:]
    delta = np.concatenate((a*c - np.sum(b*d, axis=-1, keepdims=True), a*d+c*b+np.cross(b,d)), axis=-1)
    delta *= np.where(delta[:, :1] < 0, -1, 1)
    size = np.linalg.norm(delta[:, 1:], axis=-1)
    angle = 2*np.arctan2(size, delta[:, 0])
    factor = np.divide(angle, size, out=np.full_like(size, 2.), where=size > 1e-12)
    return delta[:, 1:] * (factor/span)[:, None]


def prepare(source, asset_path, output):
    original = inspect_motion(source)
    check_motion_asset(original, asset_path)
    require(original.manifest['profile'] == 'source', 'profile', 'expected source package')
    m, a = copy.deepcopy(original.manifest), original.arrays
    require(m['sampling']['mode'] == 'uniform', 'sampling', 'minimal preparer requires uniform input; resample explicitly first')
    periodic = m['loop']['mode'] == 'repeat'
    count, fps = len(a['timestamps']), m['sampling']['fps']
    if periodic:
        loop = m['loop']
        require(loop['start_frame'] == 0 and loop['end_frame_exclusive'] == count,
                'loop', 'minimal task supports whole-clip loops only')
        require(loop['cycle_translation_w'] == [0,0,0] and loop['cycle_yaw_rad'] == 0,
                'loop', 'moving/turning cycle transforms not implemented')
        if loop['source_endpoint_included']:
            for key in ('joint_pos', 'base_pos_w', 'base_quat_w'):
                require(np.allclose(a[key][0], a[key][-1], atol=1e-5, rtol=0), key, 'duplicate endpoint mismatch')
            count -= 1
        require(count >= 3, 'loop', 'at least three unique periodic samples required')
        require(np.isclose(loop['period_s'], count/fps, atol=1e-8, rtol=1e-6), 'loop.period_s', 'sample count / fps mismatch')
        loop['end_frame_exclusive'] = count
    q = np.asarray(a['joint_pos'][:count], dtype=np.float64)
    base = np.asarray(a['base_pos_w'][:count], dtype=np.float64)
    quat = np.asarray(a['base_quat_w'][:count], dtype=np.float64)
    arrays = {
        'timestamps': np.arange(count, dtype=np.float64)/fps, 'fps': np.array(fps, dtype=np.float64),
        'joint_names': a['joint_names'].copy(), 'joint_pos': q.astype(np.float32),
        'joint_vel': derivative(q, 1/fps, periodic).astype(np.float32),
        'body_names': np.array([m['base_body_name']]), 'body_pos_w': base[:, None].astype(np.float32),
        'body_quat_w': quat[:, None].astype(np.float32),
        'body_lin_vel_w': derivative(base, 1/fps, periodic)[:, None].astype(np.float32),
        'body_ang_vel_w': angular_velocity(quat, 1/fps, periodic)[:, None].astype(np.float32),
        'contact_names': a['contact_names'].copy(), 'contact_state': a['contact_state'][:count].copy(),
    }
    m['profile'], m['revision'] = 'training', output.name
    m['sampling'].update(frames=count, span_s=float(arrays['timestamps'][-1]))
    m['contacts']['unknown_count'] = int((arrays['contact_state'] == -1).sum())
    m['provenance']['parent'] = {'motion_id': original.manifest['motion_id'], 'revision': original.manifest['revision'],
                               'manifest_sha256': original.hashes['motion_manifest.json']}
    m['provenance']['generator'] = {'name': 'sim2real-prepare-joint-reference', 'version': '0.1.0'}
    m['processing'].append({'operation': 'joint_reference_derivatives', 'tool': 'rl_infra', 'version': '0.1.0',
                            'parameters': {'dt': 1/fps, 'periodic': periodic, 'fk': False,
                                           'joint_derivative': 'central; one-sided ends if nonperiodic',
                                           'angular_derivative': 'world relative rotation', 'filter': 'none',
                                           'dropped_duplicate_endpoint': count != len(a['timestamps'])},
                            'input_sampling': original.manifest['sampling'], 'output_sampling': m['sampling'].copy()})
    # Preserve source semantic events only if their exact sampled time survives.
    for event in m.get('events', []):
        require(event['time_s'] <= arrays['timestamps'][-1], 'events', 'endpoint event must be explicitly remapped before preparation')
    m['arrays'] = {key: {'shape': list(value.shape), 'dtype': str(value.dtype)} for key,value in arrays.items()}
    validate_arrays(arrays, m)
    check_motion_asset(MotionInspection(arrays, m, {}), asset_path)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/'motion.npz', **arrays)
    m['files']['motion.npz']['sha256'] = sha256(output/'motion.npz')
    (output/'motion_manifest.json').write_text(json.dumps(m, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    result = check_motion_asset(inspect_motion(output), asset_path)
    result['scope'] = 'Base/joint reference preparation only; no foot FK, contact geometry or dynamics certification.'
    (output/'validation.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--asset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.source, args.asset, args.output), indent=2))


if __name__ == '__main__':
    main()
