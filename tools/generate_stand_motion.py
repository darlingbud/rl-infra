"""Generate a ten-second static Go2 stand and register it as a training bundle."""
import json
from pathlib import Path

import numpy as np

from rl_infra.environment.robot.kinematics import forward
from rl_infra.environment.robot.robot_asset import contained, resolve_asset
from rl_infra.environment.motion.prepare_npz import prepare_npz, sphere_contact_points
from rl_infra.environment.motion.validation import inspect_motion


def main():
    root = Path(__file__).resolve().parents[1]
    asset_path = root / 'assets/robots/go2/isaaclab/asset_manifest.json'
    output = root / 'assets/motions/go2_stand_10s'
    source = root / 'imports/motions/go2_stand_10s/source.npz'
    if output.exists() or source.exists():
        raise FileExistsError('Refusing to overwrite existing stand trajectory')
    asset = resolve_asset(asset_path)
    urdf = contained(asset_path.parent, asset['entrypoint'])
    names = list(asset['joint_sdk_names'])
    angles = {'hip_joint': 0.0, 'thigh_joint': 0.78, 'calf_joint': -1.43}
    q = np.array([[next(value for suffix, value in angles.items()
                        if name.endswith('_' + suffix)) for name in names]], dtype=np.float64)
    quat = np.array([[1.0, 0.0, 0.0, 0.0]])
    base = np.zeros((1, 3))
    poses = forward(urdf, asset['base_body_name'], base, quat, names, q)
    bottoms, _ = sphere_contact_points(urdf, poses, asset['contacts'])
    heights = bottoms[0, :, 2]
    if np.ptp(heights) > 1e-6:
        raise ValueError('Static pose does not put all four feet on the same plane')
    base[0, 2] = -heights.mean()
    frames, fps = 501, 50.0
    source.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(source, timestamps=np.arange(frames, dtype=np.float64) / fps,
                        fps=np.array(fps), joint_names=np.asarray(names),
                        joint_pos=np.repeat(q, frames, axis=0),
                        base_pos_w=np.repeat(base, frames, axis=0),
                        base_quat_w=np.repeat(quat, frames, axis=0),
                        contact_names=np.asarray([p['name'] for p in asset['contacts']]),
                        contact_state=np.ones((frames, 4), dtype=np.int8))
    prepare_npz(source, asset_path, output, adapter='canonical', fps=fps,
                motion_id='go2_stand_10s', revision='generated-v1',
                quaternion_order='wxyz', contacts_mode='preserve', loop='repeat')
    finalize_loop(output)
    motion = inspect_motion(output)
    for key in ('joint_pos', 'body_pos_w', 'body_quat_w'):
        np.testing.assert_array_equal(motion.arrays[key],
                                      np.repeat(motion.arrays[key][:1], frames, axis=0))
    for key in ('joint_vel', 'body_lin_vel_w', 'body_ang_vel_w'):
        np.testing.assert_array_equal(motion.arrays[key], np.zeros_like(motion.arrays[key]))
    assert np.all(motion.arrays['contact_state'] == 1)
    print(json.dumps({'output': str(output), 'frames': frames, 'fps': fps,
                      'span_s': float(motion.arrays['timestamps'][-1]),
                      'base_height_m': float(base[0, 2]), 'checks': 'passed'}, indent=2))


def finalize_loop(output):
    # The 501st sample is the endpoint at 10 s; exclude it from the 500-frame loop.
    path = output / 'motion_manifest.json'
    manifest = json.loads(path.read_text())
    manifest['loop'].update(end_frame_exclusive=500, period_s=10.0,
                            source_endpoint_included=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    motion = inspect_motion(output)
    path = output / 'validation.json'
    report = json.loads(path.read_text())
    report['hashes'] = motion.hashes
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
