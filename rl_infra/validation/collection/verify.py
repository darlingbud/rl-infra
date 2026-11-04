"""Reconstruct observations/references and rerun the actual exported policy."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rl_infra.validation.collection.check import read_table, array, check
from rl_infra.validation.collection.recorder import sha256


def verify(directory, model, root):
    from rl_infra.validation.collection.reference import reference_row
    from rl_infra.environment.robot.robot_asset import resolve_asset
    from rl_infra.backends.mujoco.observations import ActorObservation
    from rl_infra.environment.motion.validation import inspect_motion
    from rl_infra.environment.motion.loop import effective_loop, runtime_reference_arrays
    from rl_infra.learning.action.numpy import action_target, select_baseline
    report = check(directory)
    metadata = json.loads((directory/'metadata.json').read_text())
    c = metadata['resolved_config']
    motion = inspect_motion(root/c['motion']['bundle'])
    if motion.hashes != metadata['motion_hashes']:
        raise ValueError('Reference bundle changed')
    loop = effective_loop(motion, c['motion']['loop_mode'], c['motion']['loop_stationary_s'], motion_config=c['motion'])
    r = runtime_reference_arrays(motion, loop)
    asset = resolve_asset(root/c['robot']['asset_manifest'])
    names = metadata['joint_names']
    if names != r['joint_names'].tolist():
        raise ValueError('Joint order differs from reference')
    base = r['body_names'].tolist().index(asset['base_body_name'])
    feet = [r['body_names'].tolist().index(n) for n in metadata['foot_names']]
    lower = np.array([asset['joints'][n]['lower'] for n in names])
    upper = np.array([asset['joints'][n]['upper'] for n in names])
    half = (upper-lower)*c['robot']['soft_joint_limit_factor']/2
    center = (upper+lower)/2
    action_config = SimpleNamespace(**c['action'])
    from rl_infra.learning.action.scale import resolve_scale
    action_config.scale = resolve_scale(action_config.scale, names)
    builder = ActorObservation(SimpleNamespace(**c['observation']), r, names,action_config=action_config,
        control_dt=metadata['control_dt'],horizon_s=c['task']['episode_length_s'],base_index=base,
        periodic=loop['mode']=='repeat',continuous=metadata['backend']!='isaaclab')
    controls = read_table(directory, 'control')
    posts = read_table(directory, 'post_physics') if metadata['backend'] == 'isaaclab' else controls
    raw = np.zeros(12, np.float32)
    target = action_target(raw, select_baseline(r['joint_pos'][0],action_config,robot_standing=c['robot'].get('standing_joint_pos'),initial_reference=r['joint_pos'][0]), action_config, center-half, center+half)
    previous_episode = None
    observation_error = target_error = reference_error = 0.
    for index, row in enumerate(controls):
        post = posts[index] if index < len(posts) else None
        step, episode = int(row['episode_step']), int(row['episode'])
        if episode != previous_episode:
            builder.reset(start_phase_s=float(row['start_phase_s']))
            raw = np.zeros(12, np.float32)
        previous_episode = episode
        reference_time = float(builder.times(step,[1])[0])
        np.testing.assert_allclose(float(row['reference_time_s']),reference_time,atol=2e-6)
        refs = reference_row(dict(base=base,foot_names=metadata['foot_names']),r,time_s=reference_time)
        for name, expected in refs.items():
            actual = array(row, name)
            delta = np.max(np.abs(actual-expected.reshape(-1)))
            reference_error = max(reference_error, float(delta))
            np.testing.assert_allclose(actual, expected.reshape(-1), atol=1e-6, rtol=1e-6)
        quat = array(row, 'base_quat_w')
        quat /= np.linalg.norm(quat)
        dq = array(row,'actor_filtered_dq') if metadata['backend']=='real' else array(row,'measured_dq')
        rebuilt = builder.build(step=step,base_quat=quat,omega_body=array(row,'gyro_b'),
                                q=array(row,'measured_q'),dq=dq,raw=raw)[0]
        observed = array(row, 'obs')
        observation_error = max(observation_error, float(np.max(np.abs(rebuilt-observed))))
        np.testing.assert_allclose(rebuilt, observed, atol=2e-5, rtol=1e-5)
        raw = array(row, 'action').astype(np.float32)
        target = action_target(raw, select_baseline(builder.target_reference(step),action_config,robot_standing=c['robot'].get('standing_joint_pos'),initial_reference=r['joint_pos'][0]), action_config, center-half, center+half)
        if post is not None:
            actual_target = array(post, 'target_q')
            target_error = max(target_error, float(np.max(np.abs(target-actual_target))))
            np.testing.assert_allclose(target, actual_target, atol=1e-6, rtol=1e-6)
    model_path = model/('policy.pt' if (model/'policy.pt').exists() else 'policy.onnx')
    if sha256(model_path) != metadata['model_sha256']:
        raise ValueError('Verification policy is not the recorded model')
    observations = np.stack([array(row, 'obs') for row in controls]).astype(np.float32)
    expected = np.stack([array(row, 'action') for row in controls])
    if model_path.suffix == '.pt':
        import torch
        policy = torch.jit.load(str(model_path), map_location='cpu').eval()
        with torch.inference_mode():
            actual = np.concatenate([policy(torch.from_numpy(batch)).numpy() for batch in np.array_split(observations, max(1, len(controls)//64))])
    else:
        import onnxruntime as ort
        options = ort.SessionOptions(); options.intra_op_num_threads = 1
        policy = ort.InferenceSession(str(model_path), options, providers=['CPUExecutionProvider'])
        actual = policy.run(None, {'observation_history': observations})[0]
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=1e-4)
    report.update(status='numerical_replay_passed', verified_rows=len(controls),
                  max_observation_abs_error=observation_error, max_reference_abs_error=reference_error,
                  max_target_abs_error=target_error, max_policy_abs_error=float(np.max(np.abs(actual-expected))))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.model, args.project_root), indent=2))


if __name__ == '__main__':
    main()
