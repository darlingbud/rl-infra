"""Measured rollout bundles and explicit reference retiming; no simulator imports."""
import copy
import math
from pathlib import Path
import json

import numpy as np

from rl_infra.environment.motion.validation import inspect_motion, validate_arrays
from rl_infra.environment.robot.robot_asset import sha256, check_motion_asset, contained


def rate_label(rate):
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError('Reference rate must be positive and finite')
    return f'{rate:.6g}'.replace('.', 'p')


def save_bundle(output, arrays, manifest):
    """Write a fresh bundle after structural checks, never modify a source asset."""
    output = Path(output)
    manifest = copy.deepcopy(manifest)
    manifest['arrays'] = {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in arrays.items()}
    validate_arrays(arrays, manifest)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/'motion.npz', **arrays)
    manifest['files'] = {'motion.npz': {'sha256': sha256(output/'motion.npz')}}
    (output/'motion_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    return inspect_motion(output)


def retime_reference(source, output, rate):
    """Change reference cadence at the original fixed sample rate, not physics dt.

    Snap duration to the sample grid and document the effective rate. This is a
    new evaluation reference, NOT a measured expert demonstration.
    """
    from rl_infra.backends.mujoco.observations import sample
    label = rate_label(rate)
    motion = inspect_motion(source)
    if motion.manifest['profile'] != 'training' or motion.manifest['loop']['mode'] != 'none':
        raise ValueError('Retiming currently requires one non-looping training reference')
    a = motion.arrays
    if any(k.startswith('ext_') for k in a):
        raise ValueError('Extra arrays need explicit retiming semantics')
    fps = float(a['fps'])
    steps = max(1, round(float(a['timestamps'][-1])/rate*fps))
    duration = steps/fps
    effective = float(a['timestamps'][-1])/duration
    times = np.minimum(np.arange(steps+1)/fps*effective, a['timestamps'][-1])
    # Keep exact endpoints despite floating-point floor/ceil boundaries.
    times[-1] = a['timestamps'][-1]
    arrays = {k: v.copy() for k, v in a.items() if k in ('joint_names', 'body_names', 'contact_names', 'fps')}
    arrays['timestamps'] = np.arange(steps+1, dtype=np.float64)/fps
    for k in ('joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w', 'contact_state'):
        v = sample(a[k], times, 1/fps, quaternion=k == 'body_quat_w', discrete=k == 'contact_state')
        if k in ('joint_vel', 'body_lin_vel_w', 'body_ang_vel_w'):
            v = v*effective
        arrays[k] = v.astype(a[k].dtype)
    m = copy.deepcopy(motion.manifest)
    m['motion_id'] += '_reference_rate_'+label
    m['revision'] = 'retimed-v1'
    original_sampling = copy.deepcopy(m['sampling'])
    m['sampling'].update(frames=steps+1, span_s=duration)
    m.pop('events', None)  # Source event indexes do not survive resampling.
    m['contacts']['unknown_count'] = int((arrays['contact_state'] == -1).sum())
    parameters = dict(requested_rate=rate, effective_rate=effective, physics_and_control_dt_unchanged=True,
                      velocity_fields_scaled=True, contact_resampling='zero-order hold',
                      scope='evaluation reference only; not measured expert motion', source_events='omitted')
    m['provenance'] = dict(inputs=[dict(path=str(Path(source).resolve()/'motion.npz'), sha256=motion.hashes['motion.npz'])],
                           generator=dict(name='rl-infra-reference-retime', version='1.0'), parameters=parameters,
                           seed=None, parent=dict(motion_id=motion.manifest['motion_id'], revision=motion.manifest['revision'],
                                                  manifest_sha256=motion.hashes['motion_manifest.json']))
    m['processing'].append(dict(operation='reference_retime', tool='rl_infra', version='1.0', parameters=parameters,
                                input_sampling=original_sampling, output_sampling=copy.deepcopy(m['sampling'])))
    return save_bundle(output, arrays, m), effective


def write_expert(output, rows, reference, asset_path, provenance):
    """Export actual link states; do not replace measured motion with reference/FK."""
    from rl_infra.environment.robot.kinematics import reference_fk_report
    a = reference.arrays
    fps = float(a['fps'])
    arrays = dict(timestamps=np.arange(len(rows), dtype=np.float64)/fps,
                  fps=np.array(fps, dtype=np.float64),
                  joint_names=a['joint_names'].copy(), body_names=a['body_names'].copy(),
                  contact_names=a['contact_names'].copy())
    for key in ('joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w'):
        arrays[key] = np.asarray([r[key] for r in rows], dtype=np.float32)
    q = arrays['body_quat_w']
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    for i in range(1, len(q)):
        q[i] *= np.where((q[i]*q[i-1]).sum(-1, keepdims=True) < 0, -1., 1.)
    arrays['contact_state'] = np.asarray([r['contact_state'] for r in rows], dtype=np.int8)
    m = copy.deepcopy(reference.manifest)
    m['motion_id'] = provenance['motion_id']
    m['revision'] = 'physx-rollout-v1'
    m['sampling'].update(frames=len(rows), span_s=float(arrays['timestamps'][-1]))
    m['loop'] = {'mode': 'none'}
    m.pop('events', None)
    m['contacts'].update(source='PhysX contact sensor', method='force magnitude threshold',
                         parameters=dict(threshold_n=5., initial_sample='unknown before first physics step'),
                         unknown_count=int((arrays['contact_state'] == -1).sum()))
    m['provenance'] = dict(inputs=provenance['inputs'], generator=dict(name='rl-infra-record-expert', version='1.0'),
                           parameters=provenance['parameters'], seed=provenance['seed'],
                           parent=dict(motion_id=reference.manifest['motion_id'], revision=reference.manifest['revision'],
                                       manifest_sha256=reference.hashes['motion_manifest.json']))
    m['processing'].append(dict(operation='measured_policy_rollout', tool='rl_infra', version='1.0',
                                parameters=dict(backend='isaaclab', poses='measured links, not reference or reconstructed FK',
                                                velocities='PhysX link-origin velocities; world frame', automatic_resets_included=False),
                                input_sampling=reference.manifest['sampling'], output_sampling=copy.deepcopy(m['sampling'])))
    result = save_bundle(output, arrays, m)
    asset = json.loads(Path(asset_path).read_text())
    report = check_motion_asset(result, Path(asset_path))
    fk = reference_fk_report(result, contained(Path(asset_path).parent, asset['entrypoint']), .005, .02)
    report['checks']['kinematics'] = 'passed'
    report.update(status='passed', training_ready=True, kinematics=fk,
                  scope='One complete deterministic nominal rollout; no real-robot or robustness guarantee.')
    (Path(output)/'validation.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return result, report


class ExpertObserver:
    """Capture terminal states before DirectRLEnv automatically resets an episode."""
    def __init__(self, env, body_names, contact_names):
        self.bodies = [env.robot.body_names.index(n) for n in body_names]
        self.contacts = [env.foot_contact.body_names.index(n) for n in contact_names]
        self.rows = []
        self.failed = self.timeout = False
        self.reasons = []

    def capture(self, env, initial=False):
        def cpu(t):
            return t[0].detach().cpu().numpy().copy()
        d = env.robot.data
        row = dict(joint_pos=cpu(d.joint_pos[:, env.joint_ids]), joint_vel=cpu(d.joint_vel[:, env.joint_ids]),
                   body_pos_w=cpu(d.body_link_pos_w[:, self.bodies]-env.scene.env_origins[:, None, :]),
                   body_quat_w=cpu(d.body_link_quat_w[:, self.bodies]),
                   body_lin_vel_w=cpu(d.body_link_lin_vel_w[:, self.bodies]),
                   body_ang_vel_w=cpu(d.body_link_ang_vel_w[:, self.bodies]),
                   contact_state=(np.full(len(self.contacts), -1, np.int8) if initial else
                                  (np.linalg.norm(cpu(env.foot_contact.data.net_forces_w[:, self.contacts]), axis=-1)>5.).astype(np.int8)))
        self.rows.append(row)

    def post_physics(self, env, reward, components):
        self.capture(env)
        self.failed = bool(env._metric_failed[0])
        self.timeout = bool(env._metric_timeout[0])
        self.reasons = [k for k, v in env._termination_reasons.items() if bool(v[0])]
