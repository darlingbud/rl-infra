"""Shared SDK collection preparation; transport is never initialized here."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rl_infra.collection.recorder import sha256
from rl_infra.cli.sdk_validate import joint_maps, load_runtime, attach_foot_asset


def prepare(model, root, output, backend, duration, simulator=None):
    from omegaconf import OmegaConf
    from rl_infra.cli.sim2sim import prepare as inspect
    from rl_infra.config.collection import validate_collection
    from rl_infra.motions.loop import effective_loop, runtime_reference_arrays
    c, motion, asset, interface, _, parity = inspect(model, root)
    c = OmegaConf.merge(c, OmegaConf.load(root/'configs/validation/collection/go2_nominal.yaml'))
    c.collection.backend, c.collection.duration_s = backend, duration
    c.collection.output_dir = str(output)
    validate_collection(c)
    if c.action.kind != 'reference_residual':
        raise ValueError('SDK collection requires reference_residual action semantics')
    names = interface['joint_names']
    from rl_infra.policy.gains import resolve_gain
    joint_maps(names)
    if any(n in c.observation.actor_terms for n in ('motion_anchor_position', 'base_lin_vel')):
        raise ValueError('LowState cannot supply actor base position/linear velocity; refusing fake observations')
    loop = effective_loop(motion, c.motion.loop_mode, c.motion.loop_stationary_s, motion_config=c.motion)
    if loop['mode'] not in ('repeat', 'none') or any(loop.get('cycle_translation_w', [0, 0, 0])) or loop.get('cycle_yaw_rad', 0):
        raise ValueError('SDK collection requires a closed loop or a one-shot clip without cycle transforms')
    reference = runtime_reference_arrays(motion, loop)
    lower = np.array([asset['joints'][n]['lower'] for n in names])
    upper = np.array([asset['joints'][n]['upper'] for n in names])
    half = (upper-lower)*c.robot.soft_joint_limit_factor/2
    center = (upper+lower)/2
    runtime = dict(model=str(model), motion=str(root/c.motion.bundle),
                   observation=OmegaConf.to_container(c.observation, resolve=True), names=names,
                   base=reference['body_names'].tolist().index(asset['base_body_name']),
                   dt=interface['control_dt'],horizon_s=c.task.episode_length_s,
                   scale=interface['action']['scale'], kp=resolve_gain(c.robot.stiffness,names), kd=resolve_gain(c.robot.damping,names),
                   lower=(center-half).tolist(), upper=(center+half).tolist(),
                   action=OmegaConf.to_container(c.action, resolve=True),
                   parity_max_abs_error=parity, manifest_sha256=sha256(model/'export_manifest.json'),
                   motion_hashes=motion.hashes, loop=loop, foot_names=list(c.task.foot_names),
                   resolved_config=OmegaConf.to_container(c, resolve=True), policy_interface=interface,
                   backend=backend, duration_s=duration)
    runtime['action']['scale'] = interface['action']['scale']
    attach_foot_asset(runtime,c,asset,root)
    if backend == 'sdk_sim2sim':
        from rl_infra.collection.simulator_audit import audit
        if simulator is None:
            raise ValueError('SDK collection preparation requires the simulator binary path')
        runtime['simulator_audit'] = audit(simulator)
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output/'runtime_reference.npz', **reference)
    runtime['runtime_reference_sha256'] = sha256(output/'runtime_reference.npz')
    (output/'runtime.json').write_text(json.dumps(runtime, indent=2)+'\n')
    return output/'runtime.json'


def load(path):
    return load_runtime(path)


def target(reference_q, raw, c):
    from rl_infra.policy.actions import action_target
    if np.asarray(raw).shape != (12,) or not np.isfinite(raw).all():
        raise ValueError('Invalid policy output')
    return action_target(raw, reference_q, SimpleNamespace(**c['action']), c['lower'], c['upper'])


def reference_row(c, r, *, time_s):
    """Endpoint reference, interpolated at control time, not a frame counter."""
    from rl_infra.backends.mujoco.observations import sample
    base = c['base']
    feet = [r['body_names'].tolist().index(n) for n in c['foot_names']]
    contacts = [r['contact_names'].tolist().index(n) for n in c['foot_names']]
    def value(key):
        return sample(r[key],np.array([time_s]),1./float(r['fps']),
                      quaternion=key=='body_quat_w',discrete=key=='contact_state')[0]
    return dict(ref_q=value('joint_pos'), ref_dq=value('joint_vel'),
                ref_base_pos_w=value('body_pos_w')[base], ref_base_quat_w=value('body_quat_w')[base],
                ref_base_lin_vel_w=value('body_lin_vel_w')[base], ref_base_ang_vel_w=value('body_ang_vel_w')[base],
                ref_foot_pos_w=value('body_pos_w')[feet], ref_contact=value('contact_state')[contacts])


def feedback_row(message, order, seq, stamp, backend='real'):
    """Copy one DDS message; caller assigns receive sequence before publishing it."""
    motors = [message.motor_state[i] for i in order]
    row = dict(feedback_seq=seq, host_monotonic_s=stamp,
               device_tick=getattr(message, 'tick', np.nan),
               measured_q=np.array([m.q for m in motors]), measured_dq=np.array([m.dq for m in motors]),
               tau_est=np.array([m.tau_est for m in motors]),
               base_quat_w=np.array(message.imu_state.quaternion, dtype=float),
               gyro_b=np.array(message.imu_state.gyroscope, dtype=float),
               accelerometer_b=np.array(message.imu_state.accelerometer, dtype=float),
               foot_force_sdk=np.array(getattr(message, 'foot_force', [np.nan]*4), dtype=float),
               battery_voltage=getattr(message, 'power_v', np.nan),
               motor_temperature=np.array([getattr(m, 'temperature', np.nan) for m in motors]),
               motor_lost=np.array([getattr(m, 'lost', np.nan) for m in motors]),
               base_pos_w=np.full(3, np.nan), base_lin_vel_w=np.full(3, np.nan),
               foot_pos_w=np.full((4, 3), np.nan),
               reward=np.nan, failed=np.nan, timeout=np.nan, reset_after_sample=np.nan)
    row['valid'] = bool(all(np.isfinite(row[k]).all() for k in ('measured_q', 'measured_dq', 'base_quat_w', 'gyro_b', 'tau_est', 'accelerometer_b'))
                        and np.linalg.norm(row['base_quat_w']) > 1e-6)
    if backend == 'sdk_sim2sim':
        # The C++ bridge never populates these members. DDS default zero is not
        # a measured zero, and must not masquerade as hardware telemetry.
        row.update(foot_force_sdk=np.full(4, np.nan), battery_voltage=np.nan,
                   motor_temperature=np.full(12, np.nan), motor_lost=np.full(12, np.nan))
    return row


def metadata(c):
    import platform
    import onnxruntime
    return dict(backend=c['backend'], model_sha256=sha256(Path(c['model'])/'policy.onnx'),
                normalization_sha256=None, normalization='embedded in hashed ONNX model',
                motion_hashes=c['motion_hashes'], runtime_reference_sha256=c['runtime_reference_sha256'],
                resolved_config=c['resolved_config'], policy_interface=c['policy_interface'],
                joint_names=c['names'], foot_names=c['foot_names'], control_dt=c['dt'],
                requested_duration_s=c['duration_s'], loop=c['loop'],
                software_versions={'python':platform.python_version(), 'onnxruntime':onnxruntime.__version__},
                hardware_calibration=None,
                effective_randomization={'synthetic_noise':False, 'random_pushes':False, 'curriculum':False},
                signal_sources_units_frames={
                    'feedback':'SDK LowState, not chip raw; q rad, dq rad/s, tau_est Nm; quaternion wxyz',
                    'gyro_b':'SDK IMU gyroscope rad/s in IMU frame; mounting equivalence to base requires hardware calibration',
                    'accelerometer_b':'SDK IMU accelerometer m/s^2; not world kinematic acceleration',
                    'foot_force_sdk':'SDK order FR FL RR RL; platform sensor units; not a world 3D force vector',
                    'base_pos_w/foot_pos_w':'unavailable in LowState; NaN, not FK truth',
                    'reference':'runtime reference after shared loop processing; SI world coordinates',
                    'obs':'actual model input; normalization embedded in model'},
                clock_definitions={'host_monotonic_s':'host receive/record clock seconds',
                                   'device_tick':'raw LowState tick; clock origin/units unverified; never subtract from host time'},
                parity_max_abs_error=c['parity_max_abs_error'])
