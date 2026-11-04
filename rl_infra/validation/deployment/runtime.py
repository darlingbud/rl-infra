"""Native policy export preparation and loading; no service or DDS ownership."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

SDK_NAMES = [f'{leg}_{part}_joint' for leg in ('FR','FL','RR','RL')
             for part in ('hip','thigh','calf')]
STAND_PD = (60., 5.)
STAND_JOINTS = [0., 0.78, -1.43] * 4
STAND_TOLERANCE_RAD = 0.02


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def joint_maps(names):
    if len(names)!=12 or set(names)!=set(SDK_NAMES):
        raise ValueError('Expected twelve unique Go2 joints')
    return ([names.index(n) for n in SDK_NAMES], [SDK_NAMES.index(n) for n in names])


def stance_deviation(joints, names):
    """Largest per-joint gap between a pose and the canonical stance, for the given joint order."""
    values=np.asarray(joints,float)
    reference=np.array([STAND_JOINTS[SDK_NAMES.index(n)] for n in names])
    if values.shape != reference.shape:
        raise ValueError(f'expected {reference.shape[0]} joints, got {values.shape}')
    return float(np.abs(values-reference).max())


def warn_if_clip_off_stance(joints, names, label='clip frame 0'):
    """Report (never fail) a clip that does not start from the canonical stance."""
    deviation=stance_deviation(joints,names)
    if deviation > STAND_TOLERANCE_RAD:
        print(f'[stand-check] warning: {label} is {deviation:.3f} rad away from the canonical '
              f'stance (hip 0 / thigh 0.78 / calf -1.43); every clip is expected to start standing '
              f'there. Replay still uses the clip as recorded - fix the clip or record its lead-in.',
              file=sys.stderr)
    return deviation


def joint_target(reference, raw, config):
    from rl_infra.learning.action.numpy import action_target
    raw=np.asarray(raw)
    if raw.shape!=(12,) or not np.isfinite(raw).all():
        raise ValueError('Invalid policy output')
    return action_target(raw,reference,SimpleNamespace(**config['action']),config['lower'],config['upper'])


def residual_ramp(step, dt, seconds):
    """部署端残差加载系数 0 → 1（smoothstep），seconds<=0 时直接返回 1。

    训练时策略总是从"已经收敛到参考"的状态起步（RSI 把机器人放到参考姿态、速度为零），
    而部署端在站立→RL 交接的那一帧就把残差**全量**加到参考上：这一下的力矩跳变会让部分
    动作（大幅重心变化那类）直接失稳 —— 实测同一条策略时而 0.02 rad、时而 0.5 rad，
    且误差都在第 8 帧（0.16 s）起飞。把残差按秒数斜坡加载即消除这个瞬态。
    """
    if seconds <= 0:
        return 1.0
    x = min(1.0, max(0.0, float(step) * float(dt) / float(seconds)))
    return x * x * (3.0 - 2.0 * x)


def prepare(args):
    # Runs only in m2kdr, which already has MuJoCo/OmegaConf/ONNX Runtime.
    from omegaconf import OmegaConf
    from rl_infra.validation.evaluation.mujoco import prepare as inspect
    from rl_infra.environment.motion.loop import effective_loop, runtime_reference_arrays, viewing_loop
    c,motion,asset,metadata,_,parity=inspect(
        args.model.resolve(),args.project_root.resolve(),args.motion)
    joint_maps(metadata['joint_names'])
    if any(n in c.observation.actor_terms for n in ('motion_anchor_position','base_lin_vel')):
        raise ValueError('LowState alone cannot supply actor position/linear velocity observations')
    yaw_turn = c.task.provider == 'commanded_yaw_turn'
    supported_action = ('default_pose_residual' if yaw_turn else 'reference_residual')
    if c.action.kind != supported_action or c.action.squash not in ('tanh','none'):
        raise ValueError(f'{c.task.provider} requires {supported_action} with tanh or none')
    loop_mode,loop_dwell,viewing_changes=viewing_loop(
        c.motion.loop_mode,c.motion.loop_stationary_s,args.loop_mode,args.loop_stationary_s)
    loop=effective_loop(motion,loop_mode,loop_dwell,motion_config=c.motion)
    # A one-shot clip is playable: the runtime clock clamps on the final frame instead of
    # wrapping, so the reference ends in a hold (including any configured dwell). A one-shot
    # clip may therefore carry a net displacement - an extended walk advances every cycle and
    # the robot simply ends up where the reference ends. Cycle transforms only matter when the
    # clock has to wrap, so they are still refused for `repeat`.
    wraps = loop['mode'] == 'repeat'
    transformed = any(loop.get('cycle_translation_w',[0,0,0])) or bool(loop.get('cycle_yaw_rad',0))
    if loop['mode'] not in ('repeat','none') or (wraps and transformed):
        raise ValueError('Native runtime requires a closed loop or a one-shot clip; a repeat '
                         'loop with cycle transforms has no runtime implementation')
    names=metadata['joint_names']
    from rl_infra.environment.robot.gains import resolve_gain
    lo=np.array([asset['joints'][n]['lower'] for n in names]); hi=np.array([asset['joints'][n]['upper'] for n in names])
    center=(lo+hi)/2; half=(hi-lo)*c.robot.soft_joint_limit_factor/2
    # File is reproducible runtime metadata; no edits to the signed export.
    runtime=dict(model=str(args.model.resolve()),motion=str((args.project_root/c.motion.bundle).resolve()),
                 observation=OmegaConf.to_container(c.observation,resolve=True),names=names,
                 action=OmegaConf.to_container(c.action,resolve=True),
                 base=motion.arrays['body_names'].tolist().index(asset['base_body_name']),
                 dt=metadata['control_dt'],horizon_s=c.task.episode_length_s,
                 scale=metadata['action']['scale'],kp=resolve_gain(c.robot.stiffness,names),kd=resolve_gain(c.robot.damping,names),
                 lower=(center-half).tolist(),upper=(center+half).tolist(),parity_max_abs_error=parity,
                 manifest_sha256=digest(args.model/'export_manifest.json'),motion_hashes=motion.hashes,
                 loop=loop)
    if yaw_turn:
        required=['torso_ang_vel_b','torso_gravity_b','joint_pos','joint_vel','last_action',
                  'command_yaw_error_sin','command_yaw_error_cos','command_turn_rate_limit']
        if list(c.observation.actor_terms) != required:
            raise ValueError('Unsupported commanded-yaw actor observation contract')
        runtime['task_provider']='commanded_yaw_turn'
        runtime['yaw_command_range_deg']=list(c.task.command.yaw_delta_deg)
        runtime['turn_rate_limit_rad_s']=float(c.task.command.turn_rate_max_rad_s)
    runtime['action']['scale'] = metadata['action']['scale']
    if viewing_changes:
        runtime['viewing_override'] = {
            'changes': viewing_changes,
            'scope': ('display/replay only: the export, its saved configuration and the trained '
                      'policy contract are unchanged'),
            'note': 'the policy was trained under the training values; this is not a validation result'}
    attach_foot_asset(runtime,c,asset,args.project_root)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    reference_path = args.output.parent/'runtime_reference.npz'
    if reference_path.exists():
        raise FileExistsError(reference_path)
    reference_arrays=runtime_reference_arrays(motion,loop)
    np.savez(reference_path,**reference_arrays)
    runtime['runtime_reference_sha256'] = digest(reference_path)
    args.output.write_text(json.dumps(runtime,indent=2)+'\n')
    # Reporting only; the runtime contract and the signed export stay untouched.
    warn_if_clip_off_stance(np.asarray(reference_arrays['joint_pos'],float)[0],names)


def attach_foot_asset(runtime, config, asset, root):
    from rl_infra.environment.robot.foot_kinematics import FOOT_TERMS
    from rl_infra.environment.robot.robot_asset import contained
    if set(config.observation.actor_terms) & FOOT_TERMS:
        urdf = contained((root/config.sim.robot.models.isaaclab.asset_manifest).parent,asset['entrypoint']).resolve()
        runtime['foot_urdf'] = str(urdf)
        runtime['foot_urdf_sha256'] = digest(urdf)


def package_path(base,value):
    """Resolve a runtime model/motion path relative to the runtime.json directory.

    Absolute paths keep their exact meaning. Relative paths make a self-contained
    package (policy.onnx + runtime.json + runtime_reference.npz [+ motion/]) movable:
    the folder can be handed over and run from any working directory.
    """
    value=Path(value)
    return value if value.is_absolute() else (base/value)


def load_runtime(path, parameters=None):
    raw=json.loads(path.read_text())
    if parameters:
        raise ValueError('Native single-run policies do not accept service action parameters')
    import onnxruntime as ort
    from rl_infra.backends.mujoco.observations import ActorObservation,CommandedYawObservation
    from rl_infra.environment.robot.robot_asset import contained
    c=raw; folder=package_path(path.parent,c['model'])
    if digest(folder/'export_manifest.json') != c['manifest_sha256']:
        raise ValueError('Export manifest changed')
    manifest=json.loads((folder/'export_manifest.json').read_text())
    for name,sha in manifest['files'].items():
        if digest(contained(folder,name)) != sha: raise ValueError('Export changed: '+name)
    for name,sha in c['motion_hashes'].items():
        if digest(contained(package_path(path.parent,c['motion']),name)) != sha: raise ValueError('Motion changed: '+name)
    reference_path = path.parent/'runtime_reference.npz'
    if digest(reference_path) != c['runtime_reference_sha256']:
        raise ValueError('Runtime reference changed')
    r=dict(np.load(reference_path,allow_pickle=False))
    options=ort.SessionOptions(); options.intra_op_num_threads=1; options.inter_op_num_threads=1
    policy=ort.InferenceSession(str(folder/'policy.onnx'),options,providers=['CPUExecutionProvider'])
    samples=np.load(folder/'parity_samples.npz',allow_pickle=False)
    np.testing.assert_allclose(policy.run(None,{'observation_history':samples['observations']})[0],
                               samples['actions'],rtol=1e-4,atol=1e-5)
    urdf = c.get('foot_urdf')
    if urdf is not None and digest(Path(urdf)) != c['foot_urdf_sha256']:
        raise ValueError('Foot observation URDF changed')
    # Runtimes written before the loop was recorded are closed loops by definition.
    recorded=c.get('loop')
    if c.get('task_provider') == 'commanded_yaw_turn':
        builder=CommandedYawObservation(SimpleNamespace(**c['observation']),r['joint_pos'][0],
                                        turn_rate_limit=c['turn_rate_limit_rad_s'],action_config=SimpleNamespace(**c['action']))
    else:
        builder=ActorObservation(SimpleNamespace(**c['observation']),r,c['names'],action_config=SimpleNamespace(**c['action']),
            control_dt=c['dt'],horizon_s=c['horizon_s'],base_index=c['base'],continuous=True,
            periodic=True if recorded is None else recorded.get('mode')=='repeat')
    return c,r,policy,builder






















def reference_yaw_offset(reference, base, measured_quat):
    """Yaw (world z) that turns the reference's initial heading into the measured one."""
    from rl_infra.environment.robot.kinematics import quaternion_matrix
    measured=quaternion_matrix(measured_quat)
    initial=quaternion_matrix(reference['body_quat_w'][0,base])
    return np.arctan2(measured[1,0],measured[0,0])-np.arctan2(initial[1,0],initial[0,0])


def rotate_reference_by_yaw(reference, yaw):
    """Rotate every world-frame reference quantity about world z.

    Rotating orientations alone would leave body-frame reference velocity turned by -yaw, so the
    Actor would see a heading-dependent reference, and would break the reference's own consistency
    because body_lin_vel_w is the derivative of body_pos_w and body_ang_vel_w the angular velocity
    of body_quat_w.
    """
    co,si=np.cos(yaw),np.sin(yaw)
    rotation=np.array([[co,-si,0.],[si,co,0.],[0.,0.,1.]])
    for name in ('body_pos_w','body_lin_vel_w','body_ang_vel_w'):
        value=reference.get(name)
        if value is not None:
            value[...] = value@rotation.T
    hc,hs=np.cos(yaw/2),np.sin(yaw/2)
    q=reference['body_quat_w'].copy()
    reference['body_quat_w'][...,0]=hc*q[...,0]-hs*q[...,3]
    reference['body_quat_w'][...,1]=hc*q[...,1]-hs*q[...,2]
    reference['body_quat_w'][...,2]=hc*q[...,2]+hs*q[...,1]
    reference['body_quat_w'][...,3]=hc*q[...,3]+hs*q[...,0]


def align_reference_heading(reference, base, measured_quat):
    """Rotate the whole reference by the initial yaw offset; returns the applied yaw."""
    yaw=reference_yaw_offset(reference,base,measured_quat)
    rotate_reference_by_yaw(reference,yaw)
    return float(yaw)
