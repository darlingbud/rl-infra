"""Direct MuJoCo/ONNX policy verification with saved PD gains and action contract."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import subprocess
from datetime import datetime, timezone

import numpy as np
import mujoco
import onnxruntime as ort
from omegaconf import OmegaConf
from rl_infra.config.schema import Experiment
from rl_infra.environment.robot.robot_asset import contained, resolve_asset
from rl_infra.environment.robot.kinematics import quaternion_matrix
from rl_infra.backends.mujoco.model import (MUJOCO_MAX_PHYSICS_TIMESTEP, apply_reference_ghost,
                                            load_model, inspect_model)
from rl_infra.backends.mujoco.observations import ActorObservation, sample
from rl_infra.environment.motion.validation import inspect_motion
from rl_infra.environment.motion.loop import effective_loop, runtime_reference_arrays, viewing_loop
from rl_infra.learning.action.numpy import action_target
from rl_infra.policy.parity import check_parity, PARITY_RTOL, PARITY_ATOL


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PolicyVideo:
    """Record closed-loop states, one frame per policy tick, without changing time."""

    def __init__(self, model, destination, dt, label):
        self.destination = destination
        self.label = label
        self.frames = 0
        self.dt = dt
        width, height = 960, 720
        model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(height, model.vis.global_.offheight)
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 2.2, 135, -22
        try:
            self.process = subprocess.Popen([
                'ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'rawvideo',
                '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', f'{1/dt:.12g}',
                '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '2',
                '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(destination),
            ], stdin=subprocess.PIPE)
        except BaseException:
            self.renderer.close()
            raise

    def capture(self, data, base_id, seconds):
        from PIL import Image, ImageDraw
        self.camera.lookat[:] = data.xpos[base_id]
        self.renderer.update_scene(data, camera=self.camera)
        frame = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, 960, 48), fill=(22, 26, 32))
        draw.text((12, 7), self.label, fill='white')
        draw.text((12, 28), f'MuJoCo closed-loop ONNX | t={seconds:.2f}s | 1x', fill='white')
        self.process.stdin.write(frame.tobytes())
        self.frames += 1

    def close(self):
        try:
            self.process.stdin.close()
            code = self.process.wait()
            if code:
                raise RuntimeError(f'Video encoder exited with {code}')
        finally:
            self.renderer.close()


def prepare(folder, root, motion_name=None):
    manifest = json.loads((folder/'export_manifest.json').read_text())
    if manifest['format'] != 'onnx':
        raise ValueError('Expected ONNX export; run rl_infra.cli.export_onnx to convert TorchScript')
    for name in ('policy.onnx','parity_samples.npz','resolved_config.yaml','policy_interface.json'):
        if name not in manifest['files']:
            raise ValueError(f'Missing manifest entry: {name}')
    for name,digest in manifest['files'].items():
        if sha(contained(folder,name)) != digest:
            raise ValueError(f'Export hash mismatch: {name}')
    metadata = json.loads((folder/'policy_interface.json').read_text())
    c = OmegaConf.merge(OmegaConf.structured(Experiment),OmegaConf.load(folder/'resolved_config.yaml'))
    from rl_infra.validation.reference import select_trained_motion
    motion = select_trained_motion(c,metadata,root,motion_name)
    if motion.arrays['joint_names'].tolist() != metadata['joint_names']:
        raise ValueError('Reference/policy joint order mismatch')
    asset_path = root/c.robot.asset_manifest
    if sha(asset_path) != metadata['asset_manifest_sha256']:
        raise ValueError('Training asset changed since export')
    asset = resolve_asset(asset_path)
    options = ort.SessionOptions(); options.intra_op_num_threads=1; options.inter_op_num_threads=1
    session = ort.InferenceSession(str(folder/'policy.onnx'),options,providers=['CPUExecutionProvider'])
    samples = np.load(folder/'parity_samples.npz',allow_pickle=False)
    errors = []
    for count in (1,7,32):
        actual = session.run(None,{'observation_history':samples['observations'][:count]})[0]
        expected = samples['actions'][:count]
        errors.append(check_parity(actual, expected))
    return c,motion,asset,metadata,session,max(errors)


def apply_passive_dynamics(config,model,vi,names):
    """把配置里的摩擦写进已载入的模型 —— real2sim 回填的唯一落点。

    joint_friction(库仑, N·m)      -> MuJoCo dof_frictionloss
    viscous_friction(黏性, N·m·s/rad) -> MuJoCo dof_damping
    两者都支持 scalar 或 hip/thigh/calf 分档（实机辨识结果就是分档的：
    calf 0.9 / thigh 0.15 / hip 0.25）。显式 0 必须清零；仅 None 表示保留 MJCF。
    """
    from rl_infra.environment.robot.gains import resolve_gain
    for cfg_name,attr in (('joint_friction','dof_frictionloss'),('viscous_friction','dof_damping')):
        value = getattr(config.robot,cfg_name,None)
        if value is not None:
            getattr(model,attr)[vi] = resolve_gain(value,names,allow_zero=True)


def base_angular_velocity(model, data, base_id):
    """Angular velocity in base link axes, matching a base-aligned SDK IMU.

    mjOBJ_BODY local coordinates use the body's inertial axes (ximat).
    mjOBJ_XBODY uses the link axes (xmat), consistent with data.xquat.
    Go2's base inertial quaternion is not identity, so these are not interchangeable.
    """
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, base_id, velocity, 1)
    return velocity[:3]


def run(args, *, frame_callback=None):
    root,folder = args.project_root.resolve(),args.model.resolve()
    c,motion,asset,metadata,policy,parity = prepare(folder,root)
    if c.task.provider == 'commanded_yaw_turn':
        raise ValueError('Direct sim2sim currently supports motion-tracking actors only; '
                         'validate commanded-yaw policies with rl_infra.cli.play in Isaac Lab')
    from rl_infra.config.cpu_sim import resolve_cpu_sim
    cpu_sim=resolve_cpu_sim(c,root,getattr(args,'sim_profile',None))
    mj_path = root/cpu_sim.asset_manifest
    if args.dynamics_model == 'training':
        mj_path = root/'assets/robots/go2/mujoco_training/asset_manifest.json'
    mj_manifest = inspect_model(mj_path)
    if mj_manifest['robot_interface_id'] != c.robot.interface_id:
        raise ValueError('MuJoCo robot interface mismatch')
    public_contract = c.termination.kind == 'height_tilt_v1'
    model,data,mapping = load_model(mj_path,cpu_sim.physics_dt,
                                    reference_ghost=args.show_reference,
                                    keypoint_positions=c.robot.keypoint_positions if public_contract else None)
    ghost = mapping.get('ghost')
    inertial_report = None
    if args.dynamics_model == 'training':
        from rl_infra.backends.mujoco.training_model import verify_inertials
        source_path=root/c.robot.asset_manifest
        urdf_path=contained(source_path.parent,asset['entrypoint'])
        if mj_manifest['source_asset_manifest_sha256'] != sha(source_path) or mj_manifest['source_urdf_sha256'] != sha(urdf_path):
            raise ValueError('Same-source MJCF was not converted from this policy training asset')
        inertial_report=verify_inertials(model,urdf_path)
    names = metadata['joint_names']
    order = [mapping['joint_names'].index(n) for n in names]
    qi,vi,ai = [np.asarray(mapping[k])[order] for k in ('qpos_indices','qvel_indices','actuator_ids')]
    joint_ids = np.asarray(mapping['joint_ids'])[order]
    from rl_infra.environment.robot.gains import resolve_gain
    if args.dynamics_model == 'training' and c.robot.armature is not None:
        model.dof_armature[vi] = resolve_gain(c.robot.armature,names,allow_zero=True)
    apply_passive_dynamics(c,model,vi,names)
    base_id = mapping['base_body_id']; free=model.body_jntadr[base_id]
    if model.jnt_type[free] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError('Expected free base joint')
    bq,bv = model.jnt_qposadr[free],model.jnt_dofadr[free]
    if model.nu != 12 or not np.allclose(model.actuator_gear[ai],np.array([1,0,0,0,0,0])):
        raise ValueError('Expected twelve unit-gear torque motors')
    if not np.all(model.actuator_gaintype[ai]==mujoco.mjtGain.mjGAIN_FIXED) or not np.allclose(model.actuator_gainprm[ai,0],1) or not np.all(model.actuator_biastype[ai]==mujoco.mjtBias.mjBIAS_NONE):
        raise ValueError('Expected direct torque actuators, not position servos')
    loop_mode,loop_dwell,viewing_changes=viewing_loop(c.motion.loop_mode,c.motion.loop_stationary_s,
                                                       args.loop_mode,args.loop_stationary_s)
    loop=effective_loop(motion,loop_mode,loop_dwell,motion_config=c.motion); periodic=loop['mode']=='repeat'
    r=runtime_reference_arrays(motion,loop)
    base=r['body_names'].tolist().index(asset['base_body_name'])
    dt=float(metadata['control_dt']); ratio=dt/model.opt.timestep
    if not math.isclose(ratio,round(ratio),abs_tol=1e-8):
        raise ValueError('Control dt must be an integer physics decimation')
    if periodic and (loop.get('cycle_translation_w',[0,0,0]) != [0,0,0] or loop.get('cycle_yaw_rad',0)!=0):
        raise ValueError('Translated/turning loops are unsupported')
    frame=args.start_frame
    if not 0<=frame<int(loop['end_frame_exclusive']):
        raise ValueError('start-frame outside motion')
    lower=np.array([asset['joints'][n]['lower'] for n in names]); upper=np.array([asset['joints'][n]['upper'] for n in names])
    center=(lower+upper)/2; half=(upper-lower)/2*c.robot.soft_joint_limit_factor
    lower,upper=center-half,center+half
    lower=np.maximum(lower,model.jnt_range[joint_ids,0]); upper=np.minimum(upper,model.jnt_range[joint_ids,1])
    if np.any(lower>=upper):
        raise ValueError('Joint limits have no intersection')
    from rl_infra.environment.robot.gains import effort_limits
    effort=np.array(effort_limits(c.robot,asset,names))
    model.opt.gravity[:]=[0,0,-9.81]
    data.qpos[bq:bq+3]=r['body_pos_w'][frame,base]
    quat=r['body_quat_w'][frame,base].astype(float); quat/=np.linalg.norm(quat)
    data.qpos[bq+3:bq+7]=quat; data.qpos[qi]=r['joint_pos'][frame]
    data.qvel[bv:bv+3]=r['body_lin_vel_w'][frame,base]
    data.qvel[bv+3:bv+6]=quaternion_matrix(quat).T @ r['body_ang_vel_w'][frame,base]
    data.qvel[vi]=r['joint_vel'][frame]
    mujoco.mj_forward(model,data)
    if ghost is not None:
        apply_reference_ghost(model,data,ghost,r['joint_pos'][frame],
                              r['body_pos_w'][frame,base],quat,joint_names=names)
    builder=ActorObservation(c.observation,r,names,action_config=c.action,control_dt=dt,horizon_s=c.task.episode_length_s,
        base_index=base,periodic=periodic,start_phase_s=frame/float(r['fps']),continuous=True)
    from rl_infra.learning.action.scale import resolve_scale
    action_scale = resolve_scale(c.action.scale,names)
    from rl_infra.environment.robot.gains import resolve_gain
    kp, kd = np.asarray(resolve_gain(c.robot.stiffness,names)), np.asarray(resolve_gain(c.robot.damping,names))
    raw=np.zeros(12,np.float32); target=action_target(raw,np.asarray(c.robot.standing_joint_pos) if c.action.kind == 'default_pose_residual' and c.action.standing_pose_source == 'robot_definition' else r['joint_pos'][frame],c.action,lower,upper,scale=action_scale)
    foot_order=[mapping['keybody_names'].index(n) for n in c.task.foot_names]
    ref_feet=[r['body_names'].tolist().index(n) for n in c.task.foot_names]
    def feet():
        return np.array([data.xpos[mapping['keybody_parent_ids'][i]]+data.xmat[mapping['keybody_parent_ids'][i]].reshape(3,3)@np.asarray(mapping['keybody_local_positions'][i]) for i in foot_order])
    public_tracking=None
    if public_contract:
        from rl_infra.validation.evaluation.public_tracking import CpuTransitionTracking
        public_tracking=CpuTransitionTracking(r,base,ref_feet,builder.sample_dt)
    initial_fk_error=float(np.linalg.norm(feet()-r['body_pos_w'][frame,ref_feet],axis=-1).max())
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    output=args.output or root/'outputs'/'sim2sim'/f'{c.name}-{stamp}'
    output.mkdir(parents=True,exist_ok=False)
    viewer=None; video=None; rows=[]; failures=set(); threshold_steps=0; first_threshold_s=None
    status='completed'
    if not args.headless:
        from mujoco import viewer as mj_viewer
        viewer=mj_viewer.launch_passive(model,data)
        viewer.cam.lookat[:]=data.xpos[base_id]; viewer.cam.distance=2.5; viewer.cam.elevation=-20
    try:
        if getattr(args, 'video', False):
            video = PolicyVideo(model, output/'sim2sim.mp4', dt, folder.parent.parent.name)
        with (output/'metrics.csv').open('w',newline='') as stream:
            writer=None
            for step in range(math.ceil(args.duration/dt)):
                if viewer is not None and not viewer.is_running():
                    status='viewer_closed'; break
                start=time.monotonic()
                omega_body=base_angular_velocity(model,data,base_id)
                obs=builder.build(step=step,base_quat=data.xquat[base_id],omega_body=omega_body,
                    q=data.qpos[qi],dq=data.qvel[vi],raw=raw)
                if obs.shape != (1,metadata['observations']['actor']['dimension']):
                    raise ValueError('Actor observation width mismatch')
                raw=policy.run(None,{'observation_history':obs})[0][0]
                if raw.shape != (12,) or not np.isfinite(raw).all():
                    raise ValueError('Invalid ONNX action')
                target=action_target(raw,np.asarray(c.robot.standing_joint_pos) if c.action.kind == 'default_pose_residual' and c.action.standing_pose_source == 'robot_definition' else builder.target_reference(step),c.action,lower,upper,scale=action_scale)
                saturation=[]
                for _ in range(round(ratio)):
                    dq=data.qvel[vi]; demand=kp*(target-data.qpos[qi])-kd*dq
                    limit=effort.copy()
                    if c.robot.actuator_kind=='unitree_go2':
                        v=c.robot.torque_speed
                        limit=np.minimum(limit,np.where(demand*dq>0,v.y1,v.y2)*np.clip((v.x2-np.abs(dq))/(v.x2-v.x1),0,1))
                    torque=np.clip(demand,-limit,limit)
                    limited=model.actuator_ctrllimited[ai].astype(bool)
                    torque[limited]=np.clip(torque[limited],model.actuator_ctrlrange[ai[limited],0],model.actuator_ctrlrange[ai[limited],1])
                    saturation.append(float(np.mean(np.abs(demand-torque)>1e-6)))
                    data.ctrl[ai]=torque; mujoco.mj_step(model,data)
                    force=np.zeros(3)
                    for i in range(data.ncon):
                        contact=data.contact[i]; bodies=model.geom_bodyid[[contact.geom1,contact.geom2]]
                        if base_id in bodies:
                            wrench=np.zeros(6); mujoco.mj_contactForce(model,data,i,wrench)
                            force+=(1 if bodies[1]==base_id else -1)*(contact.frame.reshape(3,3).T@wrench[:3])
                mujoco.mj_forward(model,data)
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    raise ValueError('Non-finite simulation state')
                # Diagnose the completed action against t+dt, in each base's own frame.
                reference_time=builder.times(step,[1])
                reference_pos=sample(r['body_pos_w'],reference_time,builder.sample_dt)[0]
                reference_quat=sample(r['body_quat_w'][:,base],reference_time,builder.sample_dt,quaternion=True)[0]
                if public_tracking is not None:
                    reference_snapshot=public_tracking.sample(reference_time)
                    reference_pos=reference_snapshot['body_pos_w'][0].numpy()
                    reference_quat=reference_snapshot['body_quat_w'][0,base].numpy()
                error=(feet()-data.xpos[base_id])@quaternion_matrix(data.xquat[base_id])-\
                      (reference_pos[ref_feet]-reference_pos[base])@quaternion_matrix(reference_quat)
                norms=np.linalg.norm(error,axis=-1)
                height=abs(data.xpos[base_id,2]-reference_pos[base,2])
                w,x,y,z=data.xquat[base_id]/np.linalg.norm(data.xquat[base_id])
                roll=np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
                pitch=np.arcsin(np.clip(2*(w*y-z*x),-1,1))
                ref_unit=reference_quat/np.linalg.norm(reference_quat)
                rotation_error=2*np.arccos(np.clip(abs(np.dot(np.array([w,x,y,z]),ref_unit)),0.,1.))
                if c.termination.kind == 'height_tilt_v1':
                    import torch
                    from types import SimpleNamespace
                    from rl_infra.environment.task.termination import failure_reasons
                    current=SimpleNamespace(base_pos_w=torch.as_tensor(data.xpos[base_id])[None],
                                            base_quat_w=torch.as_tensor(data.xquat[base_id])[None])
                    reference=SimpleNamespace(base_pos_w=torch.as_tensor(reference_pos[base])[None],
                                              base_quat_w=torch.as_tensor(reference_quat)[None])
                    failed={k:bool(v.item()) for k,v in failure_reasons(current,reference,c.reward.zest).items()}
                else:
                    failed={
                        'base_contact':bool(np.linalg.norm(force)>c.task.base_contact_force_n),
                        'base_height':bool(height>c.task.base_height_error_m),
                        'base_horizontal':bool(np.linalg.norm(data.xpos[base_id,:2]-reference_pos[base,:2])>c.task.base_horizontal_error_m),
                        'base_orientation':bool(abs(roll)>c.task.base_roll_pitch_rad or abs(pitch)>c.task.base_roll_pitch_rad),
                        'base_orientation_tracking':bool(rotation_error>c.task.base_orientation_abort_rad),
                        'base_speed':bool(np.linalg.norm(data.qvel[bv:bv+3])>c.task.base_speed_m_s),
                        'foot_position':bool(norms.max()>c.task.foot_position_error_m),
                    }
                frame=builder.frame_index(step,offset=1)
                row=dict(time_s=(step+1)*dt,frame=frame,foot_rms_m=float(np.sqrt(np.mean(norms**2))),
                    joint_rms_rad=float(np.sqrt(np.mean((data.qpos[qi]-builder.target_reference(step))**2))),
                    all_feet_within_2cm=int((norms<=.02).all()),base_height_error_m=float(height),
                    torque_saturation_fraction=float(np.mean(saturation)))
                row.update({f'threshold_{name}':int(value) for name,value in failed.items()})
                if public_tracking is not None:
                    current=public_tracking.current(data.xpos[base_id],data.xquat[base_id],data.qvel[bv:bv+3],
                        quaternion_matrix(data.xquat[base_id])@base_angular_velocity(model,data,base_id),
                        data.qpos[qi],data.qvel[vi],feet())
                    row.update(public_tracking.record(current,reference_snapshot,any(failed.values())))
                if any(failed.values()):
                    threshold_steps += 1
                    if first_threshold_s is None: first_threshold_s=(step+1)*dt
                    failures.update(name for name,value in failed.items() if value)
                rows.append(row)
                if writer is None: writer=csv.DictWriter(stream,fieldnames=row.keys()); writer.writeheader()
                writer.writerow(row)
                if ghost is not None:
                    # Same scene, same clock: the ghost shows where the reference puts the robot
                    # at the instant the policy robot is being drawn.
                    reference_joints=sample(r['joint_pos'],reference_time,builder.sample_dt)[0]
                    apply_reference_ghost(model,data,ghost,reference_joints,
                                          reference_pos[base],reference_quat,joint_names=names)
                if frame_callback is not None:
                    frame_callback(model,data,base_id,(step+1)*dt)
                if viewer is not None:
                    viewer.sync(); time.sleep(max(0,dt/args.speed-(time.monotonic()-start)))
                if video is not None:
                    video.capture(data, base_id, (step+1)*dt)
                if not periodic and frame==len(r['timestamps'])-1: status='motion_end'; break
    finally:
        if viewer is not None: viewer.close()
        if video is not None: video.close()
    result=dict(status=status,execution_backend='direct_mujoco_onnx',
        failures=sorted(failures),steps=len(rows),simulated_s=len(rows)*dt,
        training_thresholds_terminate=False,threshold_exceeded_steps=threshold_steps,
        first_threshold_exceeded_s=first_threshold_s,
        requested_s=args.duration,checkpoint=json.loads((folder/'export_manifest.json').read_text())['checkpoint'],
        model=str(folder/'policy.onnx'),motion=c.motion.bundle,start_frame=args.start_frame,
        dr_enabled=False,gravity_m_s2=9.81,control_dt=dt,physics_dt=model.opt.timestep,
        observation_angular_velocity_frame='base_link (mjOBJ_XBODY, not inertial/COM axes)',
        physics_dt_configured=float(cpu_sim.physics_dt),
        sim_profile=vars(cpu_sim),
        physics_dt_note=('saved training dt is only a reference floor: MuJoCo integrates at'
                         f' min(configured,{MUJOCO_MAX_PHYSICS_TIMESTEP}) s for contact fidelity'),
        onnx_parity_max_abs_error=parity,
        onnx_parity_tolerance=dict(rtol=PARITY_RTOL, atol=PARITY_ATOL),
        initial_reference_fk_error_m=initial_fk_error,
        dynamics_model=args.dynamics_model,training_inertial_check=inertial_report,
        physics_profile=('training URDF inertials + legacy simplified collisions + saved PD/torque envelope'
                         if args.dynamics_model=='training' else 'native configured MJCF passive dynamics + saved PD and Go2 torque-speed envelope'),
        passive_damping=model.dof_damping[vi].tolist(),passive_frictionloss=model.dof_frictionloss[vi].tolist(),
        armature=model.dof_armature[vi].tolist(),mujoco_asset_sha256=sha(mj_path),
        foot_rms_m=float(np.sqrt(np.mean([v['foot_rms_m']**2 for v in rows]))) if rows else None,
        joint_rms_rad=float(np.sqrt(np.mean([v['joint_rms_rad']**2 for v in rows]))) if rows else None,
        all_feet_within_2cm_fraction=float(np.mean([v['all_feet_within_2cm'] for v in rows])) if rows else None,
        reference_ghost=bool(args.show_reference),
        video=(dict(file='sim2sim.mp4', frames=video.frames, fps=1/dt,
                    duration_s=video.frames*dt) if video is not None else None),
        viewing_override=(dict(changes=viewing_changes,
            scope='display/replay only: the export, its saved configuration and the trained policy contract are unchanged',
            note='the policy was trained under the training values; this is not a validation result')
            if viewing_changes else None))
    if public_tracking is not None:
        result.update(public_tracking.finish(),keypoint_semantics=c.robot.keypoint_semantics)
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'output':str(output),**result},indent=2))
    return 0 if status in ('completed','viewer_closed','motion_end') else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument('--sim-profile',type=Path,help='Strict CPU execution profile; default configs/sim/mujoco/cpu.yaml')
    parser.add_argument('--duration',type=float,default=30.)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--video',action='store_true',
                        help='Record output/sim2sim.mp4 at policy frequency and real-time playback speed')
    parser.add_argument('--dynamics-model',choices=('native','training'),default='native',
                        help='native: saved alternate MJCF; training: training-URDF inertials with simplified collisions')
    parser.add_argument('--show-reference',action='store_true',
                        help='Draw the reference as a non-colliding ghost in the same scene')
    parser.add_argument('--loop-mode',choices=('manifest','none','repeat'),
                        help='Display-only override of the replayed reference loop')
    parser.add_argument('--loop-stationary-s',type=float,help='Display-only dwell override, seconds')
    parser.add_argument('--start-frame',type=int,default=0)
    parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not math.isfinite(args.duration) or args.duration<=0 or not math.isfinite(args.speed) or args.speed<=0:
        parser.error('duration and speed must be positive finite values')
    return run(args)


if __name__=='__main__':
    raise SystemExit(main())
