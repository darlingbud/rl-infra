"""Local Unitree MuJoCo DDS validation. Never a real-robot controller."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np

SDK_NAMES = [f'{leg}_{part}_joint' for leg in ('FR','FL','RR','RL')
             for part in ('hip','thigh','calf')]

# Stand/transition PD, shared with the physical commissioning entry point. The
# RL phase switches to the exported kp/kd once the reference is engaged.
STAND_PD = (60., 5.)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def joint_maps(names):
    if len(names)!=12 or set(names)!=set(SDK_NAMES):
        raise ValueError('Expected twelve unique Go2 joints')
    return ([names.index(n) for n in SDK_NAMES], [SDK_NAMES.index(n) for n in names])


def joint_target(reference, raw, config):
    from sim2real.policy.actions import action_target
    raw=np.asarray(raw)
    if raw.shape!=(12,) or not np.isfinite(raw).all():
        raise ValueError('Invalid policy output')
    return action_target(raw,reference,SimpleNamespace(**config['action']),config['lower'],config['upper'])


def prepare(args):
    # Runs only in m2kdr, which already has MuJoCo/OmegaConf/ONNX Runtime.
    from omegaconf import OmegaConf
    from sim2real.cli.sim2sim import prepare as inspect
    from sim2real.motions.loop import effective_loop, runtime_reference_arrays
    c,motion,asset,metadata,_,parity=inspect(args.model.resolve(),args.project_root.resolve())
    joint_maps(metadata['joint_names'])
    if any(n in c.observation.actor_terms for n in ('motion_anchor_position','base_lin_vel')):
        raise ValueError('LowState alone cannot supply actor position/linear velocity observations')
    if c.action.kind != 'reference_residual' or c.action.squash not in ('tanh','none'):
        raise ValueError('Only reference_residual with tanh or none is supported')
    loop=effective_loop(motion,c.motion.loop_mode,c.motion.loop_stationary_s)
    if loop['mode'] != 'repeat' or any(loop.get('cycle_translation_w',[0,0,0])) or loop.get('cycle_yaw_rad',0):
        raise ValueError('SDK validation currently requires a closed repeating trajectory')
    names=metadata['joint_names']
    from sim2real.policy.gains import resolve_gain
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
                 manifest_sha256=digest(args.model/'export_manifest.json'),motion_hashes=motion.hashes)
    runtime['action']['scale'] = metadata['action']['scale']
    attach_foot_asset(runtime,c,asset,args.project_root)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    reference_path = args.output.parent/'runtime_reference.npz'
    if reference_path.exists():
        raise FileExistsError(reference_path)
    np.savez(reference_path,**runtime_reference_arrays(motion,loop))
    runtime['runtime_reference_sha256'] = digest(reference_path)
    args.output.write_text(json.dumps(runtime,indent=2)+'\n')


def attach_foot_asset(runtime, config, asset, root):
    from sim2real.policy.foot_kinematics import FOOT_TERMS
    from sim2real.artifacts.robot_asset import contained
    if set(config.observation.actor_terms) & FOOT_TERMS:
        urdf = contained((root/config.robot.asset_manifest).parent,asset['entrypoint']).resolve()
        runtime['foot_urdf'] = str(urdf)
        runtime['foot_urdf_sha256'] = digest(urdf)


def load_runtime(path):
    import onnxruntime as ort
    from sim2real.backends.mujoco.observations import ActorObservation
    from sim2real.artifacts.robot_asset import contained
    c=json.loads(path.read_text()); folder=Path(c['model'])
    if digest(folder/'export_manifest.json') != c['manifest_sha256']:
        raise ValueError('Export manifest changed')
    manifest=json.loads((folder/'export_manifest.json').read_text())
    for name,sha in manifest['files'].items():
        if digest(contained(folder,name)) != sha: raise ValueError('Export changed: '+name)
    for name,sha in c['motion_hashes'].items():
        if digest(contained(Path(c['motion']),name)) != sha: raise ValueError('Motion changed: '+name)
    reference_path = path.parent/'runtime_reference.npz'
    if digest(reference_path) != c['runtime_reference_sha256']:
        raise ValueError('Runtime reference changed')
    r=dict(np.load(reference_path,allow_pickle=False))
    options=ort.SessionOptions(); options.intra_op_num_threads=1; options.inter_op_num_threads=1
    policy=ort.InferenceSession(str(folder/'policy.onnx'),options,providers=['CPUExecutionProvider'])
    urdf = c.get('foot_urdf')
    if urdf is not None and digest(Path(urdf)) != c['foot_urdf_sha256']:
        raise ValueError('Foot observation URDF changed')
    builder=ActorObservation(SimpleNamespace(**c['observation']),r,c['names'],
        control_dt=c['dt'],horizon_s=c['horizon_s'],base_index=c['base'],continuous=True)
    samples=np.load(folder/'parity_samples.npz',allow_pickle=False)
    np.testing.assert_allclose(policy.run(None,{'observation_history':samples['observations']})[0],
                               samples['actions'],rtol=1e-4,atol=1e-5)
    return c,r,policy,builder


def run(args):
    # Runs in deploy, without importing Torch, MuJoCo or Isaac Lab.
    import csv
    import subprocess
    import threading
    c,r,policy,builder=load_runtime(args.runtime)
    if args.dry_run:
        raw=np.zeros(12,np.float32); target=np.clip(r['joint_pos'][0],c['lower'],c['upper'])
        obs=builder.build(step=0,base_quat=r['body_quat_w'][0,c['base']],omega_body=np.zeros(3),
                          q=r['joint_pos'][0],dq=r['joint_vel'][0],raw=raw)
        action=policy.run(None,{'observation_history':obs})[0]
        if action.shape != (1,12) or not np.isfinite(action).all(): raise ValueError('Invalid policy output')
        print(json.dumps(dict(status='sdk_preflight_passed',observation_shape=list(obs.shape),
                              kp=c['kp'],kd=c['kd'],scale=c['scale'],stand_pd=[args.stand_kp,args.stand_kd],
                              domain=77,interface='lo')))
        return
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize,ChannelPublisher,ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_,LowState_
    from unitree_sdk2py.utils.crc import CRC
    simulator=None; publisher=None; command=None
    stop=threading.Event(); lock=threading.Lock(); latest=[None]; reader_errors=[]
    command_lock=threading.Lock(); publisher_thread=None; subscriber=None; reader_thread=None
    try:
        if not args.simulator.is_file(): raise FileNotFoundError(args.simulator)
        # Fixed local interface/domain; no CLI option can target physical hardware.
        simulator=subprocess.Popen([str(args.simulator.resolve()),'-r','go2','-n','lo','-i','77'],
                                    cwd=args.simulator.resolve().parent)
        ChannelFactoryInitialize(77,'lo')
        publisher=ChannelPublisher('rt/lowcmd',LowCmd_); publisher.Init()
        subscriber=ChannelSubscriber('rt/lowstate',LowState_); subscriber.Init()
        def reader():
            try:
                while not stop.is_set():
                    msg=subscriber.Read(timeout=.1)
                    if msg is None: continue
                    q=np.array([x.q for x in msg.motor_state[:12]],np.float32)
                    dq=np.array([x.dq for x in msg.motor_state[:12]],np.float32)
                    quat=np.array(msg.imu_state.quaternion,float); gyro=np.array(msg.imu_state.gyroscope,float)
                    if not np.isfinite(np.concatenate((q,dq,quat,gyro))).all() or np.linalg.norm(quat)<1e-6: continue
                    with lock: latest[0]=(time.monotonic(),q,dq,quat/np.linalg.norm(quat),gyro)
            except Exception as exc: reader_errors.append(str(exc))
        reader_thread=threading.Thread(target=reader,daemon=True)
        reader_thread.start()
        deadline=time.monotonic()+30
        while latest[0] is None:
            if simulator.poll() is not None or reader_errors or time.monotonic()>deadline:
                raise RuntimeError('No valid local simulator state: '+str(reader_errors))
            time.sleep(.02)
        command=unitree_go_msg_dds__LowCmd_(); command.head[0]=0xFE; command.head[1]=0xEF; command.level_flag=0xFF
        for motor in command.motor_cmd:
            motor.mode=1; motor.q=2.146e9; motor.dq=16000.; motor.kp=0.; motor.kd=0.; motor.tau=0.
        crc=CRC(); sdk_from_policy,policy_from_sdk=joint_maps(c['names'])
        def state():
            with lock: s=latest[0]
            if simulator.poll() is not None: raise RuntimeError('Simulator closed')
            if time.monotonic()-s[0]>.1: raise RuntimeError('DDS state stale; stopping command stream')
            return s
        def send(target,kp,kd):
            from sim2real.policy.gains import gain_vector
            kp, kd = gain_vector(kp)[sdk_from_policy], gain_vector(kd)[sdk_from_policy]
            with command_lock:
                for i,value in enumerate(target[sdk_from_policy]):
                    m=command.motor_cmd[i]; m.q=float(value); m.dq=0.; m.kp=float(kp[i]); m.kd=float(kd[i]); m.tau=0.
        def publish():
            try:
                while not stop.is_set():
                    state()  # Never keep streaming an active target on stale feedback.
                    with command_lock:
                        command.crc=crc.Crc(command)
                        accepted=publisher.Write(command)
                    if accepted is False:
                        raise RuntimeError('DDS rejected command write; stopping command stream')
                    stop.wait(.004)
            except Exception as exc:
                reader_errors.append(str(exc)); stop.set()
        initial=state()[1][policy_from_sdk]; target=np.clip(r['joint_pos'][0],c['lower'],c['upper'])
        print(f'[interface] stand PD={args.stand_kp}/{args.stand_kd}; RL PD={c["kp"]}/{c["kd"]}; scale={c["scale"]}')
        send(initial,args.stand_kp,args.stand_kd)
        publisher_thread=threading.Thread(target=publish,daemon=True)
        publisher_thread.start()
        begin=time.monotonic()
        while time.monotonic()-begin<args.stand_time:
            if stop.is_set(): raise RuntimeError(str(reader_errors))
            state(); alpha=min(1.,(time.monotonic()-begin)/args.stand_time)
            alpha=alpha*alpha*(3.-2.*alpha)
            send((1-alpha)*initial+alpha*target,args.stand_kp,args.stand_kd); time.sleep(c['dt'])
        # Align only heading, preserving reference tilt and all relative motion.
        align_reference_heading(r,c['base'],state()[3])
        builder.reset(); raw=np.zeros(12,np.float32); step=0; tick=time.monotonic(); start=tick
        path=args.runtime.parent/'sdk_metrics.csv'
        if path.exists(): raise FileExistsError(path)
        with path.open('w',newline='') as stream:
            writer=csv.writer(stream); writer.writerow([
                'wall_time_s','frame','joint_rms_rad','state_age_s','overrun_s',
                *[f'obs_{i}' for i in range(policy.get_inputs()[0].shape[1])],
                *[f'{field}_{name}' for field in ('action','ref_q','target_q','measured_q','measured_dq') for name in c['names']]])
            while time.monotonic()-start<args.duration:
                if stop.is_set(): raise RuntimeError(str(reader_errors))
                stamp,q,dq,quat,gyro=state(); q=q[policy_from_sdk]; dq=dq[policy_from_sdk]
                obs=builder.build(step=step,base_quat=quat,omega_body=gyro,q=q,dq=dq,raw=raw)
                raw=policy.run(None,{'observation_history':obs})[0][0]
                reference_q=builder.target_reference(step)
                frame=int(builder.times(step,[1])[0]/builder.sample_dt)%len(r['joint_pos'])
                target=joint_target(reference_q,raw,c)
                send(target,c['kp'],c['kd']); tick+=c['dt']
                now=time.monotonic()
                writer.writerow([now-start,frame,float(np.sqrt(np.mean((q-reference_q)**2))),now-stamp,max(0.,now-tick),
                                 *obs[0],*raw,*reference_q,*target,*q,*dq])
                stream.flush()
                step+=1
                time.sleep(max(0.,tick-time.monotonic()))
        print('SDK validation finished: '+str(path))
    finally:
        stop.set()
        if publisher_thread is not None: publisher_thread.join(timeout=1)
        if reader_thread is not None: reader_thread.join(timeout=1)
        if publisher is not None and command is not None:
            for m in command.motor_cmd: m.kp=0.; m.kd=0.; m.tau=0.
            try:
                command.crc=CRC().Crc(command); publisher.Write(command)
            except Exception: pass
        if simulator is not None and simulator.poll() is None:
            simulator.terminate()
            try: simulator.wait(timeout=5)
            except subprocess.TimeoutExpired: simulator.kill(); simulator.wait()


def align_reference_heading(reference, base, measured_quat):
    """Rotate the whole reference by the initial yaw offset (world z).

    Every world-frame quantity rotates together. Rotating orientations alone
    would leave body-frame reference velocity turned by -yaw, so the Actor would
    see a heading-dependent reference, and would break the reference's own
    consistency because body_lin_vel_w is the derivative of body_pos_w and
    body_ang_vel_w the angular velocity of body_quat_w.
    """
    from sim2real.artifacts.kinematics import quaternion_matrix
    measured=quaternion_matrix(measured_quat)
    initial=quaternion_matrix(reference['body_quat_w'][0,base])
    yaw=np.arctan2(measured[1,0],measured[0,0])-np.arctan2(initial[1,0],initial[0,0])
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


def add_run_arguments(parser):
    parser.add_argument('runtime',type=Path); parser.add_argument('--simulator',type=Path,required=True)
    # 8 s matches the physical commissioning ramp to the reference first frame.
    parser.add_argument('--duration',type=float,default=30.); parser.add_argument('--stand-time',type=float,default=8.)
    # Standing uses the physical controller's PD; only the RL phase uses c['kp']/c['kd'].
    parser.add_argument('--stand-kp',type=float,default=STAND_PD[0]); parser.add_argument('--stand-kd',type=float,default=STAND_PD[1])
    parser.add_argument('--dry-run',action='store_true')


def validate_run_arguments(args,parser):
    limits=np.array([args.duration,args.stand_time,args.stand_kp,args.stand_kd])
    if not np.isfinite(limits).all() or (limits<=0).any():
        parser.error('duration, stand-time, stand-kp and stand-kd must be positive')


def run_parser(argv=None):
    parser=argparse.ArgumentParser(prog='sdk_validate run',description=__doc__)
    add_run_arguments(parser)
    args=parser.parse_args(argv); validate_run_arguments(args,parser)
    return args


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('prepare'); a.add_argument('model',type=Path); a.add_argument('--project-root',type=Path,required=True); a.add_argument('--output',type=Path,required=True)
    add_run_arguments(sub.add_parser('run'))
    args=p.parse_args()
    if args.mode=='prepare': prepare(args)
    else:
        validate_run_arguments(args,p)
        run(args)


if __name__=='__main__': main()
