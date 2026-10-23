"""Local Unitree SDK playback. Interface/domain are fixed; no hardware mode."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
from rl_infra.validation.deployment.runtime import (
    SDK_NAMES, STAND_JOINTS, align_reference_heading, joint_maps, joint_target,
    load_runtime, prepare, residual_ramp,
)


def finite_positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('expected a positive finite number')
    return value


def policy_step(config, reference, policy, builder, step, state, previous, *, ramp_s=.5):
    """Same current observation builder and endpoint action formula as native export."""
    _, from_sdk = joint_maps(config['names'])
    q, dq, quat, gyro = state
    obs = builder.build(step=step, base_quat=quat, omega_body=gyro,
                        q=q[from_sdk], dq=dq[from_sdk], raw=previous)
    raw = policy.run(None, {policy.get_inputs()[0].name: obs})[0][0]
    alpha = residual_ramp(step, config['dt'], ramp_s)
    ramped_config = dict(config, action={**config['action'],
        'scale': np.asarray(config['action']['scale']) * alpha})
    target = joint_target(builder.target_reference(step), raw, ramped_config)
    return obs, raw, target


def handoff_target(source_q, reference_q, ramped_q, source_kp, source_kd, kp, kd, alpha):
    """Blend the reference baseline and gains; do not apply the residual ramp twice."""
    q = np.asarray(ramped_q) + (1-alpha)*(np.asarray(source_q)-np.asarray(reference_q))
    return (q, (1-alpha)*np.asarray(source_kp)+alpha*np.asarray(kp),
            (1-alpha)*np.asarray(source_kd)+alpha*np.asarray(kd))


class PhysicalTrace:
    """50 Hz diagnostics; geometry contacts are estimates, not solver contact forces."""
    def __init__(self, path, simulator):
        import xml.etree.ElementTree as ET
        import shlex
        from rl_infra.environment.robot.robot_asset import resolve_asset, contained
        root = Path(__file__).resolve().parents[3]
        asset_path = root/'assets/robots/go2/isaaclab/asset_manifest.json'
        self.asset = resolve_asset(asset_path)
        self.urdf = contained(asset_path.parent,self.asset['entrypoint'])
        # The native bridge forwards frame_pos/frame_vel, which can refer to
        # an offset IMU site rather than the free-base origin.
        simulator_root = simulator.resolve().parent.parent
        # Only this literal scalar is needed. Avoid adding PyYAML to the lean
        # SDK environment; refuse nonliteral YAML instead of guessing.
        lines = (simulator_root/'config.yaml').read_text().splitlines()
        scene_line = next(line for line in lines if line.strip().startswith('robot_scene:'))
        values = shlex.split(scene_line.split(':',1)[1],comments=True)
        if len(values)!=1 or values[0].startswith(('!','&','*','[','{')):
            raise ValueError('robot_scene must be a literal path in simulator config.yaml')
        scene = Path(values[0])
        if not scene.is_absolute():
            scene = simulator_root.parent/'unitree_robots/go2'/scene
        documents = []
        def xml_documents(path):
            document = ET.parse(path).getroot()
            documents.append(document)
            for include in document.findall('include'):
                xml_documents(path.parent/include.get('file'))
        xml_documents(scene)
        sensor = next((node for d in documents for node in d.findall('.//sensor/framepos')
                       if node.get('name')=='frame_pos'),None)
        self.sensor_offset = None
        if sensor is not None and sensor.get('objtype')=='site':
            for document in documents:
                for body in document.findall('.//body'):
                    for site in body.findall('site'):
                        if site.get('name')==sensor.get('objname') and body.get('name') in ('base','base_link'):
                            self.sensor_offset = np.fromstring(site.get('pos','0 0 0'),sep=' ')
        elif sensor is not None and sensor.get('objtype')=='body' and sensor.get('objname') in ('base','base_link'):
            self.sensor_offset = np.zeros(3)
        links = {link.get('name'):link for link in ET.parse(self.urdf).getroot().findall('link')}
        self.feet = []
        self.legs = ['FR','FL','RR','RL']
        for leg in self.legs:
            name = leg+'_foot'
            collision = links[name].find('collision')
            radius = float(collision.find('geometry/sphere').get('radius'))
            origin = collision.find('origin')
            offset = np.fromstring(origin.get('xyz','0 0 0') if origin is not None else '0 0 0',sep=' ')
            self.feet.append((name,offset,radius))
        self.stream = path.open('x',newline='')
        self.writer = csv.writer(self.stream)
        self.writer.writerow(['host_elapsed_s','phase','policy_time_s','handoff_alpha','residual_alpha',
            'highstate_age_s','sensor_z_m','sensor_vz_m_s','base_z_m','base_vz_m_s',
            *['foot_clearance_'+leg+'_m' for leg in self.legs],
            *['geometry_contact_estimate_'+leg for leg in self.legs],
            *[field+'_'+name for field in ('q','dq','target_q','kp','kd') for name in SDK_NAMES]])
        self.started = time.monotonic()

    def record(self, phase, policy_time, alpha, residual_alpha, measured, high, command):
        from rl_infra.environment.robot.kinematics import forward
        q,dq,quat,_ = measured
        now = time.monotonic()
        age = float('nan') if high is None else now-high[0]
        clearance,contact = [float('nan')]*4,[-1]*4
        z = vz = sensor_z = sensor_vz = float('nan')
        if high is not None and age <= .1 and self.sensor_offset is not None:
            position,velocity = high[1:]
            from rl_infra.environment.robot.kinematics import quaternion_matrix
            sensor_z,sensor_vz = position[2],velocity[2]
            rotation = quaternion_matrix(quat)
            position = position-rotation@self.sensor_offset
            velocity = velocity-rotation@np.cross(measured[3],self.sensor_offset)
            z,vz = position[2],velocity[2]
            poses = forward(self.urdf,self.asset['base_body_name'],position[None],quat[None],SDK_NAMES,q[None])
            clearance = [(poses[name][0][0]+poses[name][1][0]@offset)[2]-radius
                         for name,offset,radius in self.feet]
            contact = [int(height <= .01) for height in clearance]
        self.writer.writerow([now-self.started,phase,policy_time,alpha,residual_alpha,age,sensor_z,sensor_vz,z,vz,
                              *clearance,*contact,*q,*dq,*command[0],*command[1],*command[2]])

    def close(self):
        self.stream.close()


def run(args):
    config, reference, policy, builder = load_runtime(args.runtime)
    if config.get('task_provider') == 'commanded_yaw_turn':
        raise ValueError('onnxplay currently supports reference-tracking policies only')
    duration = args.duration if args.duration is not None else float(config['horizon_s'])
    dt = float(config['dt'])
    to_sdk, _ = joint_maps(config['names'])
    raw = np.zeros(12, np.float32)
    neutral = (reference['joint_pos'][0][to_sdk], reference['joint_vel'][0][to_sdk],
               reference['body_quat_w'][0, config['base']], np.zeros(3))
    obs, raw, target = policy_step(config, reference, policy, builder, 0, neutral, raw, ramp_s=args.rl_ramp)
    if args.dry_run:
        print(json.dumps(dict(status='sdk_preflight_passed', domain=77, interface='lo',
            observation_shape=list(obs.shape), duration_s=duration,
            frames=len(reference['joint_pos']), rl_ramp_s=args.rl_ramp, handoff_time_s=args.handoff_time,
            target_finite=bool(np.isfinite(target).all()))))
        return
    if not args.simulator.is_file():
        raise FileNotFoundError(args.simulator)
    import shutil
    if args.headless and shutil.which('xvfb-run') is None:
        raise RuntimeError('--headless requires xvfb-run; omit --headless to use the desktop window')
    # Refuse another local simulator, rather than letting DDS mix two state streams.
    import fcntl
    import os
    lock = Path(f'/tmp/rl-infra-onnxplay-{os.getuid()}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if (proc/'exe').resolve().name == 'unitree_mujoco':
                raise RuntimeError('Another Unitree MuJoCo is running; close it before onnxplay')
        except (FileNotFoundError, PermissionError):
            pass
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_, SportModeState_
    from unitree_sdk2py.utils.crc import CRC
    latest, high_latest, errors = [None], [None], []
    state_lock, command_lock = threading.Lock(), threading.Lock()
    stop = threading.Event()
    simulator = publisher = subscriber = high_subscriber = trace = None
    threads = []
    result = dict(status='runtime_failed', interface='lo', domain=77, requested_duration_s=duration,
                  rl_ramp_s=args.rl_ramp, rl_ramp_kind='smoothstep_action_scale', shadow_window=False,
                  handoff_time_s=args.handoff_time,
                  physical_trace='physical_trace.csv',
                  contact_source='URDF sphere clearance against z=0 plane, 0.01m threshold; estimate only, not solver contact or force')
    command = unitree_go_msg_dds__LowCmd_()
    command.head[0], command.head[1], command.level_flag = 0xFE, 0xEF, 0xFF
    for motor in command.motor_cmd:
        motor.mode, motor.q, motor.dq = 1, 2.146e9, 16000.
        motor.kp = motor.kd = motor.tau = 0.
    crc = CRC()
    try:
        argv = [str(args.simulator.resolve()), '-r', 'go2', '-n', 'lo', '-i', '77']
        if args.headless:
            argv = ['xvfb-run', '-a'] + argv
        with (args.runtime.parent/'simulator.log').open('x') as stream:
            simulator = subprocess.Popen(argv, cwd=args.simulator.resolve().parent,
                                         stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        ChannelFactoryInitialize(77, 'lo')
        publisher = ChannelPublisher('rt/lowcmd', LowCmd_); publisher.Init()
        subscriber = ChannelSubscriber('rt/lowstate', LowState_)

        def reader(msg):
            if stop.is_set():
                return
            try:
                q = np.array([m.q for m in msg.motor_state[:12]], np.float32)
                dq = np.array([m.dq for m in msg.motor_state[:12]], np.float32)
                quat = np.asarray(msg.imu_state.quaternion, float)
                gyro = np.asarray(msg.imu_state.gyroscope, float)
                if not np.isfinite(np.concatenate((q, dq, quat, gyro))).all() or np.linalg.norm(quat) < 1e-6:
                    raise ValueError('invalid simulator LowState')
                with state_lock:
                    latest[0] = (time.monotonic(), (q, dq, quat/np.linalg.norm(quat), gyro))
            except Exception as exc:
                errors.append(repr(exc)); stop.set()

        def state():
            if errors:
                raise RuntimeError(str(errors))
            if simulator.poll() is not None:
                raise RuntimeError('Simulator exited; see simulator.log')
            with state_lock:
                snapshot = latest[0]
            if snapshot is None or time.monotonic()-snapshot[0] > .1:
                raise RuntimeError('Simulator LowState stale or missing')
            return snapshot

        subscriber.Init(reader, 1)
        def high_reader(msg):
            position,velocity = np.asarray(msg.position,float),np.asarray(msg.velocity,float)
            if np.isfinite(np.concatenate((position,velocity))).all():
                with state_lock:
                    high_latest[0] = (time.monotonic(),position,velocity)
        high_subscriber = ChannelSubscriber('rt/sportmodestate',SportModeState_)
        high_subscriber.Init(high_reader,1)
        deadline = time.monotonic()+30
        while latest[0] is None and not errors and simulator.poll() is None and time.monotonic() < deadline:
            time.sleep(.01)
        state()
        trace = PhysicalTrace(args.runtime.parent/'physical_trace.csv',args.simulator)
        result['highstate_sensor_offset_in_base_m'] = (None if trace.sensor_offset is None else trace.sensor_offset.tolist())

        def current_target():
            with command_lock:
                return tuple(np.array([getattr(m,name) for m in command.motor_cmd[:12]],float)
                             for name in ('q','kp','kd'))

        def record(phase, policy_time=float('nan'), alpha=float('nan'), residual_alpha=float('nan')):
            measured = state()[1]
            with state_lock:
                high = high_latest[0]
            trace.record(phase,policy_time,alpha,residual_alpha,measured,high,current_target())

        def set_target(q, kp, kd):
            if not np.isfinite(q).all():
                raise ValueError('non-finite target')
            with command_lock:
                for i in range(12):
                    m = command.motor_cmd[i]
                    m.q, m.dq, m.tau = float(q[i]), 0., 0.
                    m.kp, m.kd = float(np.broadcast_to(kp, (12,))[i]), float(np.broadcast_to(kd, (12,))[i])

        def publish():
            try:
                tick = time.monotonic()
                while not stop.is_set():
                    state()
                    with command_lock:
                        command.crc = crc.Crc(command)
                        publisher.Write(command)
                    tick += .002
                    stop.wait(max(0, tick-time.monotonic()))
                    if time.monotonic()-tick > .002:
                        tick = time.monotonic()
            except Exception as exc:
                errors.append(repr(exc)); stop.set()

        set_target(state()[1][0], args.stand_kp, args.stand_kd)
        publisher_thread = threading.Thread(target=publish, daemon=True)
        threads.append(publisher_thread); publisher_thread.start()

        def interpolate(goal, seconds, kp, kd, phase):
            # Continuing from the last command avoids resetting support torque
            # to zero error at each hold/transition boundary.
            start = current_target()[0]
            count = max(1, math.ceil(seconds/dt))
            for i in range(count+1):
                state()
                x = i/count; alpha = x*x*(3-2*x)
                set_target(start*(1-alpha)+goal*alpha, kp, kd)
                record(phase)
                time.sleep(seconds/count)

        interpolate(np.asarray(STAND_JOINTS), args.stand_time, args.stand_kp, args.stand_kd,'rise')
        if args.stand_hold:
            interpolate(np.asarray(STAND_JOINTS), args.stand_hold, args.stand_kp, args.stand_kd,'stand_hold')
        interpolate(reference['joint_pos'][0][to_sdk], .5, args.stand_kp, args.stand_kd,'reference_align')
        align_reference_heading(reference, config['base'], state()[1][2])
        builder.reset(); raw = np.zeros(12, np.float32)
        from rl_infra.environment.robot.gains import gain_vector
        kp, kd = gain_vector(config['kp'])[to_sdk], gain_vector(config['kd'])[to_sdk]
        source_q,source_kp,source_kd = current_target()
        started = tick = time.monotonic()
        steps = math.ceil(duration/dt)
        with (args.runtime.parent/'sdk_metrics.csv').open('x', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['time_s','step','frame','state_age_us','build_obs_infer_target_us','rl_residual_alpha',
                *['q_'+n for n in SDK_NAMES], *['target_q_'+n for n in SDK_NAMES]])
            for step in range(steps):
                stamp, measured = state()
                q, dq, quat, gyro = measured
                # A broad fall-only check, not mimic tracking-error rejection.
                from rl_infra.environment.robot.kinematics import quaternion_matrix
                if quaternion_matrix(quat)[2,2] < .5:
                    raise RuntimeError('fall detected: base tilt exceeds 60 degrees')
                begin = time.monotonic()
                obs, raw, target = policy_step(config, reference, policy, builder, step, measured, raw,
                                               ramp_s=args.rl_ramp)
                alpha = residual_ramp(step,dt,args.handoff_time)
                reference_q = builder.target_reference(step)[to_sdk]
                sent_q,sent_kp,sent_kd = handoff_target(source_q,reference_q,target[to_sdk],
                    source_kp,source_kd,kp,kd,alpha)
                set_target(sent_q,sent_kp,sent_kd)
                done = time.monotonic()
                writer.writerow([done-started,step,builder.frame_index(step),(done-stamp)*1e6,(done-begin)*1e6,
                                 residual_ramp(step,dt,args.rl_ramp),
                                 *q,*sent_q])
                record('handoff' if step*dt < args.handoff_time else 'policy',step*dt,alpha,
                       residual_ramp(step,dt,args.rl_ramp))
                tick += dt
                time.sleep(max(0, tick-time.monotonic()))
                if time.monotonic()-tick > dt:
                    tick = time.monotonic()
        result.update(status='completed', samples=steps, elapsed_s=time.monotonic()-started)
    except BaseException as exc:
        result['error'] = repr(exc)
        raise
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=1)
        if publisher is not None and latest[0] is not None:
            with command_lock:
                for motor in command.motor_cmd:
                    motor.q, motor.dq, motor.kp, motor.kd, motor.tau = 2.146e9, 0., 0., 5., 0.
                try:
                    command.crc = crc.Crc(command); publisher.Write(command)
                except Exception:
                    pass
        if simulator is not None:
            import os
            import signal
            try:
                os.killpg(simulator.pid, signal.SIGTERM)
                simulator.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(simulator.pid, signal.SIGKILL); simulator.wait()
            except ProcessLookupError:
                pass
        for channel in (subscriber, high_subscriber, publisher):
            if channel is not None:
                channel.Close()
        if trace is not None:
            trace.close()
        (args.runtime.parent/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('model',type=Path)
    prep.add_argument('--project-root',type=Path,required=True)
    prep.add_argument('--output',type=Path,required=True)
    prep.add_argument('--motion')
    prep.add_argument('--loop-mode',choices=('manifest','none','repeat'))
    prep.add_argument('--loop-stationary-s',type=float)
    player = sub.add_parser('run')
    player.add_argument('runtime',type=Path)
    player.add_argument('--simulator',type=Path,required=True)
    player.add_argument('--duration',type=finite_positive)
    player.add_argument('--stand-time',type=finite_positive,default=6.)
    player.add_argument('--stand-hold',type=float,default=.5)
    player.add_argument('--stand-kp',type=finite_positive,default=60.)
    player.add_argument('--stand-kd',type=finite_positive,default=5.)
    player.add_argument('--rl-ramp',type=float,default=.5,
                        help='Smoothstep residual loading duration, seconds; 0 disables (default .5)')
    player.add_argument('--handoff-time',type=float,default=.5,
                        help='Reference baseline and Kp/Kd smooth handoff, seconds (default .5)')
    player.add_argument('--dry-run',action='store_true')
    player.add_argument('--headless',action='store_true')
    args = parser.parse_args(argv)
    if args.mode == 'prepare':
        prepare(args)
    else:
        if not math.isfinite(args.stand_hold) or args.stand_hold < 0:
            parser.error('--stand-hold must be finite and nonnegative')
        if not math.isfinite(args.rl_ramp) or args.rl_ramp < 0:
            parser.error('--rl-ramp must be finite and nonnegative')
        if not math.isfinite(args.handoff_time) or args.handoff_time < 0:
            parser.error('--handoff-time must be finite and nonnegative')
        run(args)
