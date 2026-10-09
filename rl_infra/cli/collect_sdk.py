"""Isolated loopback DDS simulation collection; never targets real hardware."""
import argparse
import json
import math
import signal
from pathlib import Path
import subprocess
import threading
import time

import numpy as np

from rl_infra.collection import sdk
from rl_infra.collection.recorder import Recorder, sha256
from rl_infra.collection.memory_recorder import termination_interrupt
from rl_infra.collection.periodic import PeriodicThread
from rl_infra.cli.sdk_validate import STAND_PD, joint_maps


def run(args):
    c, r, policy, builder = sdk.load(args.runtime)
    if c['backend'] != 'sdk_sim2sim':
        raise ValueError('Runtime is not an isolated SDK simulation profile')
    from rl_infra.collection.simulator_audit import validate as validate_simulator
    validate_simulator(c['simulator_audit'], args.simulator)
    raw = np.zeros(12, np.float32)
    target = sdk.target(r['joint_pos'][0], raw, c)
    obs = builder.build(step=0,base_quat=r['body_quat_w'][0,c['base']],omega_body=np.zeros(3),
                        q=r['joint_pos'][0],dq=r['joint_vel'][0],raw=raw)
    sdk.target(r['joint_pos'][0], policy.run(None, {'observation_history':obs})[0][0], c)
    if args.dry_run:
        print(json.dumps({'status':'offline_passed', 'DDS_initialized':False, 'obs_shape':list(obs.shape)}))
        return
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_, SportModeState_
    from unitree_sdk2py.utils.crc import CRC
    to_sdk, from_sdk = joint_maps(c['names'])
    stop = threading.Event()
    state_lock, command_lock = threading.Lock(), threading.Lock()
    latest, faults = [None], []
    threads = []
    simulator = None
    publisher = None
    publish_thread = None
    pending_command = [None]
    status = 'error'
    meta = sdk.metadata(c)
    meta['benchmark_discard'] = args.benchmark_discard
    lowcmd_rate = getattr(args, 'lowcmd_rate', 500.)
    meta['lowcmd_target_hz'] = lowcmd_rate
    meta.update(simulator_binary_sha256=sha256(args.simulator), domain_id=77, interface='lo',
                simulator_audit=c['simulator_audit'],
                simulator_model_verification='Exact launch assets independently inspected; see simulator_audit.evidence_scope',
                heading_alignment='none; exported reference remains unchanged')
    recorder = Recorder(args.runtime.parent/'data', meta)
    command = unitree_go_msg_dds__LowCmd_()
    command.head[0], command.head[1], command.level_flag = 0xFE, 0xEF, 0xFF
    for motor in command.motor_cmd:
        motor.mode=1; motor.q=2.146e9; motor.dq=16000.; motor.kp=0.; motor.kd=0.; motor.tau=0.
    crc = CRC()
    original_sigterm = signal.signal(signal.SIGTERM, termination_interrupt)
    try:
        simulator = subprocess.Popen([str(args.simulator.resolve()), '-r', 'go2', '-n', 'lo', '-i', '77', '-s', c['simulator_audit']['scene']],
                                     cwd=args.simulator.resolve().parent)
        ChannelFactoryInitialize(77, 'lo')
        publisher = ChannelPublisher('rt/lowcmd', LowCmd_); publisher.Init()
        subscriber = ChannelSubscriber('rt/lowstate', LowState_); subscriber.Init()
        high_subscriber = ChannelSubscriber('rt/sportmodestate', SportModeState_); high_subscriber.Init()

        def receive_high():
            seq = 0
            try:
                while not stop.is_set():
                    message = high_subscriber.Read(timeout=.1)
                    if message is None:
                        continue
                    # C++ bridge publishes frame_pos/frame_vel sensors at the
                    # IMU site, not the base link origin. Keep a separate stream.
                    recorder.write('imu_site_state', dict(
                        feedback_seq=seq, host_monotonic_s=time.monotonic(),
                        imu_site_pos_w=np.array(message.position, dtype=float),
                        imu_site_lin_vel_w=np.array(message.velocity, dtype=float)))
                    seq += 1
            except Exception as exc:
                faults.append(str(exc)); stop.set()

        def receive():
            seq = 0
            try:
                while not stop.is_set():
                    msg = subscriber.Read(timeout=.1)
                    if msg is None:
                        continue
                    sample = sdk.feedback_row(msg, from_sdk, seq, time.monotonic(), 'sdk_sim2sim')
                    recorder.write('feedback', sample)
                    seq += 1
                    if not sample['valid']:
                        raise ValueError('Invalid DDS feedback; stopping simulation')
                    with state_lock:
                        latest[0] = sample
            except Exception as exc:
                faults.append(str(exc)); stop.set()

        def state():
            if simulator.poll() is not None or stop.is_set():
                raise RuntimeError('Simulator/transport stopped: '+str(faults))
            with state_lock:
                sample = latest[0]
            if sample is None or time.monotonic()-sample['host_monotonic_s'] > .1:
                raise RuntimeError('DDS feedback missing/stale')
            return sample

        def send(values, step, kp=None, kd=None):
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite command')
            # Publish an immutable snapshot of target/step/gains. Only the
            # publishing thread owns and mutates the DDS command object.
            snapshot = (tuple(float(value) for value in values[to_sdk]), step, kp, kd)
            with command_lock:
                pending_command[0] = snapshot

        publish_seq = [0]
        from rl_infra.policy.gains import gain_vector
        kp_sdk, kd_sdk = gain_vector(c['kp'])[to_sdk], gain_vector(c['kd'])[to_sdk]
        # Standing/transition follows the physical controller's PD; only the
        # collected RL phase uses the exported kp/kd.
        stand_kp_sdk = gain_vector(args.stand_kp)[to_sdk]
        stand_kd_sdk = gain_vector(args.stand_kd)[to_sdk]
        def publish():
            try:
                sample = state()
                with command_lock:
                    values, step, kp, kd = pending_command[0]
                kp = kp_sdk if kp is None else kp
                kd = kd_sdk if kd is None else kd
                for i, value in enumerate(values):
                    m = command.motor_cmd[i]
                    m.q=value; m.dq=0.; m.kp=float(kp[i]); m.kd=float(kd[i]); m.tau=0.
                command.crc = crc.Crc(command)
                stamp = time.monotonic()
                accepted = publisher.Write(command)
                if accepted is False:
                    raise RuntimeError('DDS rejected command write')
                row = dict(publish_seq=publish_seq[0], step=step, host_monotonic_s=stamp,
                           feedback_seq=sample['feedback_seq'],
                           sent_q=np.array([command.motor_cmd[i].q for i in from_sdk]),
                           kp=c['kp'], kd=c['kd'])
                recorder.write('commands', row)
                publish_seq[0] += 1
            except Exception as exc:
                faults.append(str(exc)); stop.set()

        thread = threading.Thread(target=receive, daemon=True); threads.append(thread); thread.start()
        thread = threading.Thread(target=receive_high, daemon=True); threads.append(thread); thread.start()
        deadline = time.monotonic()+30
        while latest[0] is None:
            if stop.is_set() or simulator.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('No simulator feedback: '+str(faults))
            time.sleep(.02)
        initial = state()['measured_q'].copy()
        send(initial, -1, stand_kp_sdk, stand_kd_sdk)
        publish_thread = PeriodicThread(1./lowcmd_rate, publish, name='go2_sim_lowcmd', stop=stop)
        threads.append(publish_thread); publish_thread.Start()
        start = time.monotonic()
        while time.monotonic()-start < args.stand_time:
            state()
            alpha = min(1., (time.monotonic()-start)/args.stand_time)
            alpha = alpha*alpha*(3-2*alpha)
            send((1-alpha)*initial+alpha*target, -1, stand_kp_sdk, stand_kd_sdk)
            time.sleep(c['dt'])
        builder.reset()
        tick = time.monotonic()
        for step in range(math.ceil(c['duration_s']/c['dt'])):
            start = time.monotonic()
            sample = state()
            selected_at = time.monotonic()
            frame = builder.frame_index(step, offset=1)
            reference_time = float(builder.times(step,[1])[0])
            reference = sdk.reference_row(c,r,time_s=reference_time)
            quat = sample['base_quat_w']/np.linalg.norm(sample['base_quat_w'])
            obs = builder.build(step=step,base_quat=quat,omega_body=sample['gyro_b'],
                                q=sample['measured_q'],dq=sample['measured_dq'],raw=raw)
            raw = policy.run(None, {'observation_history':obs})[0][0]
            target = sdk.target(builder.target_reference(step), raw, c)
            send(target, step)
            row = dict(sample)
            row.update(host_monotonic_s=selected_at, feedback_host_monotonic_s=sample['host_monotonic_s'],
                       step=step, episode=0, episode_step=step, start_phase_s=0., reference_time_s=reference_time,
                       cycle=int(((step+1)*c['dt'])/builder.period), frame=frame, phase='pre_action',
                       state_age_s=selected_at-sample['host_monotonic_s'], obs=obs[0], action=raw,
                       target_q=target, **reference,
                       joint_rms_rad=float(np.sqrt(np.mean((sample['measured_q']-reference['ref_q'])**2))))
            recorder.write('control', row)
            tick += c['dt']
            now = time.monotonic()
            recorder.write('timing', dict(step=step, control_elapsed_s=now-start, overrun_s=max(0., now-tick)))
            time.sleep(max(0., tick-time.monotonic()))
        status = 'completed'
    except KeyboardInterrupt:
        status = 'interrupted'
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=2)
        # This shutdown is only for a subprocess simulator on lo/domain 77.
        if simulator is not None and simulator.poll() is None:
            simulator.terminate()
            try:
                simulator.wait(timeout=5)
            except subprocess.TimeoutExpired:
                simulator.kill(); simulator.wait()
        try:
            recorder.close(status, transport_faults=faults,
                           publish_scheduler=None if publish_thread is None else publish_thread.summary())
        finally:
            signal.signal(signal.SIGTERM, original_sigterm)
    print(json.dumps({'status':status, 'directory':str(recorder.directory)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('model', type=Path); p.add_argument('--project-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--duration', type=float, default=60.)
    p.add_argument('--backend', choices=('sdk_sim2sim', 'real'), default='sdk_sim2sim')
    p.add_argument('--simulator', type=Path)
    p = sub.add_parser('run')
    p.add_argument('runtime', type=Path); p.add_argument('--simulator', type=Path, required=True)
    p.add_argument('--dry-run', action='store_true'); p.add_argument('--stand-time', type=float, default=3.)
    p.add_argument('--stand-kp', type=float, default=STAND_PD[0]); p.add_argument('--stand-kd', type=float, default=STAND_PD[1])
    p.add_argument('--benchmark-discard', action='store_true', help='Timings-only baseline; not a collection')
    p.add_argument('--lowcmd-rate', type=float, default=500., help='LowCmd target Hz; shared deadline scheduler with real collection')
    args = parser.parse_args()
    if args.mode == 'prepare':
        sdk.prepare(args.model.resolve(), args.project_root.resolve(), args.output.resolve(), args.backend, args.duration, args.simulator)
    else:
        limits = (args.stand_time, args.lowcmd_rate, args.stand_kp, args.stand_kd)
        if not all(math.isfinite(value) and value > 0 for value in limits):
            parser.error('stand-time, lowcmd-rate, stand-kp and stand-kd must be positive and finite')
        run(args)


if __name__ == '__main__':
    main()
