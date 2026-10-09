"""Physical collection entry. Offline by default; hardware execution is operator-only."""
import argparse
import signal
import json
import math
from pathlib import Path
import threading
import time

import numpy as np

from rl_infra.collection import sdk
from rl_infra.collection.recorder import Recorder
from rl_infra.collection.periodic import PeriodicThread


def controller_class():
    # Keep --help and parser checks independent of SDK and transport imports.
    from rl_infra.backends.unitree.joints import JOINT_HI_SDK, JOINT_LO_SDK, POLICY_JOINT_NAMES
    from rl_infra.cli.onnx_real import OnnxReal

    class CollectReal(OnnxReal):
        _make_publish_thread = staticmethod(PeriodicThread)
        def __init__(self, args):
            # Data collection is operator-supervised: never convert a joint
            # speed excursion into an automatic rollout abort, even if a stale
            # command line contains --joint-speed-mode stop.
            args.joint_speed_mode = 'warn'
            super().__init__(args)
            self.c, self.reference, self.policy, self.builder = sdk.load(args.runtime)
            c, r = self.c, self.reference
            if getattr(args, 'rl_kd', None) is not None:
                self.policy_kd_sdk[:] = args.rl_kd
                print(f'[PD override] RL Kp={c["kp"]}, Kd={args.rl_kd} (training Kd={c["kd"]}); stand/damping unchanged')
            legacy_order = [c['names'].index(n) for n in POLICY_JOINT_NAMES]
            self.ref_q, self.ref_dq = r['joint_pos'][:, legacy_order], r['joint_vel'][:, legacy_order]
            self.ref_quat = r['body_quat_w'][:, c['base']]
            self.cycle_s = len(self.ref_q)*self.dt
            self.collection_lock = threading.RLock()
            self.collection_command_lock = threading.RLock()
            self.collection_transport_lock = threading.RLock()
            self.collection_latest = None
            self.collection_seq = self.collection_publish_seq = 0
            self.collection_step = -1
            self.collection_status = 'not_executed'
            self.collection_error = None
            self.collection_record_failed = False
            self.recorder = None
            self.collection_stop = threading.Event()

        def initialize(self):
            super().initialize()
            owner, transport = self, self.publisher

            class RecordedPublisher:
                def Write(self, command):
                    stamp = time.monotonic()
                    result = transport.Write(command)
                    if owner.recorder is not None and not owner.collection_record_failed:
                        motors = [command.motor_cmd[i] for i in owner.from_sdk]
                        try:
                            owner.recorder.write('commands', dict(
                                publish_seq=owner.collection_publish_seq, step=getattr(owner, 'collection_sent_step', owner.collection_step),
                                host_monotonic_s=stamp,
                                sent_q=np.array([m.q for m in motors]), sent_dq=np.array([m.dq for m in motors]),
                                kp=np.array([m.kp for m in motors]), kd=np.array([m.kd for m in motors]),
                                feedforward_tau=np.array([m.tau for m in motors]),
                                write_accepted=result is not False,
                                safety_fault=owner.fault or ''))
                            owner.collection_publish_seq += 1
                        except Exception as exc:
                            # A disk failure must latch the fault, but must not
                            # abort the inherited final 25-command damping burst.
                            owner.collection_record_failed = True
                            owner.fault = 'Command recording failed: '+str(exc)
                            owner.collection_error = str(exc)
                    if result is False:
                        raise RuntimeError('DDS rejected command write; use the independent emergency stop if needed')
                    return result

                def __getattr__(self, name):
                    return getattr(transport, name)

            self.publisher = RecordedPublisher()

        def _state_reader_loop(self):
            try:
                while not self.collection_stop.is_set():
                    message = self.subscriber.Read(timeout=.1)
                    if message is None:
                        self.state_read_none_count += 1
                        continue
                    try:
                        self._on_state(message)
                    except RuntimeError:
                        self.state_invalid_count += 1
            except Exception as exc:
                self.fault = 'Reader failure: '+str(exc)
                self.collection_error = str(exc)

        def finish(self):
            self.publish_enabled = False
            if hasattr(self, 'thread'):
                self.thread.Wait(1.)
            self.collection_stop.set()
            if hasattr(self, 'state_reader_thread'):
                self.state_reader_thread.join(timeout=1.)
            with self.collection_lock, self.collection_transport_lock, self.collection_command_lock:
                self.recorder = None
            for name in ('subscriber', 'publisher'):
                transport = getattr(self, name, None)
                if transport is not None:
                    transport.Close()

        def damp(self):
            # Serialize the inherited final damping burst with the last periodic
            # publication. RecordedPublisher also captures this direct-write path.
            with self.collection_transport_lock:
                super().damp()

        def _on_state(self, message):
            try:
                with self.collection_lock:
                    sample = sdk.feedback_row(message, self.from_sdk, self.collection_seq, time.monotonic())
                    self.collection_seq += 1
                    if self.recorder is not None:
                        self.recorder.write('feedback', sample)
                    if not sample['valid']:
                        raise RuntimeError('Invalid native feedback')
                    super()._on_state(message)
                    self.collection_latest = sample
            except Exception as exc:
                self.fault = 'Collection/state fault: '+str(exc)
                self.collection_error = str(exc)
                raise

        def _publish(self):
            try:
                # Serialize only command-object ownership with final damping;
                # policy updates do not acquire this transport lock.
                with self.collection_transport_lock:
                    if not self.publish_enabled:
                        return
                    started = time.monotonic()
                    previous = getattr(self, 'publish_stamp', 0.)
                    self.publish_stamp = started
                    self.publish_count = getattr(self, 'publish_count', 0)+1
                    if previous:
                        self.publish_max_interval = max(getattr(self, 'publish_max_interval', 0.), started-previous)
                    age = time.monotonic()-self.state_stamp
                    if age > self.args.state_timeout:
                        self.fault = f'LowState stale for {age:.3f}s: latched damping'
                    if self.fault:
                        for motor in self.command.motor_cmd:
                            motor.kp=0.; motor.kd=self.args.damp_kd; motor.tau=0.; motor.dq=0.
                    else:
                        with self.collection_command_lock:
                            q = self.q_target_sdk.copy()
                            kp = self.kp_sdk.copy()*self.command_kp_scale
                            kd = self.kd_sdk.copy()*self.command_kp_scale
                            self.collection_sent_step = self.collection_step
                        # Preserve the inherited publisher's independent limits.
                        q = np.clip(q, JOINT_LO_SDK, JOINT_HI_SDK)
                        for i in range(12):
                            motor = self.command.motor_cmd[i]
                            motor.q=float(q[i]); motor.dq=0.; motor.tau=0.
                            motor.kp=float(kp[i]); motor.kd=float(kd[i])
                    self.command.crc = self.crc.Crc(self.command)
                    self.publisher.Write(self.command)
                    self.publish_max_duration = max(getattr(self, 'publish_max_duration', 0.), time.monotonic()-started)
            except Exception as exc:
                # Latch the existing damping watchdog path; do not keep acting
                # after an unrecordable command or a failed DDS write.
                self.fault = 'Publish/record failure: '+str(exc)
                self.collection_error = str(exc)

        def rollout_stages(self, rows):
            if self.args.stand_only:
                self.collection_status = 'stand_only_completed'
                return
            # Preserve the exported reference. No hidden heading-only mutation
            # of quaternion arrays without matching position/velocity rotation.
            self.builder.reset()
            self.velocity_filter.reset()
            self.kp_sdk[:], self.kd_sdk[:] = self.policy_kp_sdk, self.policy_kd_sdk
            self.command_kp_scale = 1.
            raw = np.zeros(12, np.float32)
            target = sdk.target(self.reference['joint_pos'][0], raw, self.c)
            tick = time.monotonic()
            misses = 0
            self.collection_status = 'running'
            try:
                for step in range(math.ceil(self.args.duration/self.dt)):
                    start = time.monotonic()
                    with self.collection_lock:
                        self.read_state()  # Existing stale-feedback and fault checks.
                        sample = self.collection_latest
                    selected_at = time.monotonic()
                    if sample is None or selected_at-sample['host_monotonic_s'] > self.args.state_timeout:
                        raise RuntimeError('Collection feedback stale')
                    frame = self.builder.frame_index(step, offset=1)
                    reference_time = float(self.builder.times(step,[1])[0])
                    reference = sdk.reference_row(self.c,self.reference,time_s=reference_time)
                    q, dq, quat = sample['measured_q'], sample['measured_dq'], sample['base_quat_w']
                    error, _, _ = self._check_runtime_state(q[self.to_sdk],dq[self.to_sdk],quat,self.builder.reference_quaternion(step))
                    if error > self.args.orientation_abort:
                        raise RuntimeError('Reference orientation safety threshold exceeded')
                    actor_dq = self.velocity_filter.update(dq)
                    obs = self.builder.build(step=step,base_quat=quat/np.linalg.norm(quat),
                                             omega_body=sample['gyro_b'],q=q,dq=actor_dq,raw=raw)
                    raw = self.policy.run(None, {'observation_history':obs})[0][0]
                    target = sdk.target(self.builder.target_reference(step),raw,self.c)
                    safe = self._safe_target(target[self.to_sdk])
                    with self.collection_command_lock:
                        self.q_target_sdk = safe
                        self.collection_step = step
                    row = dict(sample)
                    row.update(host_monotonic_s=selected_at, feedback_host_monotonic_s=sample['host_monotonic_s'],
                               step=step, episode=0, episode_step=step, start_phase_s=0., reference_time_s=reference_time,
                               cycle=int(((step+1)*self.dt)/self.builder.period), frame=frame, phase='pre_action',
                               state_age_s=selected_at-sample['host_monotonic_s'], obs=obs[0],
                               actor_filtered_dq=actor_dq.copy(), action=raw,
                               target_q=target, safety_target_q=safe[self.from_sdk],
                               safety_clipped=bool(np.any(np.abs(target-safe[self.from_sdk])>1e-6)),
                               orientation_error_rad=error,
                               **reference,
                               joint_rms_rad=float(np.sqrt(np.mean((q-reference['ref_q'])**2))))
                    self.recorder.write('control', row)
                    tick += self.dt
                    now = time.monotonic()
                    self.recorder.write('timing', dict(step=step, control_elapsed_s=now-start, overrun_s=max(0., now-tick)))
                    misses = misses+1 if now > tick else 0
                    if misses >= self.args.max_consecutive_misses:
                        raise RuntimeError('Repeated policy deadline misses')
                    time.sleep(max(0., tick-time.monotonic()))
                self.collection_status = 'completed'
            except BaseException as exc:
                self.collection_status = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'error'
                self.collection_error = str(exc)
                raise

        def write_log(self, rows):
            # Legacy run_real calls this after its damping sequence. Native
            # streams remain open until outer cleanup, not just rollout end.
            pass

    return CollectReal


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runtime', type=Path)
    p.add_argument('--iface', help='Required only for explicit execution; never auto-selected')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--stand-only', action='store_true')
    p.add_argument('--duration', type=float, default=5.)
    p.add_argument('--rl-kd', type=float, default=None,
                   help='Override RL-stage Kd only; default uses training Kd')
    p.add_argument('--velocity-filter-alpha', type=float, default=1.0,
                   help='Causal EMA alpha for actor joint-velocity observations; default 1.0 feeds raw dq (no filtering)')
    # Overspeed is diagnostic only during collection. The operator decides
    # when to stop; communication, telemetry and invalid-state watchdogs remain.
    p.add_argument('--joint-speed-mode', choices=('warn', 'stop'), default='warn')
    for name, value in dict(stand_time=8., stand_kp=60., stand_kd=5., official_stand_hold_time=1.,
                            track_start_time=2., hold_time=3., prestand_damp_time=4., damp_time=4., damp_kd=5.,
                            lowcmd_rate=500., state_wait=10., state_timeout=.1, preflight_time=2.,
                            min_voltage=24., max_temperature=70., preflight_tilt=.55,
                            preflight_joint_speed=1., max_joint_speed=18., orientation_abort=.55).items():
        p.add_argument('--'+name.replace('_', '-'), type=float, default=value)
    p.add_argument('--max-consecutive-misses', type=int, default=5)
    a = p.parse_args(argv)
    if a.execute and (a.dry_run or not a.iface or a.iface == 'lo'):
        p.error('Execution requires an explicit physical interface, and forbids dry-run/loopback')
    for name, value in vars(a).items():
        if isinstance(value, float) and (not math.isfinite(value) or value <= 0):
            p.error(name+' must be finite and positive')
    if a.max_consecutive_misses < 1:
        p.error('max-consecutive-misses must be positive')
    if not 0. < a.velocity_filter_alpha <= 1.:
        p.error('velocity-filter-alpha must be in (0, 1]')
    a.domain_id = 0
    a.log = a.runtime.parent/'unused_legacy.csv'
    return a


def main(argv=None):
    args = parse_args(argv)
    c, r, policy, builder = sdk.load(args.runtime)
    if c['backend'] != 'real':
        raise ValueError('Expected real collection profile')
    if not args.execute:
        from rl_infra.cli.onnx_real import CausalVelocityEMA
        velocity_filter = CausalVelocityEMA(args.velocity_filter_alpha)
        raw = np.zeros(12, np.float32)
        target = sdk.target(r['joint_pos'][0], raw, c)
        actor_dq = velocity_filter.update(r['joint_vel'][0])
        obs = builder.build(step=0,base_quat=r['body_quat_w'][0,c['base']],omega_body=np.zeros(3),
                            q=r['joint_pos'][0],dq=actor_dq,raw=raw)
        sdk.target(r['joint_pos'][0], policy.run(None, {'observation_history':obs})[0][0], c)
        print(json.dumps({'status':'offline_passed', 'DDS_initialized':False, 'robot_commands_sent':0,
                          'training_rl_kd':c['kd'], 'effective_rl_kd':args.rl_kd if args.rl_kd is not None else c['kd'],
                          'observation_shape':list(obs.shape), 'velocity_filter_alpha':args.velocity_filter_alpha,
                          'hardware_verified':False}))
        return
    # This branch is exclusively for the human operator. Agent verification must
    # never invoke it. The inherited run_real also requires interactive MOVE.
    controller = controller_class()(args)
    meta = sdk.metadata(c)
    meta.update(requested_duration_s=args.duration, interface=args.iface,
                training_rl_kd=c['kd'], effective_rl_kd=controller.policy_kd_sdk.tolist(),
                effective_rl_kp=controller.policy_kp_sdk.tolist(),
                lowcmd_target_hz=args.lowcmd_rate,
                actor_dq_filter=dict(kind='none' if args.velocity_filter_alpha >= 1.0 else 'causal_ema',
                                     alpha=args.velocity_filter_alpha,
                                     initialization='first measured sample; reset at RL start',
                                     scope='actor joint_vel_rel only; raw feedback and PD unchanged'),
                physical_safety_lower=controller.lower.tolist(), physical_safety_upper=controller.upper.tolist(),
                hardware_verified=False, safety_protocol='existing RealSteppingDeploy commissioning/damping')
    recorder = Recorder(args.runtime.parent/'data', meta)
    controller.recorder = recorder
    from rl_infra.collection.memory_recorder import termination_interrupt
    original_sigterm = signal.signal(signal.SIGTERM, termination_interrupt)
    try:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        ChannelFactoryInitialize(0, args.iface)
        controller.run_real()
        if controller.collection_status not in ('completed', 'stand_only_completed', 'interrupted'):
            controller.collection_status = 'error'
            controller.collection_error = controller.collection_error or 'Commissioning did not reach completed rollout; inspect console log'
    except BaseException as exc:
        controller.collection_status = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'error'
        controller.collection_error = str(exc)
        raise
    finally:
        try:
            controller.finish()
        finally:
            if controller.fault:
                controller.collection_status = 'error'
            try:
                recorder.close(controller.collection_status, error=controller.collection_error, watchdog_fault=controller.fault,
                               publish_scheduler=controller.thread.summary() if hasattr(controller, 'thread') else None)
            finally:
                signal.signal(signal.SIGTERM, original_sigterm)
    if controller.collection_status == 'error' or controller.fault:
        raise RuntimeError(controller.collection_error or controller.fault)


if __name__ == '__main__':
    main()
