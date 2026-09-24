"""New policy interface with the existing Go2 physical commissioning sequence.

Only --execute plus interactive MOVE authorizes low-level takeover. Importing or
constructing this controller never initializes DDS or sends robot commands.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

from sim2real.cli.sdk_validate import load_runtime, joint_maps, joint_target, align_reference_heading, STAND_PD

# Reuse the audited transport and commissioning sequence without modifying it.
# rl-infra is now a sibling of sim2real, not sim2real/refactor.
LEGACY = Path(os.environ.get('SIM2REAL_LEGACY_DEPLOY_DIR',
              Path(__file__).resolve().parents[4] / 'sim2real' / 'deploy')).expanduser().resolve()
_LEGACY_ERROR = None
try:
    if not (LEGACY / 'go2_stepping_real.py').is_file():
        raise ImportError(f'Go2 commissioning module missing in {LEGACY}; '
                          'set SIM2REAL_LEGACY_DEPLOY_DIR to the existing sim2real/deploy directory')
    sys.path.insert(0, str(LEGACY))
    from go2_stepping_real import RealSteppingDeploy, udp_rcvbuf_errors
    from go2_stepping_sdk import (POLICY_JOINT_NAMES, SDK_FROM_POLICY, POLICY_FROM_SDK,
                                 JOINT_LO_SDK, JOINT_HI_SDK, orientation_error)
except ImportError as _exc:
    # The audited deploy tree is optional for anything except physical takeover.
    # Keep --help and --dry-run usable by falling back to the same joint order and
    # physical limits; every real-transport path stays guarded in main().
    _LEGACY_ERROR = _exc
    from sim2real.cli.sdk_validate import SDK_NAMES
    POLICY_JOINT_NAMES = ('FL_hip_joint', 'FR_hip_joint', 'RL_hip_joint', 'RR_hip_joint',
                          'FL_thigh_joint', 'FR_thigh_joint', 'RL_thigh_joint', 'RR_thigh_joint',
                          'FL_calf_joint', 'FR_calf_joint', 'RL_calf_joint', 'RR_calf_joint')
    SDK_FROM_POLICY = [POLICY_JOINT_NAMES.index(name) for name in SDK_NAMES]
    POLICY_FROM_SDK = [SDK_NAMES.index(name) for name in POLICY_JOINT_NAMES]
    JOINT_LO_SDK = np.tile([-1.04, -1.40, -2.85], 4).astype(np.float32)
    JOINT_HI_SDK = np.tile([1.04, 3.00, -0.84], 4).astype(np.float32)

    def udp_rcvbuf_errors():
        return {}

    def orientation_error(*_args, **_kwargs):
        raise RuntimeError(f'orientation telemetry requires the legacy deploy tree: {_LEGACY_ERROR}')

    class RealSteppingDeploy:
        """Placeholder base class; real-transport methods require the legacy tree."""
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC


class CausalVelocityEMA:
    """Causal EMA used for actor joint-velocity observations.

    The native measured velocity is deliberately kept untouched for safety
    checks, telemetry and the PD derivative term.  Only the copy presented to
    the policy is filtered, matching the former validation experiment.
    """

    def __init__(self, alpha=0.5):
        alpha = float(alpha)
        if not np.isfinite(alpha) or not 0.0 < alpha <= 1.0:
            raise ValueError('velocity filter alpha must be in (0, 1]')
        self.alpha = alpha
        self.value = None

    def reset(self):
        self.value = None

    def update(self, measured):
        measured = np.asarray(measured, dtype=np.float32)
        if not np.isfinite(measured).all():
            raise ValueError('Non-finite joint velocity')
        self.value = (measured.copy() if self.value is None else
                      self.alpha * measured + (1.0 - self.alpha) * self.value)
        return self.value.copy()


class OnnxReal(RealSteppingDeploy):
    def __init__(self, args):
        # Do not call legacy __init__: it assumes the old 336-dimensional actor.
        self.args = args
        self.c, self.reference, self.policy, self.builder = load_runtime(args.runtime)
        c, r = self.c, self.reference
        self.to_sdk, self.from_sdk = joint_maps(c['names'])
        self.dt = float(c['dt'])
        legacy_order = [c['names'].index(n) for n in POLICY_JOINT_NAMES]
        # Only inherited stand-up consumes legacy-ordered reference arrays.
        self.ref_q, self.ref_dq = r['joint_pos'][:,legacy_order], r['joint_vel'][:,legacy_order]
        self.ref_quat = r['body_quat_w'][:, c['base']]
        self.cycle_s = len(self.ref_q) / float(r['fps'])
        self.action_scale = np.asarray(c['scale'], dtype=np.float32)
        self.velocity_filter = CausalVelocityEMA(args.velocity_filter_alpha)
        self.real_kp_sdk = np.full(12, args.stand_kp, np.float32)
        self.real_kd_sdk = np.full(12, args.stand_kd, np.float32)
        from sim2real.policy.gains import gain_vector
        self.policy_kp_sdk = gain_vector(c['kp'])[self.to_sdk]
        self.policy_kd_sdk = gain_vector(c['kd'])[self.to_sdk]
        self.kp_sdk, self.kd_sdk = self.real_kp_sdk.copy(), self.real_kd_sdk.copy()
        self.lower = np.asarray(c['lower'])[self.to_sdk]
        self.upper = np.asarray(c['upper'])[self.to_sdk]
        # Preserve the old physical bounds; never widen them to match training.
        self.lower = np.maximum(self.lower, JOINT_LO_SDK)
        self.upper = np.minimum(self.upper, JOINT_HI_SDK)
        if np.any(self.lower >= self.upper):
            raise ValueError('Training/physical joint limits do not intersect')
        print('[limits] physical targets use intersection of training soft limits and legacy bounds')
        self.low_state = None
        self._state_lock = threading.Lock()
        self._latest_state = self._latest_tau_est = self._latest_accelerometer = None
        for name in ('state_stamp','state_count','state_max_interval','publish_count',
                     'publish_stamp','publish_max_interval','publish_max_duration',
                     'state_read_none_count','state_invalid_count','gc_start','gc_last_end',
                     'gc_last_pause','gc_max_pause'):
            setattr(self, name, 0)
        self.udp_rcvbuf_errors_start = udp_rcvbuf_errors()
        self.release_completed = self.orientation_warning_active = False
        self.speed_warning_active = False
        self.fault = None
        self.crc = CRC()
        self.command = unitree_go_msg_dds__LowCmd_()
        self.command.head[0], self.command.head[1] = 0xFE, 0xEF
        self.command.level_flag = 0xFF
        for m in self.command.motor_cmd:
            m.mode=1; m.q=2.146e9; m.dq=16000.; m.kp=0.; m.kd=0.; m.tau=0.
        self.q_target_sdk = np.zeros(12, np.float32)
        self.command_kp_scale = 0.
        self.publish_enabled = False
        # Inherited run_real uses these options only for legacy diagnostics.
        args.diagnose_lowcmd = args.diagnose_hold = 0.
        args.diagnose_stand_cycle = False
        print(f'[interface] ONNX {self.policy.get_inputs()[0].shape}; '
              f'stand PD={args.stand_kp}/{args.stand_kd}; RL PD={c["kp"]}/{c["kd"]}; scale={c["scale"]}')
        print(f'[interface] actor joint-velocity causal EMA alpha={args.velocity_filter_alpha:.3g}'
              + (' (disabled: raw dq)' if args.velocity_filter_alpha >= 1.0 else ''))

    def read_state(self):
        if self.fault:
            raise RuntimeError(self.fault)
        return super().read_state()

    def wait_for_fresh_state(self, context='mode release'):
        previous = self.state_stamp
        deadline = time.monotonic()+self.args.state_wait
        while time.monotonic()<deadline:
            if self.fault: raise RuntimeError(self.fault)
            if self.state_stamp>previous:
                return self.read_state()
            time.sleep(.002)
        raise RuntimeError(f'No fresh LowState after {context}')

    def _publish(self):
        if not self.publish_enabled:
            return
        age = time.monotonic() - self.state_stamp
        if age > self.args.state_timeout:
            self.fault = f'LowState stale for {age:.3f}s: latched damping'
        if self.fault:
            for m in self.command.motor_cmd:
                m.kp=0.; m.kd=self.args.damp_kd; m.tau=0.; m.dq=0.
            self.command.crc = self.crc.Crc(self.command)
            self.publisher.Write(self.command)
            return
        super()._publish()

    def _safe_target(self, target):
        if not np.isfinite(target).all():
            raise ValueError('Non-finite joint target')
        return np.clip(target, self.lower, self.upper).astype(np.float32)

    def interpolate(self, goal_sdk, duration, kp, kd):
        # Same smoothstep as legacy, but do not wait indefinitely on stale DDS.
        start = self.read_state()[0]
        self.kp_sdk[:], self.kd_sdk[:] = kp, kd
        for step in range(max(1, round(duration/self.dt)) + 1):
            self.read_state()
            alpha = step / max(1, round(duration/self.dt))
            alpha = alpha*alpha*(3-2*alpha)
            self.q_target_sdk = self._safe_target((1-alpha)*start + alpha*goal_sdk)
            self.command_kp_scale = 1.
            time.sleep(self.dt)

    def _check_runtime_state(self, q_sdk, dq_sdk, quat, reference_quat):
        # Do not change the legacy controller's independent safety settings.
        if not np.isfinite(np.concatenate((q_sdk,dq_sdk,quat))).all():
            raise RuntimeError('Non-finite robot state')
        voltage=float(self.low_state.power_v)
        temperature=float(max(m.temperature for m in self.low_state.motor_state[:12]))
        if not np.isfinite([voltage,temperature]).all():
            raise RuntimeError('Invalid voltage/temperature telemetry')
        if voltage < self.args.min_voltage:
            raise RuntimeError(f'battery voltage dropped to {voltage:.2f}V')
        if temperature > self.args.max_temperature:
            raise RuntimeError(f'motor temperature reached {temperature:.1f}C')
        index=int(np.argmax(np.abs(dq_sdk)))
        speed=float(abs(dq_sdk[index]))
        if speed > self.args.max_joint_speed:
            if self.args.joint_speed_mode=='stop':
                raise RuntimeError(f'joint speed {speed:.2f}rad/s exceeds runtime limit')
            if not self.speed_warning_active:
                from sim2real.cli.sdk_validate import SDK_NAMES
                print(f'[WARNING] {SDK_NAMES[index]} speed={speed:.2f}rad/s '
                      f'> {self.args.max_joint_speed:.2f}; no speed abort, operator must stop if needed')
            self.speed_warning_active=True
        else:
            self.speed_warning_active=False
        return orientation_error(quat,reference_quat),voltage,temperature

    def rollout_stages(self, rows):
        if self.args.stand_only:
            print('[stand-only] standing/reference transition complete; no RL executed')
            return
        quat = self.read_state()[2]
        align_reference_heading(self.reference, self.c['base'], quat)
        self.builder.reset()
        self.velocity_filter.reset()
        self.kp_sdk[:], self.kd_sdk[:] = self.policy_kp_sdk, self.policy_kd_sdk
        self.command_kp_scale = 1.
        raw = np.zeros(12, np.float32)
        reference_q = self.reference['joint_pos']
        target = joint_target(reference_q[0], raw, self.c)
        tick = time.monotonic()
        misses = 0
        for step in range(max(1, round(self.args.duration/self.dt))):
            self.read_state()  # includes latched publisher/watchdog fault
            q, dq, quat, gyro, accel, tau = self.read_state_with_tau_and_accel()
            frame = self.builder.frame_index(step)
            error, voltage, temperature = self._check_runtime_state(q, dq, quat, self.builder.reference_quaternion(step))
            # Real hardware keeps a failure guard; sim2sim's no-termination option does not apply.
            if error > self.args.orientation_abort:
                raise RuntimeError(f'Reference orientation error {error:.3f}rad: stopping RL')
            actor_dq = self.velocity_filter.update(dq[self.from_sdk])
            obs = self.builder.build(step=step,base_quat=quat,omega_body=gyro,
                                     q=q[self.from_sdk],dq=actor_dq,raw=raw)
            raw = self.policy.run(None, {'observation_history':obs})[0][0]
            endpoint_q = self.builder.target_reference(step)
            target = joint_target(endpoint_q, raw, self.c)
            self.q_target_sdk = self._safe_target(target[self.to_sdk])
            rows.append([step*self.dt, frame, error, voltage, temperature,
                         *obs[0], *raw, *endpoint_q, *target, *self.q_target_sdk[self.from_sdk],
                         *q[self.from_sdk], *dq[self.from_sdk], *tau[self.from_sdk]])
            tick += self.dt
            delay = tick-time.monotonic()
            misses = misses+1 if delay < 0 else 0
            if misses >= self.args.max_consecutive_misses:
                raise RuntimeError('Repeated policy deadline misses')
            time.sleep(max(0., delay))

    def write_log(self, rows):
        if not rows:
            return
        self.args.log.parent.mkdir(parents=True, exist_ok=True)
        with self.args.log.open('x', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['time','frame','orientation_error','battery_voltage','max_motor_temperature',
                             *[f'obs_{i}' for i in range(self.policy.get_inputs()[0].shape[1])],
                             *[f'{field}_{n}' for field in ('action','ref_q','target_q','sent_q','measured_q','measured_dq','tau_est')
                               for n in self.c['names']]])
            writer.writerows(rows)
        print(f'[log] {self.args.log}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runtime',type=Path)
    p.add_argument('--iface',required=True)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--dry-run',action='store_true',help='Offline model check; no DDS')
    p.add_argument('--stand-only',action='store_true',help='Stand and transition to reference; no RL')
    p.add_argument('--duration',type=float,default=5.)
    p.add_argument('--joint-speed-mode',choices=('warn','stop'),default='warn',
                   help='Runtime joint overspeed warns by default; stop restores automatic abort')
    p.add_argument('--velocity-filter-alpha', type=float, default=1.0,
                   help='Causal EMA alpha for actor joint-velocity observations; default 1.0 feeds raw dq (no filtering)')
    for name, value in dict(stand_time=8.,stand_kp=STAND_PD[0],stand_kd=STAND_PD[1],official_stand_hold_time=1.,
                            track_start_time=2.,hold_time=3.,prestand_damp_time=4.,damp_time=4.,damp_kd=5.,
                            lowcmd_rate=500.,state_wait=10.,state_timeout=.1,preflight_time=2.,
                            min_voltage=24.,max_temperature=70.,preflight_tilt=.55,
                            preflight_joint_speed=1.,max_joint_speed=18.,orientation_abort=.55).items():
        p.add_argument('--'+name.replace('_','-'),type=float,default=value)
    p.add_argument('--max-consecutive-misses',type=int,default=5)
    a=p.parse_args()
    for name,value in vars(a).items():
        if isinstance(value,float) and (not np.isfinite(value) or value<=0):
            p.error(f'{name} must be finite and positive')
    if a.max_consecutive_misses<1: p.error('max-consecutive-misses must be positive')
    if not 0. < a.velocity_filter_alpha <= 1.: p.error('velocity-filter-alpha must be in (0, 1]')
    if a.execute and a.dry_run: p.error('--execute cannot be combined with --dry-run')
    if _LEGACY_ERROR is not None and not a.dry_run:
        p.error(f'Real commissioning requires the legacy deploy tree: {_LEGACY_ERROR}')
    a.domain_id=0
    a.log=a.runtime.parent/'real_metrics.csv'
    if a.log.exists(): raise FileExistsError(a.log)
    controller=OnnxReal(a)
    if a.dry_run:
        print('[offline] model and interface check passed; no DDS initialized')
        return
    if a.iface=='lo': p.error('Use onnxplay.sh for loopback simulation, not the real controller')
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(a.domain_id,a.iface)
    controller.run_real()


if __name__=='__main__':
    main()
