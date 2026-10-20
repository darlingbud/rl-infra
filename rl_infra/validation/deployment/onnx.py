"""Single native ONNX policy on Go2; --execute and MOVE are required for motion."""
import argparse
import csv
import gc
from pathlib import Path
import resource
import time
import numpy as np

from rl_infra.backends.unitree.joints import (JOINT_HI_SDK, JOINT_LO_SDK, POLICY_JOINT_NAMES,
                                             SDK_FROM_POLICY, orientation_error)
from rl_infra.backends.unitree.session import RealSession
from rl_infra.validation.deployment.runtime import load_runtime, joint_maps, joint_target, align_reference_heading, residual_ramp, STAND_PD

REAL_TIMING_FIELDS = (
    'wall_time_s', 'cycle_dt_s', 'state_age_s', 'lowstate_interval_s',
    'read_state_s', 'build_obs_s', 'inference_s', 'target_update_s',
    'cycle_work_s', 'sleep_budget_s', 'overrun_s', 'consecutive_misses',
    'deadline_resync', 'lowcmd_publish_age_s', 'lowcmd_publish_interval_s',
    'lowcmd_publish_max_interval_s', 'lowcmd_publish_duration_s',
    'lowcmd_encode_s', 'lowcmd_crc_s', 'lowcmd_write_s',
    'gc_generation', 'gc_pause_s', 'gc_collected', 'gc_uncollectable',
    'gc_count_0', 'gc_count_1', 'gc_count_2',
    'voluntary_ctx_switches', 'involuntary_ctx_switches',
    'minor_faults', 'major_faults',
)

class NumpyLogBuffer:
    """Fixed-capacity numeric telemetry storage with no retained Python rows."""

    def __init__(self, capacity, width):
        self.array = np.empty((int(capacity), int(width)), dtype=np.float64)
        # Fault in every page before the real-time region; malloc/np.empty alone
        # reserves virtual memory and can otherwise defer minor page faults to motion.
        self.array.fill(np.nan)
        self.size = 0

    def append(self, row):
        if self.size >= len(self.array):
            raise RuntimeError('real telemetry buffer capacity exceeded')
        if len(row) != self.array.shape[1]:
            raise ValueError(f'real telemetry row width {len(row)} != {self.array.shape[1]}')
        self.array[self.size] = row
        self.size += 1

    def __bool__(self):
        return self.size > 0

    def __len__(self):
        return self.size

    def __iter__(self):
        return iter(self.array[:self.size])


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


def pace_policy_deadline(tick, dt, misses, max_misses, mode, now):
    """Advance one policy deadline and decide whether an overrun is fatal.

    Warning mode deliberately re-anchors the schedule after a run of misses.  Without
    that re-anchor, one scheduler stall leaves every following deadline in the past and
    makes the controller execute a burst of catch-up iterations.
    """
    tick += dt
    delay = tick - now
    misses = misses + 1 if delay < 0 else 0
    warning = None
    if misses >= max_misses:
        if mode == 'abort':
            raise RuntimeError('Repeated policy deadline misses')
        warning = (misses, max(0.0, -delay))
        tick = now
        delay = 0.0
        misses = 0
    return tick, misses, delay, warning


def physical_joint_limits(package_lower, package_upper, to_sdk):
    """Intersect package and official limits in the command's float32 domain."""
    lower = np.asarray(package_lower, dtype=np.float32)[to_sdk]
    upper = np.asarray(package_upper, dtype=np.float32)[to_sdk]
    lower = np.maximum(lower, JOINT_LO_SDK).astype(np.float32, copy=False)
    upper = np.minimum(upper, JOINT_HI_SDK).astype(np.float32, copy=False)
    if np.any(lower >= upper):
        raise ValueError('Training/physical joint limits do not intersect')
    return lower, upper


class OnnxReal(RealSession):
    def __init__(self, args):
        super().__init__(args)
        self.c, self.reference, self.policy, self.builder = load_runtime(Path(args.runtime))
        c, r = self.c, self.reference
        if c.get('task_provider') == 'commanded_yaw_turn':
            raise ValueError('Minimal onnxreal supports motion-tracking actors only; '
                             'commanded-yaw control belongs to the migrated deployment runtime')
        self.steps = max(1, int(round(args.duration / float(c['dt']))))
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
        from rl_infra.environment.robot.gains import gain_vector
        self.policy_kp_sdk = gain_vector(c['kp'])[self.to_sdk]
        self.policy_kd_sdk = gain_vector(c['kd'])[self.to_sdk]
        self.kp_sdk, self.kd_sdk = self.real_kp_sdk.copy(), self.real_kd_sdk.copy()
        # Enforce the intersection with Unitree's official Go2 URDF limits.
        # Keep it in float32, matching adapter motor frames and LowCmd targets;
        # otherwise a JSON float64 boundary can reject the same float32 value.
        self.lower, self.upper = physical_joint_limits(
            c['lower'], c['upper'], self.to_sdk)
        print('[limits] physical targets use intersection of package limits and official Go2 URDF limits')
        self.speed_warning_active = False
        self.voltage_warning_active = False
        self.temperature_warning_active = False
        self.target_limit_warning_active = False
        self.fault = None
        print(f'[interface] ONNX {self.policy.get_inputs()[0].shape}; '
              f'stand PD={args.stand_kp}/{args.stand_kd}; RL PD={c["kp"]}/{c["kd"]}; scale={c["scale"]}')
        print(f'[interface] actor joint-velocity causal EMA alpha={args.velocity_filter_alpha:.3g}'
              + (' (disabled: raw dq)' if args.velocity_filter_alpha >= 1.0 else ''))

    def reference_start_sdk(self):
        """基类 run_real 用它把"官方站姿"插值到参考首帧（SDK 序）。"""
        return self.ref_q[0][SDK_FROM_POLICY]

    def make_log_buffer(self):
        obs_width = int(self.policy.get_inputs()[0].shape[1])
        action_width = int(self.policy.get_outputs()[0].shape[1])
        row_width = (5 + len(REAL_TIMING_FIELDS) + obs_width + action_width
                     + 6 * len(self.c['names']))
        return NumpyLogBuffer(self.steps, row_width)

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
            if not self.voltage_warning_active:
                print(f'[WARNING] battery voltage={voltage:.2f}V '
                      f'< {self.args.min_voltage:.2f}V; continuing by configuration')
            self.voltage_warning_active = True
        else:
            self.voltage_warning_active = False
        if temperature > self.args.max_temperature:
            if not self.temperature_warning_active:
                print(f'[WARNING] motor temperature={temperature:.1f}C '
                      f'> {self.args.max_temperature:.1f}C; continuing by configuration')
            self.temperature_warning_active = True
        else:
            self.temperature_warning_active = False
        index=int(np.argmax(np.abs(dq_sdk)))
        speed=float(abs(dq_sdk[index]))
        if speed > self.args.max_joint_speed:
            if self.args.joint_speed_mode=='stop':
                raise RuntimeError(f'joint speed {speed:.2f}rad/s exceeds runtime limit')
            if not self.speed_warning_active:
                from rl_infra.validation.deployment.runtime import SDK_NAMES
                print(f'[WARNING] {SDK_NAMES[index]} speed={speed:.2f}rad/s '
                      f'> {self.args.max_joint_speed:.2f}; no speed abort, operator must stop if needed')
            self.speed_warning_active=True
        else:
            self.speed_warning_active=False
        return orientation_error(quat,reference_quat),voltage,temperature

    def rollout_stages(self, rows):
        if self.args.stand_only:
            return
        c, reference, policy, builder = self.c, self.reference, self.policy, self.builder
        align_reference_heading(reference, c['base'], self.read_state()[2])
        builder.reset()
        self.velocity_filter.reset()
        self.kp_sdk[:], self.kd_sdk[:] = self.policy_kp_sdk, self.policy_kd_sdk
        self.command_kp_scale = 1.
        raw = np.zeros(12, dtype=np.float32)
        tick = rollout_started = time.monotonic()
        previous_cycle_started = None
        misses = 0
        self.publish_max_interval = 0.
        for step in range(self.steps):
            cycle_started = time.monotonic()
            usage_scope = getattr(resource, 'RUSAGE_THREAD', resource.RUSAGE_SELF)
            usage_before = resource.getrusage(usage_scope)
            cycle_dt = (float('nan') if previous_cycle_started is None
                        else cycle_started - previous_cycle_started)
            previous_cycle_started = cycle_started
            if self.fault:
                raise RuntimeError(self.fault)
            q, dq, quat, gyro, accel, tau, state_stamp = self.read_state_with_tau_and_accel_stamped()
            state_read_done = time.monotonic()
            error, voltage, temperature = self._check_runtime_state(
                q, dq, quat, builder.reference_quaternion(step))
            if error > self.args.orientation_abort:
                raise RuntimeError(f'Reference orientation error {error:.3f}rad')
            actor_dq = self.velocity_filter.update(dq[self.from_sdk])
            obs = builder.build(step=step, base_quat=quat, omega_body=gyro,
                                q=q[self.from_sdk], dq=actor_dq, raw=raw)
            obs_done = time.monotonic()
            raw = policy.run(None, {'observation_history': obs})[0][0]
            raw = (raw * residual_ramp(step, self.dt, self.args.rl_ramp)).astype(np.float32)
            inference_done = time.monotonic()
            endpoint_q = builder.target_reference(step)
            target = joint_target(endpoint_q, raw, c)
            self.q_target_sdk = self._safe_target(target[self.to_sdk])
            target_done = time.monotonic()
            usage_after = resource.getrusage(usage_scope)
            gc_counts = gc.get_count()
            gc_in_cycle = float(getattr(self, 'gc_last_end', 0.)) >= cycle_started
            now = target_done
            overrun = max(0., now - (tick + self.dt))
            miss_streak = misses + 1 if overrun > 0 else 0
            tick, misses, delay, warning = pace_policy_deadline(
                tick, self.dt, misses, self.args.max_consecutive_misses,
                self.args.deadline_miss_mode, now)
            publish_stamp = float(self.publish_stamp or 0.)
            timing = [
                now - rollout_started, cycle_dt, max(0.0, state_read_done - state_stamp),
                float(getattr(self, 'state_last_interval', float('nan'))),
                state_read_done - cycle_started, obs_done - state_read_done,
                inference_done - obs_done, target_done - inference_done,
                target_done - cycle_started, max(0.0, delay), overrun, miss_streak,
                int(warning is not None),
                max(0.0, now - publish_stamp) if publish_stamp else float('nan'),
                float(getattr(self, 'publish_last_interval', float('nan'))),
                float(getattr(self, 'publish_max_interval', float('nan'))),
                float(getattr(self, 'publish_last_duration', float('nan'))),
                float(getattr(self, 'publish_last_encode_duration', float('nan'))),
                float(getattr(self, 'publish_last_crc_duration', float('nan'))),
                float(getattr(self, 'publish_last_write_duration', float('nan'))),
                int(getattr(self, 'gc_last_generation', -1)) if gc_in_cycle else -1,
                float(getattr(self, 'gc_last_pause', 0.0)) if gc_in_cycle else 0.0,
                int(getattr(self, 'gc_last_collected', 0)) if gc_in_cycle else 0,
                int(getattr(self, 'gc_last_uncollectable', 0)) if gc_in_cycle else 0,
                *gc_counts,
                usage_after.ru_nvcsw - usage_before.ru_nvcsw,
                usage_after.ru_nivcsw - usage_before.ru_nivcsw,
                usage_after.ru_minflt - usage_before.ru_minflt,
                usage_after.ru_majflt - usage_before.ru_majflt,
            ]
            rows.append([step*self.dt, builder.frame_index(step), error, voltage, temperature,
                         *timing, *obs[0], *raw, *endpoint_q, *target,
                         *self.q_target_sdk[self.from_sdk], *q[self.from_sdk],
                         *dq[self.from_sdk], *tau[self.from_sdk]])
            if warning is not None:
                print(f'[WARNING] deadline missed; resynchronized after {warning[0]} cycles')
            time.sleep(max(0., delay))

    def write_log(self, rows):
        if not rows:
            return
        self.args.log.parent.mkdir(parents=True, exist_ok=True)
        with self.args.log.open('x', newline='') as f:
            writer = csv.writer(f)
            action_width = int(self.policy.get_outputs()[0].shape[1])
            writer.writerow(['time','frame','orientation_error','battery_voltage','max_motor_temperature',
                             *REAL_TIMING_FIELDS,
                             *[f'obs_{i}' for i in range(self.policy.get_inputs()[0].shape[1])],
                             *[f'action_{i}' for i in range(action_width)],
                             *[f'{field}_{n}' for field in ('ref_q','target_q','sent_q','measured_q','measured_dq','tau_est')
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
    p.add_argument('--rl-ramp',type=float,default=0.5,
                   help='站立→RL 交接后把残差从 0 斜坡加载到 100%% 的秒数（默认 0.5，0 关闭）')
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
    p.add_argument('--deadline-miss-mode',choices=('abort','warn'),default='abort',
                   help='After repeated policy deadline misses, abort (default) or warn and resynchronize')
    a=p.parse_args()
    for name, value in vars(a).items():
        if isinstance(value, float):
            minimum_ok = value >= 0 if name == 'rl_ramp' else value > 0
            if not np.isfinite(value) or not minimum_ok:
                p.error(f'{name} must be finite and {"nonnegative" if name == "rl_ramp" else "positive"}')
    if a.max_consecutive_misses < 1:
        p.error('max-consecutive-misses must be positive')
    if not 0. < a.velocity_filter_alpha <= 1.: p.error('velocity-filter-alpha must be in (0, 1]')
    if a.execute and a.dry_run: p.error('--execute cannot be combined with --dry-run')
    a.domain_id=0
    a.log=a.runtime.parent/'real_metrics.csv'
    if a.log.exists(): raise FileExistsError(a.log)
    controller=OnnxReal(a)
    if a.dry_run:
        print('[offline] model and interface check passed; no DDS initialized')
        return
    if a.iface=='lo': p.error('Use scripts/sim2sim.sh for simulation')
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(a.domain_id,a.iface)
    controller.run_real()


if __name__ == '__main__':
    main()
