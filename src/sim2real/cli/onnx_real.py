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

from sim2real.cli.sdk_validate import (load_runtime, joint_maps, joint_target, align_reference_heading,
                                       residual_ramp, STAND_PD, reference_beat_phase, beat_wait_s,
                                       parse_beat_phases, off_stance_segments, segment_cycle_counts)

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
        # 预加载全部段（ONNX 会话创建 + 奇偶校验预热），使运行中的段切换退化为变量替换，
        # 切换延迟只剩一个控制步。顺序：位置参数 runtime 是第一段，--sequence 依次接在后面。
        from sim2real.cli.sdk_validate import _check_segment_contract, _segment_paths, _segment_steps
        self.segment_paths = _segment_paths(args)
        self.segments = [load_runtime(path) for path in self.segment_paths]
        for path, segment in zip(self.segment_paths[1:], self.segments[1:]):
            _check_segment_contract(self.segments[0][0], segment[0], path)
        # 接缝前提：每段首末帧都必须是标准站姿；否则切换瞬间要求机器人扑向半途参考（实机尤其危险）。
        if len(self.segments) > 1 and not getattr(args, 'segment_allow_off_stance', False):
            offenders = off_stance_segments(self.segments)
            if offenders:
                detail = '; '.join('%d:%s(首帧 %.3f / 末帧 %.3f rad)'
                                   % (item['index'], Path(item['motion']).name, item['first'], item['last'])
                                   for item in offenders)
                raise SystemExit('拒绝串播：以下段的参考不在标准站姿 —— ' + detail +
                                 '。请单独播放这些动作，或确认后加 --segment-allow-off-stance 强制（不推荐）')
        # 单段（未给 --sequence）沿用 --duration 语义，与改动前完全一致。
        self.segment_steps = [
            _segment_steps(args, segment[0], segment[1], index) if len(self.segments) > 1
            else max(1, int(round(args.duration/float(segment[0]['dt']))))
            for index, segment in enumerate(self.segments)]
        # 相位对齐（--segment-beat > 0）：每段首拍落到 anchor+k*节拍 的等距网格上，接缝不抢拍。
        # 段间只多保持一小段站姿，各段首末帧仍精确等于标准站立，位姿连续性不变。
        self.beat_grid = float(getattr(args, 'segment_beat', 0.) or 0.)
        self.beat_phases = []
        if self.beat_grid > 0:
            try:
                self.beat_phases = parse_beat_phases(
                    getattr(args, 'segment_beat_phase', ''), len(self.segments),
                    lambda index: reference_beat_phase(self.segments[index][1],
                                                      self.segments[index][3].sample_dt))
            except ValueError as exc:
                raise SystemExit(str(exc))
            print('[beat] 节拍网格 %.4f s；各段首拍相位(s): %s'
                  % (self.beat_grid, ', '.join('%.3f'%phase for phase in self.beat_phases)))
        self.beat_anchor = None
        self.c, self.reference, self.policy, self.builder = self.segments[0]
        c, r = self.c, self.reference
        if len(self.segments) > 1:
            print('[sequence] %d 段（全部已预加载）: ' % len(self.segments)
                  + ' -> '.join(Path(str(s[0]['motion'])).name for s in self.segments))
            print('[sequence] 段长=%s；段间 hold=%.3fs ramp=%.3fs tol=%.3frad settle_rms=%.3frad'
                  % (('%.3fs' % args.segment_seconds) if args.segment_seconds > 0
                     else ('%s 周期' % args.segment_cycles),
                     args.segment_hold, args.segment_ramp, args.segment_tolerance, args.segment_settle_rms))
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
        print(f'[real] residual ramp={getattr(self.args, "rl_ramp", 0.0)}s'
              ' (残差在交接后逐步加载到 100%)')
        from sim2real.cli.sdk_validate import STAND_JOINTS
        # 标准站立（SDK 关节序）：各段参考首帧都精确等于它，因此段间默认无需过渡帧。
        # STAND_JOINTS is already in SDK motor order, which is what q_target_sdk consumes;
        # indexing it by to_sdk treated it as policy-ordered and scrambled the stand pose for every
        # package whose policy order differs from the SDK order (external 165-D packages).
        stance = self._safe_target(np.asarray(STAND_JOINTS, float))
        switches = []
        offset_s = 0.
        for index, (ci, ri, policy, builder) in enumerate(self.segments):
            switch_begin = time.monotonic()
            ramp_used = 0.
            deviation = 0.
            beat_wait = 0.
            if index == 0 and self.beat_grid > 0:
                # 第一段的首拍定义网格原点；之后每段按实测时间重新对齐，误差不累积。
                self.beat_anchor = time.monotonic() + self.beat_phases[0]
            if index > 0:
                current = self._safe_target(self.read_state()[0])
                deviation = float(np.max(np.abs(current - stance)))
                if deviation > self.args.segment_tolerance and self.args.segment_ramp > 0:
                    ramp_used = self.args.segment_ramp
                    self.interpolate(stance, ramp_used, self.real_kp_sdk, self.real_kd_sdk)
                if self.args.segment_hold > 0:
                    self.kp_sdk[:], self.kd_sdk[:] = self.real_kp_sdk, self.real_kd_sdk
                    self.q_target_sdk = stance; self.command_kp_scale = 1.
                    hold_begin = time.monotonic()
                    while time.monotonic()-hold_begin < self.args.segment_hold:
                        self.read_state(); time.sleep(self.dt)
                if self.beat_grid > 0:
                    # 只多保持一小段站姿（≤1 拍）：位姿仍连续，节拍落到网格上。
                    beat_wait = beat_wait_s(time.monotonic(), self.beat_phases[index], self.beat_grid,
                                            self.beat_anchor)
                    if beat_wait > 0:
                        self.kp_sdk[:], self.kd_sdk[:] = self.real_kp_sdk, self.real_kd_sdk
                        self.q_target_sdk = stance; self.command_kp_scale = 1.
                        begin = time.monotonic()
                        while time.monotonic()-begin < beat_wait:
                            self.read_state(); time.sleep(self.dt)
                    print('[beat] 接缝 %d→%d：额外保持站姿 %.3f s，使首拍落在 %.4f s 网格上'
                          % (index-1, index, beat_wait, self.beat_grid))
                self.q_target_sdk = stance
            quat = self.read_state()[2]
            align_reference_heading(ri, ci['base'], quat)
            builder.reset()
            self.velocity_filter.reset()
            self.kp_sdk[:], self.kd_sdk[:] = self.policy_kp_sdk, self.policy_kd_sdk
            self.command_kp_scale = 1.
            raw = np.zeros(12, np.float32)
            tick = time.monotonic()
            misses = 0
            record = None
            settled = False
            for step in range(self.segment_steps[index]):
                self.read_state()  # includes latched publisher/watchdog fault
                q, dq, quat, gyro, accel, tau = self.read_state_with_tau_and_accel()
                frame = builder.frame_index(step)
                error, voltage, temperature = self._check_runtime_state(q, dq, quat, builder.reference_quaternion(step))
                # Real hardware keeps a failure guard; sim2sim's no-termination option does not apply.
                if error > self.args.orientation_abort:
                    raise RuntimeError(f'Reference orientation error {error:.3f}rad: stopping RL')
                actor_dq = self.velocity_filter.update(dq[self.from_sdk])
                obs = builder.build(step=step,base_quat=quat,omega_body=gyro,
                                    q=q[self.from_sdk],dq=actor_dq,raw=raw)
                # 残差斜坡：与 SDK 端同一策略，交接瞬间不再把残差一次性全量加到参考上。
                alpha = residual_ramp(step, self.dt, getattr(self.args, 'rl_ramp', 0.0))
                raw = (policy.run(None, {'observation_history':obs})[0][0] * alpha).astype(np.float32)
                endpoint_q = builder.target_reference(step)
                target = joint_target(endpoint_q, raw, ci)
                self.q_target_sdk = self._safe_target(target[self.to_sdk])
                if index > 0 and step == 0:
                    record = dict(switch_no=index, command_gap_s=time.monotonic()-switch_begin,
                                  settle_time_s=float('nan'), steps_to_settle=-1,
                                  stance_deviation_rad=deviation, ramp_used_s=ramp_used,
                                  beat_wait_s=beat_wait)
                if index > 0 and record is not None and not settled and \
                        float(np.sqrt(np.mean((q[self.from_sdk]-endpoint_q)**2))) <= self.args.segment_settle_rms:
                    settled = True
                    record['settle_time_s'] = time.monotonic()-switch_begin
                    record['steps_to_settle'] = step
                rows.append([offset_s + step*self.dt, frame, error, voltage, temperature,
                             *obs[0], *raw, *endpoint_q, *target, *self.q_target_sdk[self.from_sdk],
                             *q[self.from_sdk], *dq[self.from_sdk], *tau[self.from_sdk]])
                tick += self.dt
                delay = tick-time.monotonic()
                misses = misses+1 if delay < 0 else 0
                if misses >= self.args.max_consecutive_misses:
                    raise RuntimeError('Repeated policy deadline misses')
                time.sleep(max(0., delay))
            offset_s += self.segment_steps[index]*self.dt
            if index > 0 and record is not None:
                switches.append(record)
        if switches:
            header = ['switch_no','command_gap_s','settle_time_s','steps_to_settle',
                      'stance_deviation_rad','ramp_used_s','beat_wait_s']
            path = self.args.log.parent/'switch_latency.csv'
            with path.open('w', newline='') as stream:
                writer = csv.writer(stream); writer.writerow(header)
                for item in switches:
                    writer.writerow([item[k] for k in header])
            def stats(key):
                values = [i[key] for i in switches if np.isfinite(i[key])]
                return (min(values), sum(values)/len(values), max(values)) if values else None
            for key, label in (('command_gap_s', '段间指令间隔（切换延迟）'),
                               ('settle_time_s', '新段到位时间'),
                               ('beat_wait_s', '段间相位对齐等待（保持站姿）')):
                value = stats(key)
                if value is None:
                    print(f'[switch] {label}: 无满足条件的样本'); continue
                print(f'[switch] {label}: 最小 {value[0]*1000:.1f} ms / 平均 {value[1]*1000:.1f} ms / '
                      f'最大 {value[2]*1000:.1f} ms（{len(switches)} 次切换）')
            print('[switch] 明细: ' + str(path))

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
    # 段序列（多模型无缝拼接）：位置参数是第一段，--sequence 里每个 runtime.json 依次接在后面。
    p.add_argument('--sequence',default='',
                   help='后续段的 runtime.json，逗号分隔（每个在自己的目录里）；段间不阻尼、不重启，'
                        '只在标准站立处切换模型与参考')
    p.add_argument('--segment-cycles',type=int,default=1,help='每段执行的参考周期数（默认 1，接缝落在闭环点）')
    p.add_argument('--segment-seconds',type=float,default=0.,help='每段执行秒数；>0 时覆盖 --segment-cycles')
    p.add_argument('--segment-hold',type=float,default=0.,
                   help='段间在标准站立保持的秒数；0（默认）= 最短切换延迟'
                        '（各段首末帧都精确等于标准站立，位姿本连续）')
    p.add_argument('--segment-ramp',type=float,default=1.,
                   help='段间实测姿态偏差超过 --segment-tolerance 时，插值回站姿的秒数（默认 1.0）')
    p.add_argument('--segment-tolerance',type=float,default=0.35,help='段间允许的姿态偏差（rad，默认 0.35）')
    p.add_argument('--segment-settle-rms',type=float,default=0.15,
                   help='判定「新段已跟上」的 joint_rms 阈值（rad，默认 0.15），用于统计切换延迟')
    # 相位对齐：接缝处只多保持一小段站姿（≤1 拍），把每段首拍推到等距网格，避免抢拍/拖拍。
    p.add_argument('--segment-beat',type=float,default=0.,
                   help='段间节拍网格（秒，如 0.495 = 4 拍族的拍长）；>0 时启用相位对齐，0（默认）关闭')
    p.add_argument('--segment-beat-phase',default='',
                   help='各段首拍相位（秒，逗号分隔，可少于段数）；留空或写 auto = 从参考轨迹自动检测')
    p.add_argument('--segment-allow-off-stance',action='store_true',
                   help='强制串播「首帧或末帧不在标准站姿」的段（默认拒绝，实机切换时可能失稳）')
    a=p.parse_args()
    # 这些量允许为 0（关闭斜坡 / 最短延迟），因此不参与通用"必须为正"的校验。
    nonnegative={'rl_ramp','segment_seconds','segment_hold','segment_ramp',
                 'segment_tolerance','segment_settle_rms','segment_beat'}
    for name,value in vars(a).items():
        if isinstance(value,float) and name not in nonnegative and (not np.isfinite(value) or value<=0):
            p.error(f'{name} must be finite and positive')
    for name in nonnegative:
        value=getattr(a,name)
        if not np.isfinite(value) or value<0:
            p.error(f'{name.replace("_","-")} must be finite and non-negative')
    if a.max_consecutive_misses<1: p.error('max-consecutive-misses must be positive')
    try: segment_cycle_counts(a.segment_cycles)
    except ValueError as exc: p.error(str(exc))
    # 段可以是已 prepared 的 runtime.json，也可以是 ONNX 导出目录（内部自动准备到临时目录）。
    for entry in str(a.sequence).split(','):
        entry=entry.strip()
        if entry and not (Path(entry).is_file() or Path(entry).is_dir()):
            p.error('sequence entry not found: '+entry)
    if not 0. < a.velocity_filter_alpha <= 1.: p.error('velocity-filter-alpha must be in (0, 1]')
    if a.execute and a.dry_run: p.error('--execute cannot be combined with --dry-run')
    if _LEGACY_ERROR is not None and not a.dry_run:
        p.error(f'Real commissioning requires the legacy deploy tree: {_LEGACY_ERROR}')
    a.domain_id=0
    a.log=a.runtime.parent/'real_metrics.csv'
    if a.log.exists(): raise FileExistsError(a.log)
    controller=OnnxReal(a)
    if a.dry_run:
        if getattr(a,'sequence',''):
            print(f'[offline] {len(controller.segments)} 段模型与接口检查通过（含段间契约一致性）; no DDS initialized')
        else:
            print('[offline] model and interface check passed; no DDS initialized')
        return
    if a.iface=='lo': p.error('Use onnxplay.sh for loopback simulation, not the real controller')
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(a.domain_id,a.iface)
    controller.run_real()


if __name__=='__main__':
    main()
