"""Constant-velocity joint sweep: identify joint friction (Coulomb + viscous) on the robot.

This is the real-robot half of `scripts/real2sim_probe.py` (which validates the same
method in MuJoCo against known values). The design rules below are not stylistic --
each one was forced by a failure mode observed in that offline probe:

* **± 往返同一区间**：正/反两趟必须走同一段姿态、以同一姿态为中心。否则两趟的
  重力力矩集合不同，对称相减消不掉重力，截距会被抬高一倍以上。
* **低速预置再测量**：直接从当前姿态跳到区间起点会产生阶跃暂态，污染整段读数。
* **Kd 必须 > 0**：Kd=0 时摩擦约束会抖振（仿真里 dq 标准差可达 2 rad/s），读数不可用。
  稳态下 Kd 项本来就被负载平衡掉，无需额外扣除。
* **必须腿悬空**：机器人要吊带吊起、四足离地。踩在地上等于把足端顶住地面，扭矩立刻饱和。
  判据用**跟随率**（实测 |dq| / 指令速度，≈1 才算腿自由），**不依赖足力传感器** ——
  本机足传感器已失效，`--max-foot-force-n` 默认关闭（0）；换到足力正常的机器人时可显式打开。
* **Kd 变体段（--kd-scale）**：同一速度、同一姿态下只改 Kd。它标定的是 **Kp**，不是 τ 尺度：
  交付力矩恒等于负载（Δτ≈0，仿真已证实），Kd 的变化被位置误差吸收（Δerr = ΔKd·dq/Kp）。
  τ 读取尺度若未知，τ_c 与 b 会同比例偏移，此时只能比无尺度的 b/τ_c。
* **加减速段（--armature）**：同一起点跑「匀加速」与「匀减速」两趟，两趟在行程中点处
  位置同、速度同、q̈ 反号 → `τ_accel − τ_decel = 2·J·a`，**重力/库仑全抵消**，
  直接读出 `J = I_link + I_armature`。等速段看不到它（q̈=0 时这一项恒为零）。
* **阶跃段（--step-test）**：测「首次可检测运动」的时刻，读出值 = 纯延迟 + 惯性上升时间
  `√(2Jθ/Δτ)`；J 由加减速段给出，减掉上升时间才是时延。**不做相位法** —— 那套在关节层
  不可辨识（仿真真值 10ms 会读出 25~42ms）。

Commands
    scripts/joint_sweep.sh EXPORT_OR_RUNTIME --iface enp12s0 --dry-run
    scripts/joint_sweep.sh EXPORT_OR_RUNTIME --iface enp12s0 --execute
    python -B -m rl_infra.cli.joint_sweep --analyze outputs/real/joint_sweep_x/joint_sweep.csv

The sweep command releases the sport service and takes over LowCmd, and while it runs
the robot holds no standing behaviour of its own: hang it, clear the area, and keep the
emergency stop with a second operator.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from rl_infra.cli.onnx_real import OnnxReal
from rl_infra.cli.sdk_validate import SDK_NAMES, STAND_PD

CONFIRMATION = "MOVE"

# CSV 列：运行与离线拟合共用同一份定义，避免两边各写一套
BASE_COLS = ['time', 'round', 'phase', 'joint', 'speed_cmd', 'sign', 't_seg',
             'kp', 'kd', 'cmd_q', 'cmd_dq', 'cmd_ddq',
             'q_err_others_max', 'volt', 'temp_max', 'foot_force_total']
VEC_COLS = [f'{f}_{n}' for f in ('q', 'dq', 'tau') for n in SDK_NAMES] + \
           [f'foot_force_{i}' for i in range(4)]
CSV_COLS = BASE_COLS + VEC_COLS
SWEPT_TAU = {n: f'tau_{n}' for n in SDK_NAMES}
SWEPT_DQ = {n: f'dq_{n}' for n in SDK_NAMES}


class JointSweep(OnnxReal):
    """Physical commissioning controller with the RL sequence replaced by a sweep."""

    def write_log(self, rows):
        # This entry streams its own CSV from the sweep loop; no RL rows exist.
        if rows:
            print(f"[log] suppressed {len(rows)} rows (joint-sweep entry)")

    # ---- 接管：与 motor_modes 完全相同的被测路径 -------------------------------
    def _start_publisher(self):
        from unitree_sdk2py.utils.thread import RecurrentThread

        if self.args.skip_sport_release:
            # 仅 SDK 仿真（--allow-loopback）用：unitree_mujoco 不提供运动服务 RPC，
            # release_sport_mode 会在 CheckMode 上直接抛错。
            print("[mode] --skip-sport-release：跳过运动服务释放（仿真链路）")
        else:
            self.release_sport_mode()
        q_now = self.wait_for_fresh_state()[0]
        self.q_target_sdk = q_now.copy()
        factory = getattr(self, "_make_publish_thread", RecurrentThread)
        self.thread = factory(interval=1.0 / self.args.lowcmd_rate, target=self._publish,
                              name="go2_real_lowcmd")
        self.publish_enabled = True
        self.thread.Start()
        print("[state] warming up LowCmd publisher for 0.25s at zero gain")
        time.sleep(0.25)
        self.q_target_sdk = self.wait_for_fresh_state("LowCmd publisher startup")[0].copy()

    def _set_mode(self, kp, kd):
        self.kp_sdk[:] = kp
        self.kd_sdk[:] = kd
        self.command_kp_scale = 1.0

    def _hold(self, seconds, label):
        deadline = time.monotonic() + seconds if seconds > 0 else None
        stale = False
        while deadline is None or time.monotonic() < deadline:
            self.read_state()
            time.sleep(0.02)
            age = time.monotonic() - self.state_stamp
            if age > 1.0 and not stale:
                print(f"[{label}] LowState stale for {age:.2f}s")
                stale = True

    # ---- 采样本 ------------------------------------------------
    def _sample(self, meta, cmd_q_swept, t_seg, log, cmd_dq=0.0, cmd_ddq=0.0):
        """下发一次目标、读一帧状态、写一行 CSV。返回 (q, dq, tau, foot_total)。"""
        q, dq, quat, gyro, accel, tau = self.read_state_with_tau_and_accel()
        # 采样循环里也过一遍电压/温度/超速保护（与 RL 循环同一条 _check_runtime_state）。
        # 姿态参数用当前姿态本身：本入口要求机器人被吊起，允许有一定倾角，不做姿态中止。
        self._check_runtime_state(q, dq, quat, quat)
        # 看门狗：状态一停就中止扫描（不依赖发布线程的 latched fault，
        # 否则主循环会拿着过期状态一直跑下去）。
        age = time.monotonic() - self.state_stamp
        if age > self.args.state_timeout:
            raise RuntimeError(f'LowState stale for {age:.3f}s: aborting sweep')
        cmd = self.q_target_sdk.copy()
        cmd[self.args._swept_index] = cmd_q_swept
        self.q_target_sdk = self._safe_target(cmd)
        others = np.delete(np.abs(q - self.q_target_sdk), self.args._swept_index)
        foot = float(sum(self.low_state.foot_force))
        log.writerow([f'{time.monotonic():.6f}', meta['round'], meta['phase'], meta['joint'],
                      f'{meta["speed"]:g}', meta['sign'], f'{t_seg:.6f}',
                      f'{meta["kp"]:g}', f'{meta["kd"]:g}', f'{cmd_q_swept:.6f}',
                      f'{cmd_dq:.6f}', f'{cmd_ddq:.6f}',
                      f'{float(others.max()):.6f}', f'{float(self.low_state.power_v):.3f}',
                      f'{float(max(m.temperature for m in self.low_state.motor_state[:12])):.1f}',
                      f'{foot:.1f}']
                     + [f'{float(v):.6f}' for v in q] + [f'{float(v):.6f}' for v in dq]
                     + [f'{float(v):.6f}' for v in tau] + [f'{float(v):.1f}' for v in self.low_state.foot_force])
        return q, dq, tau, foot

    def _ramp(self, meta, q_from, q_to, speed, log, phase, track=None):
        """把某个关节的目标从 q_from 以恒速 speed 走到 q_to（其余关节保持不动）。

        track 给一个列表时，顺手收集被扫关节的实测 dq，用于算跟随率。
        """
        meta = dict(meta, phase=phase)
        dist = abs(q_to - q_from)
        duration = dist / max(speed, 1e-6)
        n = max(int(round(duration * self.args.log_rate)), 1)
        period = 1.0 / self.args.log_rate
        tick = time.monotonic()
        for k in range(n + 1):
            alpha = k / n
            log_row = self._sample(meta, q_from + (q_to - q_from) * alpha, alpha * duration, log)
            if track is not None:
                track.append(float(log_row[1][self.args._swept_index]))
            tick += period
            time.sleep(max(0.0, tick - time.monotonic()))
        return log_row

    def _sweep_segment(self, meta, q_ref_sdk, joint_index, travel, log):
        """一个（关节,速度,方向,轮次）的完整段：低速预置 → 静置 → 恒速测量。"""
        speed, sign = abs(meta['speed']), meta['sign']
        q0 = float(q_ref_sdk[joint_index])
        q_start = q0 - sign * travel / 2.0
        q_end = q0 + sign * travel / 2.0
        # 阶段 0：从"当前实测姿态"低速平滑走到区间起点
        q_now = float(self.read_state()[0][joint_index])
        self._ramp(meta, q_now, q_start, self.args.v_pre, log, 'pre')
        # 阶段 1：静置
        meta_settle = dict(meta, phase='settle')
        n_settle = max(int(round(self.args.settle_pre * self.args.log_rate)), 1)
        period = 1.0 / self.args.log_rate
        tick = time.monotonic()
        for k in range(n_settle):
            self._sample(meta_settle, q_start, -self.args.settle_pre + k / self.args.log_rate, log)
            tick += period
            time.sleep(max(0.0, tick - time.monotonic()))
        # 阶段 2：恒速测量段（位置斜坡）。阶段标签必须沿用 meta['phase']：
        # 写成常量会把 Kd 放大段(kd=scale)的样本混进正常段，尺度标定就废了。
        track = []
        self._ramp(meta, q_start, q_end, speed, log, meta['phase'], track=track)
        # 传感器无关的实时有效性判据：跟得上 = 腿自由（踩地/被外部约束会明显跟不上）
        if track:
            ratio = abs(float(np.median(track))) / max(speed, 1e-6)
            print(f"    [tracking] {meta['joint']} v={speed:g} 跟随率 {ratio:.2f}"
                  + ("" if ratio >= 0.6 else
                     "  ⚠ 明显跟不上：腿可能被外部约束拖住，这段按不可信处理"))

    # ---- 主流程 --------------------------------------------------------------
    def _armature_segment(self, meta, q_ref_sdk, joint_index, travel, log):
        """加减速段：从同一起点分别跑「匀加速」与「匀减速」两趟，辨识 J = I_link + I_armature。

        两趟在**行程中点**处位置相同、速度相同（|dq| = u_max/√2）、加速度相反（±a）：
            τ_accel − τ_decel = J·(2a) + b·(dq_a − dq_d)
        重力、库仑、常数项全部抵消 —— **不需要任何模型**；b·Δdq 由等速段给出的 b 扣掉。
        （等速段对 armature 完全不敏感：q̈=0 时这一项恒为零，所以必须另加这一段。）
        """
        a = self.args.accel_a
        u_max = math.sqrt(2.0 * a * travel)
        T = u_max / a
        q0 = float(q_ref_sdk[joint_index])
        i = joint_index
        period = 1.0 / self.args.log_rate
        for phase, profile, dq_of in (
                ('accel', lambda t: 0.5 * a * t * t, lambda t: a * t),
                ('decel', lambda t: u_max * t - 0.5 * a * t * t, lambda t: u_max - a * t)):
            m2 = dict(meta, phase=phase)
            q_now = float(self.read_state()[0][i])
            self._ramp(m2, q_now, q0, self.args.v_pre, log, 'pre')
            tick = time.monotonic()
            n_settle = max(int(round(self.args.settle_pre * self.args.log_rate)), 1)
            for k in range(n_settle):      # 起点静置，清掉上一段的残余速度
                self._sample(dict(m2, phase='settle'), q0,
                             -self.args.settle_pre + k * period, log)
                tick += period
                time.sleep(max(0.0, tick - time.monotonic()))
            n = max(int(round(T * self.args.log_rate)), 2)
            for k in range(n + 1):
                t = T * k / n
                self._sample(m2, q0 + profile(t), t, log,
                             cmd_dq=dq_of(t), cmd_ddq=(a if phase == 'accel' else -a))
                tick += period
                time.sleep(max(0.0, tick - time.monotonic()))
        print(f"    [armature] {meta['joint']} sign={meta['sign']:+d} a=±{a:g} rad/s² "
              f"行程 {travel:.3f} rad（中点处 |dq|≈{u_max / math.sqrt(2):.2f} rad/s）")

    def _step_segment(self, meta, q_ref_sdk, joint_index, travel, log):
        """阶跃段：测「首次可检测运动」的时刻，用于时延。

        读出值 = 纯延迟 + 惯性上升时间 √(2Jθ/Δτ)；J 由加减速段给出，拟合时减掉上升时间
        才是延迟估计。Kd 必须 >0（Kd=0 时摩擦约束会抖振，读数不可用）。重复 --step-repeats
        次用来给离散度。相位法不在这里做：那套在关节层不可辨识（真值 10ms 会读出 25~42ms）。
        """
        i = joint_index
        q0 = float(q_ref_sdk[i])
        m2 = dict(meta, phase='step')
        period = 1.0 / self.args.log_rate
        q_now = float(self.read_state()[0][i])
        self._ramp(m2, q_now, q0, self.args.v_pre, log, 'pre')
        tick = time.monotonic()
        n_settle = max(int(round(self.args.step_settle * self.args.log_rate)), 1)
        for k in range(n_settle):          # 长静置：阶跃法全看"起跳瞬间"，残余速度会毁掉它
            self._sample(dict(m2, phase='settle'), q0, -self.args.step_settle + k * period, log)
            tick += period
            time.sleep(max(0.0, tick - time.monotonic()))
        n = max(int(round(self.args.step_time * self.args.log_rate)), 2)
        for k in range(n + 1):             # t_seg 从 0 起 = 阶跃瞬间
            self._sample(m2, q0 + self.args.step_amp, self.args.step_time * k / n, log)
            tick += period
            time.sleep(max(0.0, tick - time.monotonic()))
        print(f"    [step] {meta['joint']} 第{meta['sign']}次 幅度 {self.args.step_amp:g} rad "
              f"Kp={meta['kp']:g} Kd={meta['kd']:g}")

    def _check_hanging(self):
        """离地确认。

        **本机足传感器已失效**，默认不用它做判据（`--max-foot-force-n 0`），只把读数
        当诊断信息打印。真正的有效性判据是**跟随率**（每段实时打印 + 离线报告），
        它不依赖任何传感器：腿自由时实测 |dq| 会跟上指令速度，被地面或吊带拖住则明显跟不上
        （仿真对照：悬空跟随率 0.94~1.00、踩地 0.16~0.87）。
        """
        limit = self.args.max_foot_force_n
        samples, per_foot = [], []
        deadline = time.monotonic() + max(self.args.hanging_check_s, 0.3)
        while time.monotonic() < deadline:
            self.read_state()
            ff = [float(x) for x in self.low_state.foot_force]
            samples.append(sum(ff))
            per_foot.append(ff)
            time.sleep(0.02)
        med = float(np.median(samples)) if samples else float('nan')
        med_foot = np.median(np.array(per_foot), axis=0) if per_foot else np.zeros(4)
        if limit <= 0:
            print(f"[hanging] 足力判据已关闭（本机传感器失效），读数仅供参考："
                  f"总计 {med:.1f} N，逐足 {np.round(med_foot, 1).tolist()}")
            print("[hanging] 有效性改由跟随率判断 —— 每段会打印『跟随率』，≈1 才算腿自由")
            return
        print(f"[hanging] 四足总压力中位 {med:.1f} N（阈值 {limit:g} N），逐足 "
              f"{np.round(med_foot, 1).tolist()}")
        print("[hanging] 参考值：站立承重 ≈124~129 N（逐足 30~41）；吊起未加载 ≈53~64 N（逐足 11~19）")
        if not np.isfinite(med) or med > limit:
            raise RuntimeError(
                f"四足总压力 {med:.1f}N（逐足 {np.round(med_foot, 1).tolist()}）超过 {limit:g}N，"
                "判为仍在地面承重或吊带压到脚。若已人工确认四足离地，可用 "
                "--max-foot-force-n 110 重试；若确实踩地，请先吊起来 —— "
                "踩地时摩擦读数会被地面反力污染数倍（仿真对照：踩地 τ_c=1.34 vs 悬空 0.22，真值 0.2）")

    def run_real(self):
        self.initialize()
        self.preflight()
        if not self.args.execute:
            print("[read-only] preflight complete; no LowCmd was published")
            print("[read-only] 提示：本入口要用 --execute 才会接管电机")
            return

        q_ref_sdk = np.asarray(self.reference['joint_pos'][0])[self.to_sdk].astype(np.float32)
        plan = self._build_plan(q_ref_sdk)
        print(f"\n[plan] {len(plan)} 段：{len(self.args.sweep_joints.split(','))} 关节 × "
              f"{len(self.args.speeds)} 速度 × 2 方向 × {self.args.rounds} 轮"
              + (f" + Kd×{self.args.kd_scale:g} 尺度段" if self.args.kd_scale != 1.0 else ""))
        print(f"[plan] 参考姿态(度): " + ", ".join(
            f"{n}={math.degrees(float(q_ref_sdk[i])):+.1f}" for i, n in enumerate(SDK_NAMES)))
        print(f"[plan] 预计时长 ≈ {self._plan_seconds(plan) / 60:.1f} 分钟")

        print("\nJoint-sweep checklist:")
        print("  - 机器人已被吊带/支架吊起，四足离地（判据用跟随率，不依赖足传感器）")
        print("  - 被测关节行程内无人、无线缆；场地清空，第二人手持急停")
        print("  - 有线网卡与目标机器人已确认")
        if self.args.yes:
            print(f"[confirm] --yes：跳过交互确认（仅 SDK 仿真链路可用）")
        else:
            typed = input(f"Type {CONFIRMATION} to release sport mode and send LowCmd: ").strip()
            if typed != CONFIRMATION:
                raise RuntimeError("operator confirmation did not match; aborting without commands")

        started = False
        self.aborted = False
        try:
            self._start_publisher()
            started = True
            print("[startup] 阻尼收拢（释放运动服务后机器人会沉到吊带里）")
            self.damped_descent(self.args.prestand_damp_time)
            print(f"[startup] 当前姿态 -> 参考首帧：{self.args.stand_time:g}s")
            self.interpolate(q_ref_sdk, self.args.stand_time, self.args.stand_kp, self.args.stand_kd)
            self._hold(self.args.stand_hold, "hold")
            self._check_hanging()

            self.args.log.parent.mkdir(parents=True, exist_ok=True)
            with self.args.log.open('x', newline='') as f:
                log = csv.writer(f)
                log.writerow(CSV_COLS)
                for meta, joint_index, travel in plan:
                    self.args._swept_index = joint_index
                    self._set_mode(meta['kp'], meta['kd'])
                    print(f"[sweep] r{meta['round']} {meta['phase']} {meta['joint']} "
                          f"v={meta['speed']:+.2f} Kp/Kd={meta['kp']:g}/{meta['kd']:g} "
                          f"行程 {travel:.3f}rad")
                    if meta['phase'] in ('sweep', 'scale'):
                        self._sweep_segment(meta, q_ref_sdk, joint_index, travel, log)
                    elif meta['phase'] in ('accel', 'decel'):
                        self._armature_segment(meta, q_ref_sdk, joint_index, travel, log)
                    else:
                        self._step_segment(meta, q_ref_sdk, joint_index, travel, log)
                    f.flush()
            print(f"[log] {self.args.log}")
        except KeyboardInterrupt:
            print("[stop] Ctrl+C")
        except Exception as exc:  # noqa: BLE001 - report, then leave the motors safe
            self.aborted = True
            print(f"[ABORT] {exc}")
        finally:
            if started:
                print("[exit] damping burst, then stop the LowCmd stream")
                try:
                    self.publish_enabled = False
                    self._set_mode(0.0, self.args.damp_kd)
                    self._publish()
                except Exception as exc:  # noqa: BLE001
                    print(f"[exit] damping burst failed: {exc}")
                self.damp()
            print("[done] LowCmd stopped in damping mode")

    # ---- 计划 ----------------------------------------------------------------
    def _build_plan(self, q_ref_sdk):
        """把(关节,速度,方向,轮次[,Kd变体])展开成段列表；行程按限位收窄。"""
        plan = []
        for r in range(1, self.args.rounds + 1):
            for name in [s for s in self.args.sweep_joints.split(',') if s]:
                if name not in SDK_NAMES:
                    raise ValueError(f'未知关节 {name}；可选 {list(SDK_NAMES)}')
                i = SDK_NAMES.index(name)
                q0 = float(q_ref_sdk[i])
                travel = min(self.args.travel,
                             float(self.upper[i] - q0) - self.args.travel_margin,
                             float(q0 - self.lower[i]) - self.args.travel_margin)
                if travel <= self.args.travel_margin:
                    raise ValueError(f'{name} 两侧行程不足（{travel:.3f}rad）：参考姿态离限位太近')
                for speed in self.args.speeds:
                    for sign in (+1, -1):
                        plan.append((dict(round=r, phase='sweep', joint=name, speed=speed,
                                          sign=sign, kp=self.args.sweep_kp, kd=self.args.sweep_kd),
                                     i, travel))
                        if self.args.kd_scale != 1.0 and speed in self.args.scale_speeds:
                            plan.append((dict(round=r, phase='scale', joint=name, speed=speed,
                                              sign=sign, kp=self.args.sweep_kp,
                                              kd=self.args.sweep_kd * self.args.kd_scale), i, travel))
                if self.args.armature:
                    for sign in (+1, -1):        # 两个方向各跑「匀加速 + 匀减速」
                        for phase in ('accel', 'decel'):
                            plan.append((dict(round=r, phase=phase, joint=name, speed=0.0,
                                              sign=sign, kp=self.args.sweep_kp,
                                              kd=self.args.sweep_kd), i, travel))
                if self.args.step_test:
                    for rep in range(1, self.args.step_repeats + 1):
                        plan.append((dict(round=r, phase='step', joint=name, speed=0.0,
                                          sign=rep, kp=self.args.step_kp,
                                          kd=self.args.sweep_kd), i, travel))
        return plan

    def _plan_seconds(self, plan):
        total = 0.0
        for meta, _, travel in plan:
            pre = (travel / 2) / self.args.v_pre
            if meta['phase'] in ('accel', 'decel'):
                total += pre + self.args.settle_pre + \
                    math.sqrt(2 * self.args.accel_a * travel) / self.args.accel_a
            elif meta['phase'] == 'step':
                total += pre + self.args.step_settle + self.args.step_time
            else:
                total += pre + self.args.settle_pre + travel / abs(meta['speed'])
        return total


# ---------------------------------------------------------------------------
# 离线拟合：与 scripts/real2sim_probe.py 用的是同一套规则
# ---------------------------------------------------------------------------
def _paired_gamma(rows, joint, rnd, v, phase='sweep', warm=0.15, bin_w=0.01, min_n=3):
    """按位置分箱、同位相减求 γ：τ₊(q) − τ₋(q) 在**同一位姿**上做，重力严格抵消。

    比"每趟各自窗口整体中位"更准：后者两趟覆盖的子弧相差 v·warm（实测 0.065~0.096 rad），
    会残留一阶重力偏差 —— 实机 12 关节数据上 thigh/hip 因此偏 13~18%，calf 因力矩上报
    量化而看不出。只需要同一位姿的两趟样本，因此**不需要重新采集**。
    """
    qc, tc, dqc = f'q_{joint}', f'tau_{joint}', f'dq_{joint}'
    runs = {}
    for sign in (1, -1):
        sel = [r for r in rows if r['joint'] == joint and int(r['round']) == rnd
               and r['phase'] == phase and abs(float(r['speed_cmd'])) == v
               and int(r['sign']) == sign and r['_t'] >= warm]
        if not sel:
            return None
        runs[sign] = (np.array([float(r[qc]) for r in sel]),
                      np.array([float(r[tc]) for r in sel]),
                      np.array([float(r[dqc]) for r in sel]))
    qs = np.concatenate([runs[1][0], runs[-1][0]])
    edges = np.arange(float(qs.min()), float(qs.max()) + bin_w, bin_w)
    gammas, xs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m1 = (runs[1][0] >= lo) & (runs[1][0] < hi)
        m2 = (runs[-1][0] >= lo) & (runs[-1][0] < hi)
        if int(m1.sum()) >= min_n and int(m2.sum()) >= min_n:
            gammas.append((float(np.median(runs[1][1][m1])) - float(np.median(runs[-1][1][m2]))) / 2.0)
            xs.append((abs(float(np.median(runs[1][2][m1]))) + abs(float(np.median(runs[-1][2][m2])))) / 2.0)
    if not gammas:
        return None
    return dict(y=float(np.median(gammas)), x=float(np.median(xs)), bins=len(gammas),
                y_std=float(np.std(gammas)))


def _armature_jb(per_sign, b_fallback=0.0):
    """两个方向的 (Δτ, Δdq, a) 联立解 J 与 b：Δτ = 2·J·a + b·Δdq。

    比单方向 + 外部 b 更稳：b 不必依赖（本来就不稳的）等速段拟合，
    而且 J 与 b 在这个方程里是线性可分的。
    """
    got = [v for v in per_sign.values() if v]
    if len(got) >= 2:
        A = np.array([[2.0 * v['a'], v['dq_gap']] for v in got])
        y = np.array([v['tau_gap'] for v in got])
        if abs(float(np.linalg.det(A))) > 1e-9:
            J, b = np.linalg.solve(A, y)
            spread = abs(got[0]['J'] - got[-1]['J']) / max(abs(J), 1e-9)
            return dict(J=float(J), b=float(b), solved='2x2', spread=float(spread),
                        a=float(got[0]['a']), parts={k: v['J'] for k, v in per_sign.items()})
    if len(got) == 1:
        return dict(J=float(got[0]['J']), b=float(b_fallback), solved='单方向+外部b',
                    spread=float('nan'), a=float(got[0]['a']),
                    parts={k: v['J'] for k, v in per_sign.items()})
    return None


def _armature_j(rows, joint, rnd, sign, b_vis=0.0, q_win=0.05):
    """从同 (round, joint, sign) 的 accel/decel 两趟估 J = I_link + I_armature。

    两趟在**行程中点**处位置相同、|dq| ≈ 相同、q̈ 反号（由 cmd_ddq 列直接给出）：
        τ_accel − τ_decel = 2·J·a + b·(dq_a − dq_d)
    重力、库仑与一切方向性/位置相关项全部抵消，所以不需要任何模型。
    """
    got = {}
    for phase in ('accel', 'decel'):
        sel = [r for r in rows if r['joint'] == joint and int(r['round']) == rnd
               and r['phase'] == phase and int(r['sign']) == sign]
        if not sel:
            return None
        qm = float(np.median([float(r['cmd_q']) for r in sel]))
        win = [r for r in sel if abs(float(r['cmd_q']) - qm) <= q_win] or sel
        got[phase] = dict(tau=float(np.median([float(r[f'tau_{joint}']) for r in win])),
                          dq=float(np.median([float(r[f'dq_{joint}']) for r in win])),
                          a=float(np.median([float(r['cmd_ddq']) for r in win])), n=len(win))
    a = 0.5 * (abs(got['accel']['a']) + abs(got['decel']['a']))
    if a <= 0:
        return None
    dq_gap = got['accel']['dq'] - got['decel']['dq']
    tau_gap = got['accel']['tau'] - got['decel']['tau']
    return dict(J=float((tau_gap - b_vis * dq_gap) / (2.0 * a)), a=float(a),
                dq_gap=float(dq_gap), tau_gap=float(tau_gap),
                dq_mid=float(abs(got['accel']['dq'])), n=got['accel']['n'] + got['decel']['n'])


def _step_estimate(rows, joint, rnd, rep, thresh=0.005, J=None, kp=60.0, amp=0.15):
    """从阶跃段估"首次可检测运动"时刻，并按 √(2Jθ/Δτ) 扣掉惯性上升时间。

    读出值 = 纯延迟 + 上升时间；只有减掉上升时间才是延迟。阈值取 max(给定阈值, 5σ静置)。
    """
    pre = [r for r in rows if r['joint'] == joint and int(r['round']) == rnd
           and int(r['sign']) == rep and float(r['speed_cmd']) == 0.0 and r['phase'] == 'settle']
    post = sorted([r for r in rows if r['joint'] == joint and int(r['round']) == rnd
                   and int(r['sign']) == rep and r['phase'] == 'step'],
                  key=lambda r: float(r['t_seg']))
    if not pre or not post:
        return None
    tail = pre[len(pre) // 2:] or pre
    base = [float(r[f'q_{joint}']) for r in tail]
    b0 = float(np.median(base))
    th = max(thresh, 5.0 * float(np.std(base)) if len(base) > 2 else thresh)
    t_read = None
    for i in range(max(len(post) - 2, 0)):
        if all(abs(float(post[i + j][f'q_{joint}']) - b0) > th for j in range(3)):
            t_read = float(post[i]['t_seg'])
            break
    out = dict(rep=rep, thresh_used=float(th), base_rad=b0,
               amp_used=float(amp), kp_used=float(kp))
    if t_read is None:
        out['t_read_ms'] = None
        return out
    out['t_read_ms'] = t_read * 1e3
    if J and J > 0:
        rise = float(np.sqrt(2.0 * J * th / max(kp * amp, 1e-9)))
        out['rise_ms'] = rise * 1e3
        out['delay_ms'] = t_read * 1e3 - rise * 1e3
    else:
        # J 非正说明 armature 段不可靠（calf 的重力梯度会淹没 2J·a）。
        # 这时仍给出读出值，只是不扣上升时间 —— 别把时延信息整条丢掉。
        out['rise_ms'] = None
        out['delay_ms'] = None
        out['note'] = 'J 非正：仅给读出值（含惯性上升时间），未扣减'
    return out


def load_sweep_csv(path):
    rows = list(csv.DictReader(open(path, newline='')))
    if not rows:
        raise ValueError(f'{path} 里没有数据行')
    return rows


def fit_sweep(csv_path, fit_min_v=0.2, quadratic=True, warm=0.15, step_thresh=0.005):
    rows = load_sweep_csv(csv_path)
    for r in rows:
        r['_t'] = float(r['t_seg'])
    # 等速/尺度段 -> 摩擦；accel/decel -> armature；step/settle -> 时延
    rows = [r for r in rows
            if r['phase'] in ('sweep', 'scale', 'accel', 'decel', 'step', 'settle')]
    rounds = sorted({int(r['round']) for r in rows})
    joints = sorted({r['joint'] for r in rows})
    report = dict(source=str(csv_path), fit_min_v=fit_min_v, quadratic=quadratic,
                  warm=warm, rounds=rounds, joints={})

    for joint in joints:
        per_round = {}
        for rnd in rounds:
            seg = {}
            speeds = sorted({abs(float(r['speed_cmd'])) for r in rows
                             if r['joint'] == joint and int(r['round']) == rnd
                             and float(r['speed_cmd']) > 0})
            tau_col, dq_col, q_col = SWEPT_TAU[joint], SWEPT_DQ[joint], f'q_{joint}'
            for v in speeds:
                for sign in (1, -1):
                    for phase in ('sweep', 'scale'):
                        sel = [x for x in rows if x['joint'] == joint
                               and int(x['round']) == rnd and x['phase'] == phase
                               and abs(float(x['speed_cmd'])) == v and int(x['sign']) == sign
                               and x['_t'] >= warm]
                        if not sel:
                            continue
                        seg[(phase, v, sign)] = dict(
                            tau=float(np.median([float(x[tau_col]) for x in sel])),
                            dq=float(np.median([float(x[dq_col]) for x in sel])),
                            err=float(np.median([float(x['cmd_q']) - float(x[q_col]) for x in sel])),
                            kd=float(sel[0]['kd']), n=len(sel))
            pts = []
            for v in speeds:
                pos, neg = seg.get(('sweep', v, 1)), seg.get(('sweep', v, -1))
                if pos and neg:
                    # 跟随率 = 实测 |dq| / 指令速度。腿自由时 ≈1（SDK 悬空仿真实测 0.94~1.0），
                    # 被地面/吊带拖住时明显 <1。这比 foot_force 更本质：不依赖传感器零偏。
                    ratio = (abs(pos['dq']) + abs(neg['dq'])) / (2.0 * v)
                    # 优先"逐位置配对"（同一位姿相减 → 重力严格抵消）；退化时才用窗口中位
                    pg = _paired_gamma(rows, joint, rnd, v)
                    if pg:
                        pts.append(dict(v=v, x=pg['x'], y=pg['y'], ratio=ratio, method='paired',
                                        bins=pg['bins'], y_std=pg['y_std'],
                                        tau_pos=pos['tau'], tau_neg=neg['tau'],
                                        n=pos['n'] + neg['n']))
                    else:
                        pts.append(dict(v=v, x=(abs(pos['dq']) + abs(neg['dq'])) / 2,
                                        y=(pos['tau'] - neg['tau']) / 2, ratio=ratio, method='window',
                                        tau_pos=pos['tau'], tau_neg=neg['tau'],
                                        n=pos['n'] + neg['n']))
            # 拟合 gamma = tau_c + b*x (+ c*x^2)
            use = [p for p in pts if p['x'] >= fit_min_v]
            fit = None
            if len(use) >= (3 if quadratic else 2):
                x = np.array([p['x'] for p in use])
                y = np.array([p['y'] for p in use])
                A = np.vstack([np.ones_like(x), x] + ([x ** 2] if quadratic else [])).T
                coef, *_ = np.linalg.lstsq(A, y, rcond=None)
                fit = dict(tau_c=float(coef[0]), b=float(coef[1]),
                           c=float(coef[2]) if quadratic else 0.0,
                           resid=float(np.abs(A @ coef - y).max()), points=len(use),
                           pts=[[float(a), float(b_)] for a, b_ in zip(x, y)],
                           dropped=len(pts) - len(use))
                # 线性拟合作交叉校验：点数少时二次项会把黏性整段吸走（甚至压成负值），
                # 两套结果差得多就说明这批取点不足以定出黏性。
                if quadratic and len(use) >= 2:
                    L = np.vstack([np.ones_like(x), x]).T
                    lc, *_ = np.linalg.lstsq(L, y, rcond=None)
                    fit['linear'] = dict(tau_c=float(lc[0]), b=float(lc[1]),
                                         resid=float(np.abs(L @ lc - y).max()))
            # Kp 标定段：同一(速度,方向)下只改 Kd。交付力矩恒等于负载，所以 τ 几乎不变，
            # Kd 的变化被位置误差吸收：Δerr = ΔKd·dq/Kp  ->  Kp = ΔKd·dq/Δerr。
            # 注意：Kd 变化**不能**标定 τ 的读取尺度（仿真验证 Δτ≈0），别用它做尺度校正。
            kp_cal = []
            for (phase, v, sign), s_ in seg.items():
                if phase != 'scale':
                    continue
                base = seg.get(('sweep', v, sign))
                if base is None:
                    continue
                dkd, derr = s_['kd'] - base['kd'], s_['err'] - base['err']
                if abs(dkd) < 1e-9 or abs(derr) < 1e-6:
                    continue
                kp_cal.append(dict(v=v, sign=sign, dKd=dkd, dq=s_['dq'], derr=derr,
                                   dtau=s_['tau'] - base['tau'],
                                   kp=dkd * s_['dq'] / derr))
            # armature：加减速段（用等速段给出的黏性 b 扣掉 dq 残差）
            b_vis = fit['b'] if fit and fit['b'] > 0 else 0.0
            arm = {}
            for sign in (1, -1):
                r = _armature_j(rows, joint, rnd, sign, b_vis=b_vis)
                if r:
                    arm[str(sign)] = r
            Jref = float(np.median([v['J'] for v in arm.values()])) if arm else None
            # 时延：阶跃段（幅度与 Kp 都从 CSV 里反推，不依赖跑的时候传了什么）
            step_rows = [r for r in rows if r['joint'] == joint and int(r['round']) == rnd
                         and r['phase'] == 'step']
            steps = []
            for rep in sorted({int(r['sign']) for r in step_rows}):
                kp_used = float(next(r['kp'] for r in step_rows if int(r['sign']) == rep))
                pre = [r for r in rows if r['joint'] == joint and int(r['round']) == rnd
                       and int(r['sign']) == rep and r['phase'] == 'settle'
                       and float(r['speed_cmd']) == 0.0]
                qbase = float(np.median([float(r[f'q_{joint}']) for r in pre])) if pre else None
                cmdq = float(np.median([float(r['cmd_q']) for r in step_rows
                                        if int(r['sign']) == rep]))
                amp = abs(cmdq - qbase) if qbase is not None else 0.15
                s = _step_estimate(rows, joint, rnd, rep, thresh=step_thresh, J=Jref,
                                   kp=kp_used, amp=amp)
                if s:
                    steps.append(s)
            # 优先用「单方向 + 外部 b」：两个方向的 Δdq 往往很接近（伺服滞后相似），
            # 联立解在那种情况下近乎平行 → 病态，会把 J 拉偏、b 压成负值。
            # 联立只在条件数够好、且与单方向结果一致时采用。
            arm_solved = None
            if arm:
                per_sign_J = float(np.median([v['J'] for v in arm.values()]))
                arm_solved = dict(J=per_sign_J, b=b_vis, solved='单方向+外部b',
                                  spread=float('nan'), a=float(next(iter(arm.values()))['a']),
                                  parts={k: v['J'] for k, v in arm.items()})
                jb2 = _armature_jb(arm, b_fallback=b_vis)
                if jb2 and jb2['solved'] == '2x2':
                    ok_cond = abs(jb2['b']) < 5.0 * max(abs(b_vis), 0.1)
                    ok_agree = abs(jb2['J'] / per_sign_J - 1) < 0.2
                    arm_solved['two_by_two'] = dict(J=jb2['J'], b=jb2['b'],
                                                    used=bool(ok_cond and ok_agree))
                    if ok_cond and ok_agree:
                        arm_solved = dict(jb2, solved='2x2', spread=jb2['spread'],
                                          parts=arm_solved['parts'])
            # 时延：多次重复给均值 ± 半极差（读出被 2ms 采样栅格量化，别过度解读）
            dly = [s['delay_ms'] for s in steps if s.get('delay_ms') is not None]
            raw = [s['t_read_ms'] for s in steps if s.get('t_read_ms') is not None]
            step_summary = None
            if dly:
                step_summary = dict(n=len(dly), mean_ms=float(np.mean(dly)),
                                    spread_ms=float((max(dly) - min(dly)) / 2),
                                    reps=[round(x, 1) for x in dly], raw_reads=[round(x, 1) for x in raw])
            elif raw:
                # J 不可用：只报读出值（上界），明确标注
                step_summary = dict(n=0, mean_ms=None, spread_ms=None,
                                    reps=[], raw_reads=[round(x, 1) for x in raw],
                                    note='J 非正，读出值未扣上升时间（是上界）')
            per_round[rnd] = dict(points=pts, fit=fit, kp_cal=kp_cal,
                                  armature=arm, armature_jb=arm_solved,
                                  step=steps, step_summary=step_summary)
        report['joints'][joint] = per_round

    # 可重复性：各关节的 tau_c / b 在轮次之间的差异
    repeat = {}
    for joint, per_round in report['joints'].items():
        got = [v['fit'] for v in per_round.values() if v.get('fit')]
        if len(got) >= 2:
            repeat[joint] = dict(
                tau_c=[round(g['tau_c'], 4) for g in got], b=[round(g['b'], 4) for g in got],
                tau_c_spread_pct=round(100 * (max(g['tau_c'] for g in got) /
                                              max(min(g['tau_c'] for g in got), 1e-9) - 1), 2),
                b_spread_pct=round(100 * (max(g['b'] for g in got) /
                                          max(min(g['b'] for g in got), 1e-9) - 1), 2))
    report['repeatability'] = repeat
    return report


def print_report(report, injected=None):
    print(f"== 等速扫描辨识结果（{report['source']}）==")
    for joint, per_round in report['joints'].items():
        for rnd, data in sorted(per_round.items()):
            fit = data.get('fit')
            if not fit:
                print(f"  {joint} round {rnd}: 有效速度点不足，未拟合")
                continue
            tag = '二次' if report['quadratic'] else '线性'
            print(f"  {joint:<16s} r{rnd} {tag}拟合(v≥{report['fit_min_v']:g}, {fit['points']}点)  "
                  f"库仑 τ_c={fit['tau_c']:+.4f} N·m   黏性 b={fit['b']:+.4f} N·m·s/rad   "
                  f"c={fit['c']:+.4f}   最大残差 {fit['resid']:.4f}")
            if injected:
                print(f"      vs 期望 τ_c={injected[0]:g}, b={injected[1]:g}  "
                      f"→ 偏差 {100 * (fit['tau_c'] / injected[0] - 1):+.1f}% / "
                      f"{100 * (fit['b'] / injected[1] - 1):+.1f}%")
            if fit.get('linear'):
                print(f"      线性交叉校验: τ_c={fit['linear']['tau_c']:+.4f}  "
                      f"b={fit['linear']['b']:+.4f}  (残差 {fit['linear']['resid']:.4f})")
            if fit['points'] <= 3:
                print(f"      ⚠ 可用速度点只有 {fit['points']} 个：二次拟合病态，黏性可能被 c 吸收"
                      "甚至变负 —— 建议再给 1~2 个速度点")
            if fit['b'] <= 0:
                print("      ⚠ 黏性拟合为负（非物理）：几乎必然是取点不足所致，别用它")
            if abs(fit['tau_c']) > 1e-9:
                print(f"      b/τ_c = {fit['b'] / fit['tau_c']:.3f}"
                      "（无尺度比值：τ 读取尺度未知时，用它和仿真对比）")
            ratios = [p['ratio'] for p in data.get('points', [])]
            if ratios:
                worst = min(ratios)
                print("     跟随率 (实测|dq|/指令速度，1.0=腿自由): "
                      + ", ".join(f"{p['v']:g}→{p['ratio']:.2f}" for p in data.get('points', []))
                      + ("  ← 最低 %.2f，腿很可能被外部约束拖住，数据按不可信处理" % worst
                         if worst < 0.6 else "  ✓ 全部接近 1，腿是自由的"))
            for sign, r in sorted(data.get('armature', {}).items(), key=lambda x: x[0]):
                print(f"      armature(sign={sign}): J=I_link+I_arm={r['J']:+.4f} kg·m²  "
                      f"a=±{r['a']:g} rad/s²  τ差={r['tau_gap']:+.4f} N·m  "
                      f"|dq|中点≈{r['dq_mid']:.2f}  Δdq={r['dq_gap']:+.3f}")
            jb = data.get('armature_jb')
            if jb:
                parts = "，".join(f"{k}:{v:+.5f}" for k, v in jb.get('parts', {}).items())
                print(f"      armature: **J = I_link+I_arm = {jb['J']:+.5f} kg·m²**"
                      f"（{jb['solved']}；各方向 J: {parts}；外部 b={jb['b']:+.4f}）")
                tb = jb.get('two_by_two')
                if tb:
                    print(f"        联立解诊断: J={tb['J']:+.5f} b={tb['b']:+.4f} → "
                          + ("条件数可接受且与单方向一致，已采用" if tb['used'] else
                             "两方向 Δdq 太接近 → 病态（b 变负），按单方向结果为准"))
            ss = data.get('step_summary')
            if ss and ss.get('mean_ms') is not None:
                print(f"      时延合计: **{ss['mean_ms']:+.1f} ± {ss['spread_ms']:.1f} ms**"
                      f"（{ss['n']} 次: {ss['reps']}；读出被 2ms 采样栅格量化，别过度解读）")
            elif ss:
                print(f"      时延: J 不可用，仅读出值 {ss.get('raw_reads')} ms"
                      "（未扣惯性上升时间，是**上界**）")
            for s in data.get('step', []):
                if s.get('delay_ms') is not None:
                    print(f"      时延(第{s['rep']}次): 读出 {s['t_read_ms']:.1f} ms − 上升时间 "
                          f"{s['rise_ms']:.1f} ms = **{s['delay_ms']:+.1f} ms**"
                          f"（阈值 {s['thresh_used']:.4f} rad，Kp={s['kp_used']:g}，幅度 {s['amp_used']:.3f}）")
                else:
                    print(f"      时延(第{s['rep']}次): 未检出（阈值 {s['thresh_used']:.4f} rad）")
            for k in data.get('kp_cal', []):
                print(f"      Kp 标定: v={k['v']:+.2f} sign={k['sign']:+d} ΔKd={k['dKd']:+.2f} "
                      f"dq={k['dq']:+.3f} Δerr={k['derr']:+.5f} Δτ={k['dtau']:+.4f} "
                      f"→ Kp_est={k['kp']:.1f}")
    if report.get('repeatability'):
        print("\n== 可重复性（轮次之间）==")
        for joint, rep in report['repeatability'].items():
            print(f"  {joint:<16s} τ_c {rep['tau_c']} 差 {rep['tau_c_spread_pct']:.1f}% | "
                  f"b {rep['b']} 差 {rep['b_spread_pct']:.1f}%")
    print("\n判据：轮次差 <1% 才算工况稳定，可回填仿真；>5% 先查温度/吊装/接触。")
    print("     τ 读取尺度未知时，τ_c 与 b 会同比例偏移 —— 用无尺度的 b/τ_c 与仿真比。")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runtime', nargs='?', type=Path, help='onnxreal.sh 同款输入（export 目录或 runtime.json）')
    p.add_argument('--analyze', type=Path, help='离线：读 sweep CSV 出结论，不碰机器人')
    p.add_argument('--iface', help='连机器人的有线网卡，如 enp12s0')
    p.add_argument('--domain-id', type=int, default=0, help='DDS 域号（实机 0；SDK 仿真 77）')
    p.add_argument('--allow-loopback', action='store_true',
                   help='允许 --iface lo（仅 SDK 仿真链路用；与真机无关）')
    p.add_argument('--yes', action='store_true',
                   help='跳过交互输入 MOVE（仅能与 --allow-loopback 同用）')
    p.add_argument('--skip-sport-release', action='store_true',
                   help='跳过运动服务释放（仅能与 --allow-loopback 同用；仿真无该 RPC）')
    p.add_argument('--execute', action='store_true', help='真的接管（需输入 MOVE 确认）')
    p.add_argument('--dry-run', action='store_true', help='离线：只打印计划')
    p.add_argument('--sweep-joints', default='FR_calf_joint,FR_thigh_joint',
                   help='要扫的关节（SDK 名，逗号分隔）')
    p.add_argument('--speeds', type=float, nargs='+', default=[0.2, 0.5, 1.0, 2.0],
                   help='恒速段速度 rad/s（≥0.2：更低的速度端摩擦不可信）')
    p.add_argument('--scale-speeds', type=float, nargs='*', default=[0.5, 1.0],
                   help='做 Kd 尺度段的速度子集')
    p.add_argument('--rounds', type=int, default=2, help='重复轮数（≥2 才能给可重复性）')
    p.add_argument('--travel', type=float, default=0.6, help='往返总弧度（两侧对称）')
    p.add_argument('--travel-margin', type=float, default=0.05, help='距关节限位的余量 rad')
    p.add_argument('--v-pre', type=float, default=0.1, help='预置到区间起点的低速 rad/s')
    p.add_argument('--settle-pre', type=float, default=0.3, help='预置后静置秒数')
    p.add_argument('--sweep-kp', type=float, default=60.0, help='测量段 Kp')
    p.add_argument('--sweep-kd', type=float, default=1.0, help='测量段 Kd（必须>0）')
    p.add_argument('--kd-scale', type=float, default=3.0,
                   help='Kd 尺度段的倍数；1.0 = 不做该段')
    p.add_argument('--log-rate', type=float, default=500.0, help='采样/下发循环频率 Hz')
    p.add_argument('--armature', dest='armature', action='store_true', default=True,
                   help='加"加减速段"辨识 J=I_link+I_armature（默认开）')
    p.add_argument('--no-armature', dest='armature', action='store_false')
    p.add_argument('--accel-a', type=float, default=4.0, help='加减速段的加速度 rad/s²')
    p.add_argument('--step-test', dest='step_test', action='store_true', default=True,
                   help='加"阶跃段"测时延（默认开；相位法在关节层不可辨识，不做）')
    p.add_argument('--no-step-test', dest='step_test', action='store_false')
    p.add_argument('--step-amp', type=float, default=0.15, help='阶跃幅度 rad')
    p.add_argument('--step-time', type=float, default=0.6, help='阶跃后记录时长 s')
    p.add_argument('--step-settle', type=float, default=1.0, help='阶跃前静置时长 s')
    p.add_argument('--step-repeats', type=int, default=2, help='阶跃重复次数')
    p.add_argument('--step-kp', type=float, default=None, help='阶跃用的 Kp（默认同 sweep-kp）')
    p.add_argument('--step-thresh', type=float, default=0.005, help='判首次运动的阈值 rad')
    p.add_argument('--stand-hold', type=float, default=1.0, help='到参考姿态后静置秒数')
    p.add_argument('--max-foot-force-n', type=float, default=0.0,
                   help='四足总压力上限；0 = 关闭（默认）。本机足传感器已失效，'
                        '该判据默认关闭，离地判据改用跟随率（实测|dq|/指令速度，≈1 即自由）。'
                        '足力正常的机器人可显式给 90（站立≈124~129 N、吊起≈53~64 N）')
    p.add_argument('--hanging-check-s', type=float, default=1.5, help='离地检查时长')
    p.add_argument('--fit-min-v', type=float, default=0.2, help='离线拟合的最低速度')
    p.add_argument('--linear-fit', action='store_true', help='离线只用线性项')
    p.add_argument('--expect-tau-c', type=float, default=None, help='离线：对照用的库仑期望值（如仿真注入值）')
    p.add_argument('--expect-b', type=float, default=None, help='离线：对照用的黏性期望值')
    for name, value in dict(stand_time=8., stand_kp=STAND_PD[0], stand_kd=STAND_PD[1],
                            official_stand_hold_time=1., track_start_time=2., hold_time=3.,
                            prestand_damp_time=4., damp_time=4., damp_kd=5., lowcmd_rate=500.,
                            state_wait=10., state_timeout=.1, preflight_time=2., min_voltage=24.,
                            max_temperature=70., preflight_tilt=.55, preflight_joint_speed=1.,
                            max_joint_speed=18., orientation_abort=.55).items():
        p.add_argument('--' + name.replace('_', '-'), type=float, default=value)
    p.add_argument('--max-consecutive-misses', type=int, default=5)
    p.add_argument('--joint-speed-mode', choices=('warn', 'stop'), default='warn')
    p.add_argument('--velocity-filter-alpha', type=float, default=1.0)
    a = p.parse_args(argv)

    if a.analyze:
        return a
    for name in ('iface', 'runtime'):
        if getattr(a, name) is None:
            p.error(f'{name} 是必需参数（或用 --analyze 走离线拟合）')
    if a.execute and a.dry_run:
        p.error('--execute cannot be combined with --dry-run')
    if a.sweep_kd <= 0:
        p.error('sweep-kd 必须 > 0：Kd=0 时摩擦约束会抖振，读数不可用')
    if any(v < 0.2 for v in a.speeds):
        p.error('speeds 建议 ≥0.2 rad/s；更低的速度端摩擦被正则化/Stribeck 削弱，不可信')
    if a.rounds < 1:
        p.error('rounds 必须 ≥1')
    if not 0 < a.kd_scale:
        p.error('kd-scale 必须 > 0')
    # 真机路径不许被绕过：跳过确认/跳过释放只在显式声明环回（仿真）时可用
    if a.yes and not a.allow_loopback:
        p.error('--yes 只能与 --allow-loopback 同用：真机必须交互输入 MOVE')
    if a.skip_sport_release and not a.allow_loopback:
        p.error('--skip-sport-release 只能与 --allow-loopback 同用')
    if a.allow_loopback and a.iface != 'lo':
        p.error('--allow-loopback 只对 --iface lo 有意义')
    a._swept_index = 0
    if a.step_kp is None:
        a.step_kp = a.sweep_kp
    if not 0 < a.step_kp:
        p.error('step-kp 必须 > 0')
    if not 0 < a.accel_a:
        p.error('accel-a 必须 > 0')
    if a.step_repeats < 1:
        p.error('step-repeats 必须 ≥1')
    return a


def main(argv=None):
    args = parse_args(argv)
    if args.analyze:
        report = fit_sweep(args.analyze, fit_min_v=args.fit_min_v,
                           quadratic=not args.linear_fit, step_thresh=args.step_thresh)
        injected = (args.expect_tau_c, args.expect_b) \
            if args.expect_tau_c is not None and args.expect_b is not None else None
        print_report(report, injected=injected)
        out = args.analyze.parent / 'joint_sweep_fit.json'
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"\n[fit] {out}")
        return 0
    if args.dry_run:
        print('[dry-run] 离线：不初始化 DDS，不下发 LowCmd')
        print(f"[dry-run] 关节 {args.sweep_joints} | 速度 {args.speeds} rad/s | "
              f"{args.rounds} 轮 | 行程 {args.travel:g}rad | Kp/Kd={args.sweep_kp:g}/{args.sweep_kd:g}"
              + (f" | Kd 尺度段 ×{args.kd_scale:g} @ {args.scale_speeds}"
                 if args.kd_scale != 1.0 else ''))
        print('[dry-run] 序列：释放运动服务 → 阻尼 → 插值到参考首帧 → 离地检查 → 逐段扫描')
        print('[dry-run] 前置条件：机器人必须吊带吊起、四足离地（判据用跟随率，不依赖足传感器）')
        return 0
    if args.iface == 'lo' and not args.allow_loopback:
        print('[joint-sweep] lo 是环回接口：本入口面向实机；SDK 仿真请显式加 --allow-loopback')
        return 2
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    args.log = args.runtime.parent / 'joint_sweep.csv'
    if args.log.exists():
        raise FileExistsError(args.log)
    controller = JointSweep(args)
    ChannelFactoryInitialize(args.domain_id, args.iface)
    controller.run_real()
    # 运行中被中止（看门狗/异常）必须以非零码结束，否则调用脚本会以为扫描成功。
    # Ctrl+C 是操作者主动停止，仍按 0 退出（与既有实机入口一致）。
    return 1 if getattr(controller, 'aborted', False) else 0


if __name__ == '__main__':
    raise SystemExit(main())
