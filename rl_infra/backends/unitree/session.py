"""Go2 低层接管会话：DDS 收发、状态读取、预检、站立插值与安全收尾。

来源与定位
----------
这里的每个过程都**逐字移植**自外部仓库里唯一经过真机验证的部署状态机
（原 `rl_infra/deploy/go2_stepping_sdk.py` 的 `SteppingSdkDeploy` 与
`go2_stepping_real.py` 的 `RealSteppingDeploy`），移植目的是让 rl-infra 不再依赖那个仓库。
**不重写、不"顺手优化"**：真机验收依据的就是这些时序、超时、打印与判据。

被有意丢掉的部分（那是原仓库的**策略特定**代码，本仓用不到）：
`SteppingSdkDeploy.__init__` 的 deploy.yaml/track/ONNX 加载、336 维 obs 契约
（`observation`/`nominal_target`/`run`/`_dry_run`/`PolicyObservationHistory`/`cycle_hold`）、
`RealSteppingDeploy` 的 336 维 `rollout_stages`/`write_log`、以及三个只服务于旧入口的
`diagnose_*`（`--diagnose-lowcmd/hold/stand-cycle`，本仓所有入口都把对应参数置零或未定义）。
日志与 RL 主循环改由子类提供（见下面的契约）。

子类契约（**必须显式实现，不再依赖隐式属性**——这是原实现最容易出错的地方）
------------------------------------------------------------------------
必须提供：

* `dt`: float                 控制步长（秒）
* `kp_sdk`, `kd_sdk`: (12,)   站位/插值相位下发的 PD 增益（SDK 序）
* `real_kp_sdk`, `real_kd_sdk`: (12,)  站立与交接相位用的 PD（SDK 序）
* `q_target_sdk`: (12,)       当前要下发的目标角（SDK 序）
* `command_kp_scale`: float   下发增益的整体缩放（0 = 只给阻尼）

必须实现（调用点见 `run_real`）：

* `reference_start_sdk() -> (12,)`  要插值到的"参考首帧姿态"（SDK 序）
* `rollout_stages(rows) -> None`    RL 主循环；每步把遥测行 append 进 `rows`
* `write_log(rows) -> None`         收尾落盘（在 finally 里必然被调用一次）

子类可以覆盖 `make_log_buffer()`，提供预分配或异步缓冲；默认仍返回 list，兼容
不需要高频日志的低层诊断入口。

`run_real` 需要的 `args` 字段：`execute`、`lowcmd_rate`、`state_wait`、`state_timeout`、
`preflight_time`、`min_voltage`、`max_temperature`、`preflight_tilt`、`preflight_joint_speed`、
`prestand_damp_time`、`stand_time`、`official_stand_hold_time`、`track_start_time`、`hold_time`、
`damp_time`、`damp_kd`。

安全
----
`publish_enabled` 是**唯一**的 LowCmd 闸门：`False` 时 `_publish` 直接返回。所有入口在
`run_real` 里必须先 `--execute` 且输入 `MOVE` 才会把它置真；收尾（含异常与 Ctrl+C）一定走
`publish_enabled=False` + `damp()` + `write_log()`。
"""
from __future__ import annotations

import gc
import threading
import time
from pathlib import Path

import numpy as np
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread

from rl_infra.backends.unitree.joints import (
    GO2_OFFICIAL_STAND_Q_SDK,
    JOINT_HI_SDK,
    JOINT_LO_SDK,
    orientation_error,
    quat_matrix,
    quat_normalize,
)
from rl_infra.backends.unitree.low_state import extract_low_state_fields

CONFIRMATION = "MOVE"
POS_STOP_F = 2.146e9
VEL_STOP_F = 16000.0


def udp_rcvbuf_errors() -> int | None:
    """读宿主机 UDP socket 缓冲丢包计数（/proc/net/snmp 的 RcvbufErrors）。"""
    try:
        lines = Path("/proc/net/snmp").read_text(encoding="utf-8").splitlines()
        for index in range(len(lines) - 1):
            if lines[index].startswith("Udp:") and lines[index + 1].startswith("Udp:"):
                names = lines[index].split()[1:]
                values = lines[index + 1].split()[1:]
                return int(dict(zip(names, values))["RcvbufErrors"])
    except (OSError, KeyError, ValueError):
        pass
    return None


class RealSession:
    """低层接管会话基类（不含任何策略/观测契约）。"""

    def __init__(self, args):
        if args.lowcmd_rate <= 0.0:
            raise ValueError("--lowcmd-rate must be positive")
        if args.damp_time < 0.0:
            raise ValueError("--damp-time must be non-negative")
        if args.prestand_damp_time < 0.0:
            raise ValueError("--prestand-damp-time must be non-negative")
        if args.damp_kd <= 0.0:
            raise ValueError("--damp-kd must be positive")
        self.args = args

        self.low_state: LowState_ | None = None
        self._state_lock = threading.Lock()
        self._latest_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._latest_tau_est: np.ndarray | None = None
        self._latest_accelerometer: np.ndarray | None = None
        self._latest_low_state_fields: dict | None = None
        self.state_stamp = 0.0
        self.state_count = 0
        self.state_last_interval = 0.0
        self.state_max_interval = 0.0
        self.publish_count = 0
        self.publish_stamp = 0.0
        self.publish_last_interval = 0.0
        self.publish_last_duration = 0.0
        self.publish_last_encode_duration = 0.0
        self.publish_last_crc_duration = 0.0
        self.publish_last_write_duration = 0.0
        self.publish_max_interval = 0.0
        self.publish_max_duration = 0.0
        self.state_read_none_count = 0
        self.state_invalid_count = 0
        self.crc = CRC()
        self.command = unitree_go_msg_dds__LowCmd_()
        self.command.head[0], self.command.head[1] = 0xFE, 0xEF
        self.command.level_flag = 0xFF
        for motor in self.command.motor_cmd:
            motor.mode = 0x01
            # Go2 低层例程把 20 个 IDL 槽位全部初始化为停止哨兵，随后只覆盖 12 个真实关节。
            motor.q = POS_STOP_F
            motor.kp = 0.0
            motor.dq = VEL_STOP_F
            motor.kd = 0.0
            motor.tau = 0.0
        self.q_target_sdk = np.zeros(12, dtype=np.float32)
        # Optional complete q/dq/kp/kd/tau frame supplied by a policy adapter.
        # None preserves the built-in position-controller path.
        self.motor_frame_sdk = None
        self.command_kp_scale = 0.0
        self.publish_enabled = False

        self.release_completed = False
        self.orientation_warning_active = False
        self.gc_start = 0.0
        self.gc_last_end = 0.0
        self.gc_last_pause = 0.0
        self.gc_max_pause = 0.0
        self.gc_last_generation = -1
        self.gc_last_collected = 0
        self.gc_last_uncollectable = 0
        self.udp_rcvbuf_errors_start = udp_rcvbuf_errors()
        gc.callbacks.append(self._gc_callback)

    # -- 子类契约（这里只声明，不提供默认实现，避免"忘了覆盖"变成静默错误）------
    def reference_start_sdk(self) -> np.ndarray:
        raise NotImplementedError("子类必须给出要插值到的参考首帧姿态（SDK 序）")

    def rollout_stages(self, rows: list) -> None:
        raise NotImplementedError("子类必须实现 RL 主循环")

    def write_log(self, rows: list) -> None:
        raise NotImplementedError("子类必须实现落盘")

    def make_log_buffer(self):
        """Return the rollout telemetry sink; policy runners may preallocate it."""
        return []

    def run_realtime_rollout(self, rows) -> None:
        """Run the policy region without cyclic-GC stop-the-world pauses."""
        # Flush cyclic garbage while the robot is still holding its reference pose.
        # Reference counting remains active while cyclic GC is disabled.
        collected = gc.collect()
        gc_was_enabled = gc.isenabled()
        self.gc_max_pause = 0.0
        self.gc_last_pause = 0.0
        self.gc_last_end = 0.0
        print(f"[gc] collected {collected} objects; cyclic GC disabled during rollout")
        gc.disable()
        try:
            self.rollout_stages(rows)
        finally:
            if gc_was_enabled:
                gc.enable()
            print(f"[gc] cyclic GC restored (enabled={gc.isenabled()})")

    # -- DDS 收发与状态 -------------------------------------------------------
    def initialize(self) -> None:
        self.publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.publisher.Init()
        self.subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        # 不走 ChannelSubscriber 的 listener 路径（每次回调只 take(1)）。用一个阻塞读取线程
        # 通过 SDK 公开的 Read 接口一次排空一条。
        self.subscriber.Init()
        self.state_reader_thread = threading.Thread(
            target=self._state_reader_loop,
            name="go2_lowstate_reader",
            daemon=True,
        )
        self.state_reader_thread.start()
        deadline = time.monotonic() + self.args.state_wait
        while self._latest_state is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if self._latest_state is None:
            raise RuntimeError("no rt/lowstate received; check unitree_mujoco, domain-id, and interface")

    def _state_reader_loop(self) -> None:
        while True:
            message = self.subscriber.Read(timeout=0.1)
            if message is not None and hasattr(message, "motor_state"):
                try:
                    self._on_state(message)
                except RuntimeError:
                    self.state_invalid_count += 1
            else:
                self.state_read_none_count += 1

    def _on_state(self, message: LowState_) -> None:
        # 在读取线程里就把每个字段拷出来：CycloneDDS 可能在 Read() 返回后复用/改写消息对象，
        # 直接把它交给控制线程会出现"关节与四元数来自不同样本"的撕裂状态。
        q_sdk = np.asarray(
            [message.motor_state[i].q for i in range(12)], dtype=np.float32
        ).copy()
        dq_sdk = np.asarray(
            [message.motor_state[i].dq for i in range(12)], dtype=np.float32
        ).copy()
        tau_est_sdk = np.asarray(
            [message.motor_state[i].tau_est for i in range(12)], dtype=np.float32
        ).copy()
        quat = quat_normalize(
            np.asarray(message.imu_state.quaternion, dtype=np.float64)
        ).copy()
        gyro = np.asarray(message.imu_state.gyroscope, dtype=np.float32).copy()
        accelerometer = np.asarray(
            message.imu_state.accelerometer, dtype=np.float32
        ).copy()
        # Keep the complete readable LowState payload as a coherent snapshot.
        # These arrays are created in the DDS callback, never in the policy hot
        # path. The 50 Hz policy loop copies them into a persistent adapter
        # context, so adapters do not retain CycloneDDS-owned message objects.
        low_state_fields = extract_low_state_fields(message)
        if not all(
            np.all(np.isfinite(x))
            for x in (q_sdk, dq_sdk, tau_est_sdk, quat, gyro, accelerometer)
        ):
            raise RuntimeError("non-finite value in rt/lowstate")
        now = time.monotonic()
        with self._state_lock:
            if self.state_stamp:
                self.state_last_interval = now - self.state_stamp
                self.state_max_interval = max(
                    self.state_max_interval, self.state_last_interval
                )
            self.low_state = message
            self._latest_state = (q_sdk, dq_sdk, quat, gyro)
            self._latest_tau_est = tau_est_sdk
            self._latest_accelerometer = accelerometer
            self._latest_low_state_fields = low_state_fields
            self.state_stamp = now
            self.state_count += 1

    def read_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with self._state_lock:
            state_stamp = self.state_stamp
            state = self._latest_state
        state_age = time.monotonic() - state_stamp if state_stamp else float("inf")
        if state is None or state_age > self.args.state_timeout:
            raise RuntimeError(
                f"rt/lowstate is stale (age={state_age:.3f}s, "
                f"limit={self.args.state_timeout:.3f}s)"
            )
        return tuple(value.copy() for value in state)

    def read_state_with_tau(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """返回同一帧 LowState 的 q、dq、IMU 姿态、陀螺与 tau_est。"""
        with self._state_lock:
            state_stamp = self.state_stamp
            state = self._latest_state
            tau_est = self._latest_tau_est
        state_age = time.monotonic() - state_stamp if state_stamp else float("inf")
        if state is None or tau_est is None or state_age > self.args.state_timeout:
            raise RuntimeError(
                f"rt/lowstate is stale (age={state_age:.3f}s, "
                f"limit={self.args.state_timeout:.3f}s)"
            )
        q, dq, quat, gyro = state
        return q.copy(), dq.copy(), quat.copy(), gyro.copy(), tau_est.copy()

    def read_state_with_tau_and_accel(
        self,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        """返回同一帧 LowState 的 q、dq、IMU 姿态、陀螺、加速度计与 tau_est。"""
        with self._state_lock:
            state_stamp = self.state_stamp
            state = self._latest_state
            tau_est = self._latest_tau_est
            accelerometer = self._latest_accelerometer
        state_age = time.monotonic() - state_stamp if state_stamp else float("inf")
        if (
            state is None
            or tau_est is None
            or accelerometer is None
            or state_age > self.args.state_timeout
        ):
            raise RuntimeError(
                f"rt/lowstate is stale (age={state_age:.3f}s, "
                f"limit={self.args.state_timeout:.3f}s)"
            )
        q, dq, quat, gyro = state
        return (
            q.copy(), dq.copy(), quat.copy(), gyro.copy(),
            accelerometer.copy(), tau_est.copy(),
        )

    def read_state_with_tau_and_accel_stamped(
        self,
    ) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float
    ]:
        """Return one coherent LowState snapshot plus its host monotonic timestamp."""
        with self._state_lock:
            state_stamp = self.state_stamp
            state = self._latest_state
            tau_est = self._latest_tau_est
            accelerometer = self._latest_accelerometer
        state_age = time.monotonic() - state_stamp if state_stamp else float("inf")
        if (
            state is None
            or tau_est is None
            or accelerometer is None
            or state_age > self.args.state_timeout
        ):
            raise RuntimeError(
                f"rt/lowstate is stale (age={state_age:.3f}s, "
                f"limit={self.args.state_timeout:.3f}s)"
            )
        q, dq, quat, gyro = state
        return (
            q.copy(), dq.copy(), quat.copy(), gyro.copy(),
            accelerometer.copy(), tau_est.copy(), float(state_stamp),
        )

    def read_full_low_state_stamped(self):
        """Return the policy state plus every readable LowState field.

        The returned mapping never contains the DDS message object. Arrays are
        copied while holding the state lock so every field belongs to the same
        received sample and can safely outlive the callback.
        """
        with self._state_lock:
            state_stamp = self.state_stamp
            state = self._latest_state
            tau_est = self._latest_tau_est
            accelerometer = self._latest_accelerometer
            fields = self._latest_low_state_fields
            if state is not None and tau_est is not None \
                    and accelerometer is not None and fields is not None:
                q, dq, quat, gyro = (value.copy() for value in state)
                tau = tau_est.copy()
                accel = accelerometer.copy()
                snapshot = {
                    name: (value.copy() if isinstance(value, np.ndarray) else value)
                    for name, value in fields.items()
                }
            else:
                snapshot = None
        state_age = time.monotonic() - state_stamp if state_stamp else float("inf")
        if snapshot is None or state_age > self.args.state_timeout:
            raise RuntimeError(
                f"rt/lowstate is stale (age={state_age:.3f}s, "
                f"limit={self.args.state_timeout:.3f}s)"
            )
        return q, dq, quat, gyro, accel, tau, float(state_stamp), snapshot

    def _publish(self) -> None:
        if not self.publish_enabled:
            return
        publish_start = time.monotonic()
        if self.publish_stamp:
            self.publish_last_interval = publish_start - self.publish_stamp
            self.publish_max_interval = max(
                self.publish_max_interval, self.publish_last_interval
            )
        self.publish_stamp = publish_start
        self.publish_count += 1
        if self.motor_frame_sdk is None:
            q = np.clip(self.q_target_sdk, JOINT_LO_SDK, JOINT_HI_SDK)
            values = zip(q, np.zeros(12), self.kp_sdk * self.command_kp_scale,
                         self.kd_sdk * self.command_kp_scale, np.zeros(12))
        else:
            frame = self.motor_frame_sdk
            values = zip(frame['q'], frame['dq'], frame['kp'], frame['kd'], frame['tau'])
        for i, (q, dq, kp, kd, tau) in enumerate(values):
            motor = self.command.motor_cmd[i]
            motor.q = float(q); motor.dq = float(dq)
            motor.kp = float(kp); motor.kd = float(kd); motor.tau = float(tau)
        encode_done = time.monotonic()
        self.command.crc = self.crc.Crc(self.command)
        crc_done = time.monotonic()
        self.publisher.Write(self.command)
        write_done = time.monotonic()
        self.publish_last_encode_duration = encode_done - publish_start
        self.publish_last_crc_duration = crc_done - encode_done
        self.publish_last_write_duration = write_done - crc_done
        self.publish_last_duration = write_done - publish_start
        self.publish_max_duration = max(
            self.publish_max_duration, self.publish_last_duration
        )

    def damp(self) -> None:
        self.motor_frame_sdk = None
        try:
            self.q_target_sdk = self.read_state()[0]
        except RuntimeError:
            pass
        self.command_kp_scale = 0.0
        # 停止前同步发若干次阻尼指令。
        damping_kd = float(getattr(self.args, "damp_kd", 2.0))
        for _ in range(25):
            for i in range(12):
                motor = self.command.motor_cmd[i]
                motor.kp = 0.0
                motor.kd = damping_kd
                motor.tau = 0.0
            self.command.crc = self.crc.Crc(self.command)
            self.publisher.Write(self.command)
            time.sleep(0.004)

    # -- 遥测辅助 -------------------------------------------------------------
    def udp_drop_delta(self) -> int | None:
        current = udp_rcvbuf_errors()
        if current is None or self.udp_rcvbuf_errors_start is None:
            return None
        return current - self.udp_rcvbuf_errors_start

    def _gc_callback(self, phase: str, info: dict) -> None:
        now = time.monotonic()
        if phase == "start":
            self.gc_start = now
        elif phase == "stop" and self.gc_start:
            self.gc_last_pause = now - self.gc_start
            self.gc_max_pause = max(self.gc_max_pause, self.gc_last_pause)
            self.gc_last_end = now
            self.gc_last_generation = int(info.get("generation", -1))
            self.gc_last_collected = int(info.get("collected", 0))
            self.gc_last_uncollectable = int(info.get("uncollectable", 0))

    @staticmethod
    def _quat_matrix(quat: np.ndarray) -> np.ndarray:
        return quat_matrix(quat)

    # -- 只读预检 -------------------------------------------------------------
    def preflight(self) -> None:
        samples = []
        callback_count_start = self.state_count
        self.state_max_interval = 0.0
        preflight_start = time.monotonic()
        deadline = time.monotonic() + self.args.preflight_time
        while time.monotonic() < deadline:
            q, dq, quat, gyro = self.read_state()
            state = self.low_state
            temperatures = np.asarray(
                [state.motor_state[i].temperature for i in range(12)], dtype=np.float32
            )
            foot_force = np.asarray(state.foot_force, dtype=np.float32)
            samples.append(
                (q, dq, quat, gyro, temperatures, foot_force, float(state.power_v), self.state_stamp)
            )
            time.sleep(0.02)

        q, dq, quat, gyro, temperatures, foot_force, voltage, _ = samples[-1]
        rotation = self._quat_matrix(quat)
        gravity_b = rotation.T @ np.array([0.0, 0.0, -1.0])
        tilt = float(np.arccos(np.clip(-gravity_b[2], -1.0, 1.0)))
        max_temperature = float(max(x[4].max() for x in samples))
        min_voltage = float(min(x[6] for x in samples))
        state_stamps = np.unique(np.asarray([x[7] for x in samples]))
        state_intervals = np.diff(state_stamps)
        callback_elapsed = time.monotonic() - preflight_start
        callback_rate = (self.state_count - callback_count_start) / callback_elapsed

        print(f"[preflight] battery min={min_voltage:.2f}V, motor temp max={max_temperature:.1f}C")
        print(f"[preflight] tilt={np.degrees(tilt):.1f}deg, q=[{q.min():+.2f},{q.max():+.2f}], "
              f"dq|max|={np.max(np.abs(dq)):.2f}rad/s")
        print(f"[preflight] gyro|max|={np.max(np.abs(gyro)):.2f}rad/s, foot_force={foot_force.round(1)}")
        print(
            f"[preflight] LowState callback rate={callback_rate:.1f}Hz, "
            f"max gap={self.state_max_interval:.6f}s"
        )
        warnings = []
        if min_voltage < self.args.min_voltage:
            warnings.append(
                f"battery voltage {min_voltage:.2f}V below {self.args.min_voltage:.2f}V"
            )
        if max_temperature > self.args.max_temperature:
            warnings.append(
                f"motor temperature {max_temperature:.1f}C above {self.args.max_temperature:.1f}C"
            )
        if tilt > self.args.preflight_tilt:
            warnings.append(
                f"robot tilt {np.degrees(tilt):.1f}deg exceeds preflight limit"
            )
        if np.max(np.abs(dq)) > self.args.preflight_joint_speed:
            warnings.append("robot is moving too fast for low-level takeover")
        if not np.all((q >= JOINT_LO_SDK - 0.1) & (q <= JOINT_HI_SDK + 0.1)):
            warnings.append("measured joint position is outside the audited Go2 range")
        if state_intervals.size and state_intervals.max() > self.args.state_timeout:
            warnings.append("state stream failed the preflight timing check")
        for warning in warnings:
            print(f"[WARNING] preflight: {warning}; continuing by configuration")
        print(f"[preflight] PASS with {len(warnings)} warning(s)")

    # -- 接管时序 -------------------------------------------------------------
    def release_sport_mode(self) -> None:
        sport = SportClient()
        sport.SetTimeout(5.0)
        sport.Init()
        switcher = MotionSwitcherClient()
        switcher.SetTimeout(5.0)
        switcher.Init()
        max_attempts = 6
        for attempt in range(1, max_attempts + 1):
            status, mode = switcher.CheckMode()
            if status != 0:
                raise RuntimeError(f"MotionSwitcher CheckMode failed: status={status}")
            print(f"[mode] {mode}")
            if not mode.get("name"):
                self.release_completed = True
                print("[mode] sport service released")
                return

            mode_name = mode.get("name")
            print(
                f"[mode] active service '{mode_name}'; requesting StandDown + "
                f"ReleaseMode ({attempt}/{max_attempts})"
            )
            sport.StandDown()
            time.sleep(2.5)
            code, _ = switcher.ReleaseMode()
            if code != 0:
                # 3104 是 RPC_ERR_CLIENT_API_TIMEOUT：释放服务会先拆掉它的 RPC 端点，
                # 回复可能到不了客户端，所以真正的结论要看随后的 CheckMode。
                if code == 3104:
                    print(
                        "[mode] ReleaseMode reply timed out (code=3104); "
                        "will verify with CheckMode"
                    )
                else:
                    raise RuntimeError(f"MotionSwitcher ReleaseMode failed: code={code}")
            time.sleep(1.0)

        status, mode = switcher.CheckMode()
        if status == 0 and not mode.get("name"):
            self.release_completed = True
            print("[mode] sport service released")
            return
        raise RuntimeError(
            f"sport service remained active after {max_attempts} release attempts: "
            f"status={status}, mode={mode}"
        )

    def wait_for_fresh_state(
        self, context: str = "mode release"
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """等一帧"控制切换之后收到"的 LowState。

        LowState 短暂断流不能自动变成停机：保持最后一次安全指令，并按间隔重复提示。
        """
        previous_stamp = self.state_stamp
        warning_deadline = time.monotonic() + self.args.state_wait
        print(f"[state] waiting for fresh rt/lowstate after {context}")
        while True:
            if (
                self.low_state is not None
                and self.state_stamp > previous_stamp
                and time.monotonic() - self.state_stamp <= self.args.state_timeout
            ):
                print("[state] fresh rt/lowstate received")
                return self.read_state()
            if time.monotonic() >= warning_deadline:
                age = time.monotonic() - self.state_stamp if self.state_stamp else float("inf")
                print(
                    f"[WARNING] still waiting for rt/lowstate after {context}: "
                    f"last sample age={age:.3f}s; holding the last safe command"
                )
                warning_deadline = time.monotonic() + self.args.state_wait
            time.sleep(0.02)

    def damped_descent(self, duration: float) -> None:
        """关闭位置控制、保留速度阻尼，让机器人缓慢下降。"""
        self.motor_frame_sdk = None
        q_sdk, _, _, _ = self.wait_for_fresh_state("damped descent")
        self.q_target_sdk = q_sdk.copy()
        self.kp_sdk[:] = 0.0
        self.kd_sdk[:] = self.args.damp_kd
        self.command_kp_scale = 1.0
        print(
            f"[damping] Kp=0, Kd={self.args.damp_kd:.1f} for "
            f"{duration:.1f}s; position control disabled"
        )
        deadline = time.monotonic() + duration
        next_report = time.monotonic()
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now >= next_report:
                age = now - self.state_stamp if self.state_stamp else float("inf")
                max_dq = float("nan")
                try:
                    max_dq = float(np.max(np.abs(self.read_state()[1])))
                except RuntimeError:
                    pass
                print(f"[damping] state_age={age:.4f}s dq|max|={max_dq:.2f}rad/s")
                next_report += 1.0
            time.sleep(0.01)

    def _safe_target(self, requested_sdk: np.ndarray) -> np.ndarray:
        return np.clip(requested_sdk, JOINT_LO_SDK, JOINT_HI_SDK).astype(np.float32)

    def interpolate(
        self,
        goal_sdk: np.ndarray,
        duration: float,
        kp: float,
        kd: float,
    ) -> None:
        start_sdk = self.wait_for_fresh_state("interpolation start")[0]
        self.kp_sdk[:] = kp
        self.kd_sdk[:] = kd
        steps = max(1, round(duration / self.dt))
        self.state_max_interval = 0.0
        self.publish_max_interval = 0.0
        self.publish_max_duration = 0.0
        self.gc_max_pause = 0.0
        state_count_start = self.state_count
        interpolation_start = time.monotonic()
        step = 0
        gap_start = None
        gap_count = 0
        while step <= steps:
            now = time.monotonic()
            age = now - self.state_stamp if self.state_stamp else float("inf")
            if age > self.args.state_timeout:
                if gap_start is None:
                    gap_start = now
                    gap_count += 1
                    print(
                        f"[WARNING] stand LowState gap#{gap_count}: "
                        f"step={step}/{steps}, age={age:.3f}s; "
                        "holding the last safe target"
                    )
                time.sleep(0.002)
                continue

            if gap_start is not None:
                print(
                    f"[state] stand LowState gap#{gap_count} recovered: "
                    f"duration={now - gap_start:.3f}s, resuming at step={step}/{steps}"
                )
                gap_start = None
            try:
                self.read_state()
            except RuntimeError as exc:
                if "rt/lowstate is stale" in str(exc):
                    if gap_start is None:
                        gap_start = time.monotonic()
                        gap_count += 1
                        print(
                            f"[WARNING] stand LowState gap#{gap_count}: "
                            f"step={step}/{steps}; holding the last safe target"
                        )
                    time.sleep(0.002)
                    continue
                elapsed = time.monotonic() - interpolation_start
                callback_rate = (self.state_count - state_count_start) / max(elapsed, 1.0e-9)
                raise RuntimeError(
                    f"stand interpolation state failure at step={step}/{steps}, "
                    f"elapsed={elapsed:.3f}s, gain_scale={self.command_kp_scale:.3f}, "
                    f"callback_rate={callback_rate:.1f}Hz, "
                    f"max_callback_gap={self.state_max_interval:.6f}s, "
                    f"max_publish_gap={self.publish_max_interval:.6f}s, "
                    f"max_publish_duration={self.publish_max_duration:.6f}s, "
                    f"max_gc_pause={self.gc_max_pause:.6f}s, "
                    f"udp_rcvbuf_errors_delta={self.udp_drop_delta()}: {exc}"
                ) from exc
            alpha = step / steps
            alpha = alpha * alpha * (3.0 - 2.0 * alpha)
            requested = (1.0 - alpha) * start_sdk + alpha * goal_sdk
            self.q_target_sdk = self._safe_target(requested)
            self.command_kp_scale = 1.0
            if step % max(1, round(0.5 / self.dt)) == 0:
                elapsed = time.monotonic() - interpolation_start
                callback_rate = (self.state_count - state_count_start) / max(elapsed, 1.0e-9)
                print(
                    f"[stand] t={elapsed:.2f}s gain={self.command_kp_scale:.2f} "
                    f"LowState={callback_rate:.1f}Hz state_gap={self.state_max_interval:.4f}s "
                    f"publish_gap={self.publish_max_interval:.4f}s "
                    f"publish_write={self.publish_max_duration:.4f}s "
                    f"gc_pause={self.gc_max_pause:.4f}s"
                )
            step += 1
            time.sleep(self.dt)

    def run_real(self) -> None:
        """完整的接管时序：只读预检 → 人工确认 → 脱服务 → 站立 → RL → 阻尼收尾 → 落盘。"""
        self.initialize()
        self.preflight()
        if not self.args.execute:
            print("[read-only] preflight complete; no LowCmd was published")
            return

        print("\nPhysical commissioning checklist:")
        print("  - robot is supported by a harness or rigid test frame")
        print("  - test area is clear and a second operator holds the emergency stop")
        print("  - wired interface and target robot have been verified")
        typed = input(f"Type {CONFIRMATION} to release sport mode and send LowCmd: ").strip()
        if typed != CONFIRMATION:
            raise RuntimeError("operator confirmation did not match; aborting without commands")

        rows = self.make_log_buffer()
        thread_started = False
        normal_completion = False
        try:
            self.release_sport_mode()
            q_now = self.wait_for_fresh_state()[0]
            self.q_target_sdk = q_now.copy()
            self.thread = getattr(self, '_make_publish_thread', RecurrentThread)(
                interval=1.0 / self.args.lowcmd_rate,
                target=self._publish,
                name="go2_real_lowcmd",
            )
            self.publish_enabled = True
            self.thread.Start()
            thread_started = True

            # 起发布线程可能短暂拖慢 Python 侧 DDS 回调：先用零增益预热一小段，
            # 然后重新同步到"那之后收到"的样本再开始插值。
            print("[state] warming up LowCmd publisher for 0.25s at zero gain")
            time.sleep(0.25)
            q_now = self.wait_for_fresh_state("LowCmd publisher startup")[0]
            self.q_target_sdk = q_now.copy()

            if self.args.prestand_damp_time > 0.0:
                print("[startup] entering damping mode before stand interpolation")
                self.damped_descent(self.args.prestand_damp_time)
                # 阻尼下降之后再取一次姿态，从"已经稳定"的位置开始插值，
                # 而不是从阻尼前捕获的那个姿态开始。
                q_now = self.wait_for_fresh_state("pre-stand damping")[0]
                self.q_target_sdk = q_now.copy()

            print(
                f"[startup] measured pose -> official stand: "
                f"{self.args.stand_time:.1f}s"
            )
            self.interpolate(
                GO2_OFFICIAL_STAND_Q_SDK, self.args.stand_time,
                self.real_kp_sdk, self.real_kd_sdk,
            )
            if self.args.official_stand_hold_time > 0.0:
                print(
                    f"[hold] official stand for "
                    f"{self.args.official_stand_hold_time:.1f}s"
                )
                time.sleep(self.args.official_stand_hold_time)
            print(
                f"[startup] official stand -> reference frame 0: "
                f"{self.args.track_start_time:.1f}s"
            )
            self.interpolate(
                self.reference_start_sdk(), self.args.track_start_time,
                self.real_kp_sdk, self.real_kd_sdk,
            )
            print(f"[hold] reference frame 0 for {self.args.hold_time:.1f}s")
            time.sleep(self.args.hold_time)
            self.run_realtime_rollout(rows)
            normal_completion = True
        except KeyboardInterrupt:
            print("[stop] Ctrl+C")
        except Exception as exc:
            print(f"[ABORT] {exc}")
        finally:
            if thread_started and normal_completion:
                print("[exit] switching to damping mode for descent")
                try:
                    self.damped_descent(self.args.damp_time)
                except Exception as exc:
                    print(f"[exit] damped descent failed: {exc}")
            if thread_started:
                self.publish_enabled = False
                self.damp()
            self.write_log(rows)
            print("[done] LowCmd stopped in damping mode")
