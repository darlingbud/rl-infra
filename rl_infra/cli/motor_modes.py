"""Motor-mode utility: hold damping, then switch the joints to zero torque.

It reuses the physical commissioning controller (`OnnxReal`) so the LowCmd path,
CRC, watchdog, limits and sport-mode release are the tested ones, then replaces the
stand/RL sequence with two motor modes:

  1. **damping**  Kp=0, Kd=--damp-kd (the servo only resists velocity) for --damp-seconds
  2. **limp**     Kp=0, Kd=0 (zero torque) until Ctrl+C or --limp-seconds

The sport service is released first, and neither mode holds the robot up, so the
robot settles onto the ground: keep the area clear and the e-stop with a second
operator. Zero torque is only maintained while LowCmd keeps arriving; stopping the
stream (this tool's exit, or a crash) hands the motors back to the robot's own
safety behaviour, which is damping. The exit path therefore sends a damping burst
before it stops publishing, matching the other real entries.

Usage:
    scripts/motor_modes.sh <export-or-runtime> --iface enp12s0 --execute
    scripts/motor_modes.sh <export-or-runtime> --iface enp12s0 --dry-run
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from rl_infra.cli.onnx_real import OnnxReal
from rl_infra.cli.sdk_validate import STAND_PD

CONFIRMATION = "MOVE"


class MotorModes(OnnxReal):
    """Physical commissioning controller with the RL sequence replaced by motor modes."""

    def write_log(self, rows):
        # Motor modes produce no RL rows; keep the metrics CSV unused.
        if rows:
            print(f"[log] suppressed {len(rows)} rows (motor-mode entry)")

    def _start_publisher(self):
        """Same takeover the legacy run_real performs, minus the reference work."""
        from unitree_sdk2py.utils.thread import RecurrentThread

        self.release_sport_mode()
        q_now = self.wait_for_fresh_state()[0]
        self.q_target_sdk = q_now.copy()
        factory = getattr(self, "_make_publish_thread", RecurrentThread)
        self.thread = factory(interval=1.0 / self.args.lowcmd_rate, target=self._publish,
                              name="go2_real_lowcmd")
        self.publish_enabled = True
        self.thread.Start()
        # The first DDS writes can delay callbacks: re-sync on a sample received
        # after that transient before touching the gains.
        print("[state] warming up LowCmd publisher for 0.25s at zero gain")
        time.sleep(0.25)
        self.q_target_sdk = self.wait_for_fresh_state("LowCmd publisher startup")[0].copy()

    def _set_mode(self, kp: float, kd: float):
        self.kp_sdk[:] = kp
        self.kd_sdk[:] = kd
        self.command_kp_scale = 1.0

    def _hold(self, seconds: float, label: str):
        """Keep publishing the current mode; 0 means until Ctrl+C."""
        deadline = time.monotonic() + seconds if seconds > 0 else None
        stale_reported = False
        while deadline is None or time.monotonic() < deadline:
            time.sleep(0.05)
            age = time.monotonic() - self.state_stamp
            if age > 1.0 and not stale_reported:
                print(f"[{label}] LowState stale for {age:.2f}s")
                stale_reported = True
            elif age <= 1.0:
                stale_reported = False

    def run_real(self):
        self.initialize()
        self.preflight()
        if not self.args.execute:
            print("[read-only] preflight complete; no LowCmd was published")
            return

        print("\nMotor-mode checklist:")
        print("  - the robot may sit or lie down here; nothing holds it up in either mode")
        print("  - test area is clear and a second operator holds the emergency stop")
        print("  - wired interface and target robot have been verified")
        typed = input(f"Type {CONFIRMATION} to release sport mode and send LowCmd: ").strip()
        if typed != CONFIRMATION:
            raise RuntimeError("operator confirmation did not match; aborting without commands")

        started = False
        try:
            self._start_publisher()
            started = True

            print(f"[mode] damping for {self.args.damp_seconds:.1f}s "
                  f"(Kp=0, Kd={self.args.damp_kd:g})")
            self.damped_descent(self.args.damp_seconds)

            print("[mode] limp: zero torque (Kp=0, Kd=0); "
                  + (f"{self.args.limp_seconds:.1f}s" if self.args.limp_seconds > 0
                     else "until Ctrl+C"))
            self._set_mode(0.0, 0.0)
            self._hold(self.args.limp_seconds, "limp")
        except KeyboardInterrupt:
            print("[stop] Ctrl+C")
        except Exception as exc:  # noqa: BLE001 - report, then leave the motors safe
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
            print("[done] LowCmd stopped (the robot holds no torque of its own now)")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runtime", type=Path, help="same input as onnxreal.sh (export dir or runtime.json)")
    p.add_argument("--iface", required=True, help="host NIC wired to the robot, e.g. enp12s0")
    p.add_argument("--execute", action="store_true",
                   help="actually command the motors (needs the typed MOVE confirmation)")
    p.add_argument("--dry-run", action="store_true",
                   help="offline: print the plan only, no DDS and no LowCmd")
    p.add_argument("--damp-seconds", type=float, default=5.0,
                   help="how long to hold damping before switching to zero torque")
    p.add_argument("--limp-seconds", type=float, default=0.0,
                   help="zero torque duration; 0 (default) keeps it until Ctrl+C")
    # Same defaults as the physical commissioning entry, so the shared controller
    # code sees exactly the arguments it was tested with.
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
    for name, value in vars(a).items():
        if name in ('damp_seconds', 'limp_seconds'):
            continue
        if isinstance(value, float) and (not np.isfinite(value) or value <= 0):
            p.error(f'{name} must be finite and positive')
    if not np.isfinite(a.damp_seconds) or a.damp_seconds <= 0:
        p.error('damp-seconds must be finite and positive')
    if not np.isfinite(a.limp_seconds) or a.limp_seconds < 0:
        p.error('limp-seconds must be finite and >= 0')
    if a.execute and a.dry_run:
        p.error('--execute cannot be combined with --dry-run')
    return a


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        print("[dry-run] 离线：不初始化 DDS，不下发 LowCmd")
        print(f"[dry-run] 计划：释放运动服务（需输入 {CONFIRMATION}）→ "
              f"阻尼 Kp=0/Kd={args.damp_kd:g} 保持 {args.damp_seconds:g}s → "
              f"无力 Kp=0/Kd=0 "
              + (f"保持 {args.limp_seconds:g}s" if args.limp_seconds > 0 else "直到 Ctrl+C")
              + " → 退出时先做一次阻尼再停止下发")
        print("[dry-run] 注意：两个模式都不支撑机身，机器人会落到地面上")
        return 0
    args.domain_id = 0
    if args.iface == "lo":
        print("[motor-modes] lo 是环回接口：本入口面向实机；仿真自检请用 monitor_joints / collect_sdk")
        return 2
    # The shared controller expects an already initialized channel factory: the CLI
    # entry owns that call, exactly as the physical commissioning entry does.
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(args.domain_id, args.iface)
    args.log = Path("/dev/null")  # unused by this entry; write_log is suppressed
    controller = MotorModes(args)
    controller.run_real()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
