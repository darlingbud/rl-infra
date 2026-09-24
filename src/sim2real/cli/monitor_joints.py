"""Live, read-only Go2 joint monitor: `rt/lowstate` -> an auto-refreshing web page.

Subscribes to `rt/lowstate` (and `rt/sportmodestate` when the robot publishes it) and
serves a small page that polls a JSON endpoint, so a browser window shows joint state,
foot forces and IMU attitude as they change. **Read-only**: it never publishes LowCmd
and never talks to the sport service, so it can run beside any other controller --
including the isolated MuJoCo simulation on lo / domain 77.

The panel also reports the observables a static-hold zero calibration needs (roll/pitch
median, per-foot load share, sport body height), because a joint-level PD equilibrium
cannot see the encoder zero by itself.

Usage:
    PYTHONPATH=src python -m sim2real.cli.monitor_joints --iface enp12s0
    scripts/monitor.sh --iface enp12s0 --port 8848
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Joint order used by the SDK streams (see sdk_validate.SDK_NAMES).
JOINT_NAMES = [f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL")
               for part in ("hip", "thigh", "calf")]
FOOT_NAMES = ("FR_foot", "FL_foot", "RR_foot", "RL_foot")
MOTOR_COUNT = 12
# The joint angle comes from a motor-side, single-turn absolute encoder through a
# reducer, so the turn count cannot be recovered from the reading alone. Losing one
# turn shifts the joint by 360/ratio -- about 56.87 deg at 1:6.33 -- instead of the
# few degrees an assembly zero error produces.
MOTOR_TURN_DEG = 360.0 / 6.33
MOTOR_TURN_TOLERANCE_DEG = 12.0


def joint_turn_errors(q_deg, names=JOINT_NAMES):
    """Legs sitting a whole motor revolution away from the other legs of their type.

    Only meaningful for a roughly symmetric posture (standing, parked): a stepping
    robot has genuinely different thigh angles between legs and can false-positive.
    """
    flagged = {}
    for part in ("hip", "thigh", "calf"):
        index = [i for i, n in enumerate(names) if n.endswith(part)]
        ordered = sorted(float(q_deg[i]) for i in index)
        mid = len(ordered) // 2
        median = ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])
        for i in index:
            delta = float(q_deg[i]) - median
            turns = int(round(delta / MOTOR_TURN_DEG))
            if turns == 0:
                continue
            residual = delta - turns * MOTOR_TURN_DEG
            if abs(residual) <= MOTOR_TURN_TOLERANCE_DEG:
                flagged[names[i]] = {
                    "delta_deg": round(delta, 2),
                    "turns": turns,
                    "residual_deg": round(residual, 2),
                    "turn_deg": round(MOTOR_TURN_DEG, 3),
                }
    return flagged


def _round(values, digits=4):
    return [None if v is None else round(float(v), digits) for v in values]


class Monitor:
    """Latest sample plus a short rolling window of recent samples."""

    def __init__(self, window_s: float):
        self.window_s = float(window_s)
        self.lock = threading.Lock()
        self.window = deque()
        self.latest = None
        self.sport = None
        self.samples = 0
        self.max_gap = 0.0
        self.last_stamp = None
        self.first_stamp = None
        self.started = time.monotonic()
        self.handler_errors = 0
        self.last_error = None
        # DDS readers must be held for the lifetime of the process: dropping the
        # subscriber while its reader thread still calls back segfaults CycloneDDS.
        self.subscribers = None

    def low_handler(self, msg):
        """Copy one LowState into the window. Guarded: one bad sample must never
        take the monitor down, and the failure has to stay visible on the page."""
        try:
            stamp = time.monotonic()
            motors = msg.motor_state
            imu = msg.imu_state
            sample = {
                "stamp": stamp,
                "tick": int(msg.tick),
                "q": [float(motors[i].q) for i in range(MOTOR_COUNT)],
                "dq": [float(motors[i].dq) for i in range(MOTOR_COUNT)],
                "tau": [float(motors[i].tau_est) for i in range(MOTOR_COUNT)],
                "temperature": [int(motors[i].temperature) for i in range(MOTOR_COUNT)],
                "lost": [int(motors[i].lost) for i in range(MOTOR_COUNT)],
                "foot_force": [int(v) for v in msg.foot_force],
                "foot_force_est": [int(v) for v in msg.foot_force_est],
                "quat": [float(v) for v in imu.quaternion],
                "gyro": [float(v) for v in imu.gyroscope],
                "accel": [float(v) for v in imu.accelerometer],
                "rpy": [float(v) for v in imu.rpy],
                "power_v": float(msg.power_v),
                "power_a": float(msg.power_a),
            }
        except Exception as exc:  # noqa: BLE001 - never let the reader thread die
            with self.lock:
                self.handler_errors += 1
                self.last_error = f"lowstate: {type(exc).__name__}: {exc}"
            return
        with self.lock:
            if self.last_stamp is not None:
                gap = stamp - self.last_stamp
                self.max_gap = max(self.max_gap, gap)
            else:
                self.first_stamp = stamp
            self.last_stamp = stamp
            self.samples += 1
            self.window.append(sample)
            self.latest = sample
            cutoff = stamp - self.window_s
            while self.window and self.window[0]["stamp"] < cutoff:
                self.window.popleft()

    def sport_handler(self, msg):
        try:
            entry = {
                "stamp": time.monotonic(),
                "mode": int(msg.mode),
                "progress": float(msg.progress),
                "gait_type": int(msg.gait_type),
                "body_height": float(msg.body_height),
                "yaw_speed": float(msg.yaw_speed),
                "foot_force": [int(v) for v in msg.foot_force],
            }
        except Exception as exc:  # noqa: BLE001
            with self.lock:
                self.handler_errors += 1
                self.last_error = f"sportmodestate: {type(exc).__name__}: {exc}"
            return
        with self.lock:
            self.sport = entry

    # ------------------------------------------------------------------ payload

    def state(self, refresh_ms: int):
        now = time.monotonic()
        with self.lock:
            latest = self.latest
            window = list(self.window)
            sport = self.sport
            samples, max_gap = self.samples, self.max_gap
            first, last = self.first_stamp, self.last_stamp
            handler_errors, last_error = self.handler_errors, self.last_error
        payload = {
            "handler_errors": handler_errors,
            "last_error": last_error,
            "server_time": now,
            "uptime_s": round(now - self.started, 3),
            "refresh_ms": refresh_ms,
            "joint_names": JOINT_NAMES,
            "foot_names": list(FOOT_NAMES),
            "samples": samples,
            "window_samples": len(window),
            "window_s": self.window_s,
            "max_gap_s": round(max_gap, 5),
            "rate_hz": round((samples - 1) / (last - first), 1) if samples > 1 and last and first and last > first else None,
            "age_s": round(now - last, 4) if last else None,
            "has_lowstate": latest is not None,
        }
        if latest is None:
            return payload

        payload.update({
            "tick": latest["tick"],
            "q": _round(latest["q"]),
            "q_deg": _round([v * 57.29577951308232 for v in latest["q"]], 3),
            "turn_errors": joint_turn_errors([v * 57.29577951308232 for v in latest["q"]]),
            "dq": _round(latest["dq"]),
            "tau": _round(latest["tau"], 3),
            "temperature": latest["temperature"],
            "lost": latest["lost"],
            "power_v": round(latest["power_v"], 2),
            "power_a": round(latest["power_a"], 2),
            "imu_rpy_deg": _round([v * 57.29577951308232 for v in latest["rpy"]], 3),
            "imu_gyro": _round(latest["gyro"]),
            "imu_accel": _round(latest["accel"]),
            "imu_accel_norm": round(sum(v * v for v in latest["accel"]) ** 0.5, 3),
            "foot_force_now": latest["foot_force"],
            "foot_force_total_now": sum(latest["foot_force"]),
        })

        # Rolling window: the session observables a zero calibration is judged by.
        if window:
            q_med = [round(sorted(s["q"][i] for s in window)[len(window) // 2], 4) for i in range(MOTOR_COUNT)]
            dq_med = [round(sorted(abs(s["dq"][i]) for s in window)[len(window) // 2], 4) for i in range(MOTOR_COUNT)]
            foot_med = [float(sorted(s["foot_force"][i] for s in window)[len(window) // 2]) for i in range(4)]
            roll = sorted(s["rpy"][0] for s in window)[len(window) // 2] * 57.29577951308232
            pitch = sorted(s["rpy"][1] for s in window)[len(window) // 2] * 57.29577951308232
            total = sum(foot_med)
            payload.update({
                "window_q_median": q_med,
                "window_dq_median_abs": dq_med,
                "window_foot_median": _round(foot_med, 1),
                "window_foot_total_median": round(total, 1),
                "window_roll_deg": round(roll, 2),
                "window_pitch_deg": round(pitch, 2),
                "window_foot_share": _round([v / total if total else 0.0 for v in foot_med], 3),
                "window_lightest_foot": FOOT_NAMES[min(range(4), key=lambda i: foot_med[i])] if total else None,
                "window_gyro_max": round(max(sum(v * v for v in s["gyro"]) ** 0.5 for s in window), 3),
            })
        if sport is not None:
            payload["sport"] = {
                "age_s": round(now - sport["stamp"], 3),
                "mode": sport["mode"],
                "gait_type": sport["gait_type"],
                "progress": round(sport["progress"], 3),
                "body_height": round(sport["body_height"], 4),
                "yaw_speed": round(sport["yaw_speed"], 3),
                "foot_force": sport["foot_force"],
            }
        return payload


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Go2 关节监视（只读）</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; padding: 16px 20px 40px; background: #14161a; color: #e6e8eb;
         font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  h1 { font-size: 15px; margin: 0 0 4px; font-weight: 600; }
  .sub { color: #8b93a1; margin-bottom: 14px; }
  .bad { color: #ff6b6b; }
  .warn { color: #ffc857; }
  .ok { color: #5dd39e; }
  section { margin-bottom: 18px; }
  h2 { font-size: 12px; letter-spacing: .08em; text-transform: uppercase;
       color: #8b93a1; margin: 0 0 8px; font-weight: 600; }
  table { border-collapse: collapse; width: 100%; max-width: 1000px; }
  th, td { text-align: right; padding: 3px 10px 3px 0; border-bottom: 1px solid #24272d; }
  th { color: #8b93a1; font-weight: 500; text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  /* value cells: fixed width so digits do not jitter between refreshes */
  td.num { font-variant-numeric: tabular-nums; min-width: 84px; }
  .cards { display: flex; flex-wrap: wrap; gap: 10px 26px; max-width: 1000px; }
  .card { min-width: 150px; }
  .card .k { color: #8b93a1; font-size: 11px; letter-spacing: .04em; }
  .card .v { font-size: 15px; font-variant-numeric: tabular-nums; }
  footer { color: #6d7480; margin-top: 22px; }
</style>
</head>
<body>
<h1>Go2 关节监视 <span class="ok">只读</span></h1>
<div class="sub">订阅 rt/lowstate（+ rt/sportmodestate）；<b>不发布 LowCmd</b>，不请求任何运动服务。
  下方数值每 <span id="refresh"></span> ms 自刷新一次。</div>

<section>
  <h2>状态</h2>
  <div class="cards">
    <div class="card"><div class="k">LOWSTATE</div><div class="v" id="s_link">-</div></div>
    <div class="card"><div class="k">刷新延迟 age (s)</div><div class="v" id="s_age">-</div></div>
    <div class="card"><div class="k">采样率 (Hz)</div><div class="v" id="s_rate">-</div></div>
    <div class="card"><div class="k">最大间隔 (s)</div><div class="v" id="s_gap">-</div></div>
    <div class="card"><div class="k">电压 (V)</div><div class="v" id="s_volt">-</div></div>
    <div class="card"><div class="k">tick</div><div class="v" id="s_tick">-</div></div>
  </div>
  <div id="s_turn" style="margin-top:10px"></div>
</section>

<section>
  <h2>关节</h2>
  <table>
    <thead><tr><th>关节</th><th>q (rad)</th><th>q (deg)</th><th>dq (rad/s)</th><th>tau (N·m)</th>
      <th>温度 (℃)</th><th>掉线</th><th>窗口 q 中位 (rad)</th><th>窗口 |dq| 中位</th></tr></thead>
    <tbody id="joints"></tbody>
  </table>
</section>

<section>
  <h2>足端与姿态（零位校准的观测量）</h2>
  <div class="cards">
    <div class="card"><div class="k">足力 即时 (N)</div><div class="v" id="s_ff_now">-</div></div>
    <div class="card"><div class="k">足力 合计 即时 (N)</div><div class="v" id="s_ff_total">-</div></div>
    <div class="card"><div class="k">足力 窗口中位 (N)</div><div class="v" id="s_ff_med">-</div></div>
    <div class="card"><div class="k">足力 合计 中位 (N)</div><div class="v" id="s_ff_med_total">-</div></div>
    <div class="card"><div class="k">轻载足</div><div class="v" id="s_ff_light">-</div></div>
    <div class="card"><div class="k">roll / pitch 中位 (deg)</div><div class="v" id="s_rp">-</div></div>
    <div class="card"><div class="k">|accel| (m/s²)</div><div class="v" id="s_acc">-</div></div>
    <div class="card"><div class="k">|gyro| max (rad/s)</div><div class="v" id="s_gyro">-</div></div>
  </div>
</section>

<section>
  <h2>运动服务（未释放时才有效）</h2>
  <div class="cards">
    <div class="card"><div class="k">sport age (s)</div><div class="v" id="s_sp_age">-</div></div>
    <div class="card"><div class="k">mode</div><div class="v" id="s_sp_mode">-</div></div>
    <div class="card"><div class="k">gait_type</div><div class="v" id="s_sp_gait">-</div></div>
    <div class="card"><div class="k">body_height (m)</div><div class="v" id="s_sp_h">-</div></div>
    <div class="card"><div class="k">progress</div><div class="v" id="s_sp_prog">-</div></div>
  </div>
</section>

<footer>
  <div>关节顺序 = SDK 顺序：FR/FL/RR/RL × hip/thigh/calf</div>
  <div id="s_error"></div>
</footer>

<script>
const REFRESH_MS = __REFRESH_MS__;
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 3) => (v === null || v === undefined) ? '-' : Number(v).toFixed(d);
const list = (v, d = 3) => (v || []).map(x => fmt(x, d)).join('  ');

function render(d) {
  $('refresh').textContent = d.refresh_ms;
  const live = d.has_lowstate && d.age_s !== null && d.age_s < 0.5;
  const link = $('s_link');
  link.textContent = d.has_lowstate ? (d.age_s < 0.5 ? '正常' : '数据陈旧') : '等待数据';
  link.className = 'v ' + (live ? 'ok' : (d.has_lowstate ? 'warn' : 'bad'));
  $('s_age').textContent = fmt(d.age_s, 4);
  $('s_rate').textContent = fmt(d.rate_hz, 1);
  $('s_gap').textContent = fmt(d.max_gap_s, 5);
  $('s_volt').textContent = fmt(d.power_v, 2);
  $('s_tick').textContent = d.tick ?? '-';

  const turns = d.turn_errors || {};
  const keys = Object.keys(turns);
  const box = $('s_turn');
  if (keys.length) {
    box.className = 'bad';
    box.textContent = '疑似丢圈（整圈 ' + (keys.length ? turns[keys[0]].turn_deg : 56.87) + '°）: '
      + keys.map(k => k + ' ' + (turns[k].turns > 0 ? '+' : '') + turns[k].turns + ' 圈'
        + '（Δ' + fmt(turns[k].delta_deg, 2) + '°，残差 ' + fmt(turns[k].residual_deg, 2) + '°）').join('；');
  } else {
    box.className = 'ok';
    box.textContent = '整圈一致性: 正常（同类关节四腿之间无整圈偏差）';
  }

  const names = d.joint_names || [];
  const rows = names.map((n, i) => {
    const lost = (d.lost || [])[i];
    return '<tr><td>' + n + '</td>'
      + '<td class="num">' + fmt((d.q || [])[i], 4) + '</td>'
      + '<td class="num">' + fmt((d.q_deg || [])[i], 3) + '</td>'
      + '<td class="num">' + fmt((d.dq || [])[i], 4) + '</td>'
      + '<td class="num">' + fmt((d.tau || [])[i], 3) + '</td>'
      + '<td class="num">' + ((d.temperature || [])[i] ?? '-') + '</td>'
      + '<td class="num ' + (lost ? 'bad' : '') + '">' + (lost ?? '-') + '</td>'
      + '<td class="num">' + fmt((d.window_q_median || [])[i], 4) + '</td>'
      + '<td class="num">' + fmt((d.window_dq_median_abs || [])[i], 4) + '</td></tr>';
  }).join('');
  $('joints').innerHTML = rows;

  $('s_ff_now').textContent = list(d.foot_force_now, 0);
  $('s_ff_total').textContent = d.foot_force_total_now ?? '-';
  $('s_ff_med').textContent = list(d.window_foot_median, 1);
  $('s_ff_med_total').textContent = fmt(d.window_foot_total_median, 1);
  const light = $('s_ff_light');
  const shares = d.window_foot_share || [];
  const minShare = shares.length ? Math.min(...shares) : null;
  light.textContent = d.window_lightest_foot ? (d.window_lightest_foot + '  ' + fmt(minShare, 3)) : '-';
  light.className = 'v ' + (minShare !== null && minShare < 0.15 ? 'warn' : '');
  $('s_rp').textContent = fmt(d.window_roll_deg, 2) + ' / ' + fmt(d.window_pitch_deg, 2);
  $('s_acc').textContent = fmt(d.imu_accel_norm, 3);
  $('s_gyro').textContent = fmt(d.window_gyro_max, 3);

  const sp = d.sport;
  $('s_sp_age').textContent = sp ? fmt(sp.age_s, 3) : '-';
  $('s_sp_mode').textContent = sp ? sp.mode : '-';
  $('s_sp_gait').textContent = sp ? sp.gait_type : '-';
  $('s_sp_h').textContent = sp ? fmt(sp.body_height, 4) : '-';
  $('s_sp_prog').textContent = sp ? fmt(sp.progress, 3) : '-';
  $('s_error').textContent = '';
}

async function tick() {
  try {
    const response = await fetch('/state', { cache: 'no-store' });
    if (!response.ok) throw new Error('HTTP ' + response.status);
    render(await response.json());
  } catch (err) {
    $('s_link').textContent = '服务中断';
    $('s_link').className = 'v bad';
    $('s_error').textContent = String(err);
  }
}
tick();
setInterval(tick, REFRESH_MS);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    monitor: Monitor = None  # set in main()
    refresh_ms = 200

    def log_message(self, *args):  # keep the console for the sample stream only
        return

    def _send(self, body: bytes, content_type: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            page = PAGE.replace("__REFRESH_MS__", str(self.refresh_ms))
            self._send(page.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/state":
            payload = self.monitor.state(self.refresh_ms)
            self._send(json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
        elif path == "/healthz":
            self._send(b"ok\n", "text/plain; charset=utf-8")
        else:
            self._send(b"not found\n", "text/plain; charset=utf-8", 404)


def interface_report(iface: str):
    """Human-readable interface checklist, so a DDS init failure is diagnosable."""
    lines = []
    try:
        with open(f"/sys/class/net/{iface}/operstate") as stream:
            lines.append(f"  operstate      : {stream.read().strip()}")
        with open(f"/sys/class/net/{iface}/carrier") as stream:
            lines.append(f"  carrier        : {stream.read().strip()}  (1 = 网线已连通)")
    except OSError:
        lines.append(f"  {iface}: /sys/class/net 下不存在该网卡")
    return "\n".join(lines)


def load_dds(iface: str, domain: int, monitor: Monitor):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_
    ChannelFactoryInitialize(domain, iface)
    low = ChannelSubscriber("rt/lowstate", LowState_)
    low.Init(monitor.low_handler)
    sport = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    sport.Init(monitor.sport_handler)
    return low, sport


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iface", required=True,
                        help="DDS network interface: the host NIC wired to the robot "
                             "(e.g. enp12s0), or lo for the isolated MuJoCo simulation")
    parser.add_argument("--domain-id", type=int, default=0,
                        help="DDS domain id (the simulation uses 77 with --iface lo)")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind address")
    parser.add_argument("--port", type=int, default=8848, help="HTTP port")
    parser.add_argument("--hz", type=float, default=5.0, help="page refresh rate")
    parser.add_argument("--window", type=float, default=5.0,
                        help="rolling window (s) for the median metrics")
    parser.add_argument("--dry-run", action="store_true",
                        help="serve the page without touching DDS")
    args = parser.parse_args(argv)
    if args.hz <= 0 or not args.hz < 1e9:
        parser.error("--hz must be a positive finite number")
    if args.window <= 0:
        parser.error("--window must be positive")
    if not 0 < args.port < 65536:
        parser.error("--port must be in 1..65535")
    return args


def main(argv=None):
    args = parse_args(argv)
    monitor = Monitor(args.window)
    Handler.monitor = monitor
    Handler.refresh_ms = max(50, int(round(1000.0 / args.hz)))

    print("[monitor] 只读监视：订阅 rt/lowstate（+ rt/sportmodestate），不发布 LowCmd，不请求运动服务")
    if args.dry_run:
        print("[monitor] --dry-run：跳过 DDS 初始化，页面只显示“等待数据”")
    else:
        print(f"[monitor] DDS iface={args.iface} domain={args.domain_id}")
        try:
            # Hold the subscribers on the monitor: dropping them lets CycloneDDS
            # tear the reader down under its own callback thread (segfault).
            monitor.subscribers = load_dds(args.iface, args.domain_id, monitor)
        except Exception as exc:  # noqa: BLE001 - the checklist below is the point
            print(f"[monitor] DDS 初始化失败: {exc}")
            print("[monitor] 网卡自检：")
            print(interface_report(args.iface))
            print("[monitor] 常见修法：sudo ip link set <iface> up && "
                  "sudo ip addr add 192.168.123.100/24 dev <iface>（机器人网段 192.168.123.x）")
            return 1
        print("[monitor] 等待 rt/lowstate ...（机器人未上电/网线未连通时此处会一直等）")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host if args.host != '0.0.0.0' else '127.0.0.1'}:{args.port}/"
    print(f"[monitor] 打开 {url}（Ctrl+C 退出）")
    if args.host == "0.0.0.0":
        print("[monitor] 警告：监听 0.0.0.0，同网段任何机器都能访问该页面")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[monitor] 退出")
    finally:
        server.server_close()
        with monitor.lock:
            print(f"[monitor] 共收到 {monitor.samples} 个 LowState 样本，最大间隔 {monitor.max_gap:.4f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
