"""Record one Go2 motion from the robot's own telemetry.

Read-only with respect to the low-level interface: this tool never publishes
LowCmd and never takes over the motors. It subscribes to `rt/lowstate` and
`rt/sportmodestate` and, only when authorised, asks the robot's own sport service
for a built-in action (frontjump by default -- the same action the existing
frontjump reference was recorded from).

The written npz carries both field sets the import pipeline needs:

* `prepare_motion --adapter unitree-recording` needs `timestamps`, `joint_names`,
  `joint_positions`, `base_positions`, `base_quaternions_xyzw`;
* `rebuild_flight` needs `timestamps`, `base_quaternions_xyzw`,
  `base_velocity_raw`, `low_foot_forces`, `low_imu_accelerometer`,
  `low_imu_gyroscope`.

The state estimator's base position and velocity are logged but are known to be
unusable in flight (no contact update, so the velocity decays to zero and the
position freezes); the IMU channels are the trustworthy ones. That is exactly the
split `rebuild_flight` consumes.
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

# Motor index order of the Go2 low-level interface. `_joint` suffixes are what the
# `unitree-recording` adapter maps onto the asset joint interface.
SDK_NAMES = [f'{leg}_{part}_joint' for leg in ('FR', 'FL', 'RR', 'RL')
             for part in ('hip', 'thigh', 'calf')]
LEG_COUNT = 4
MOTOR_COUNT = 12

# The gate describes the last second of telemetry, never the whole capture buffer:
# otherwise the stand-up transient inside the buffer would keep its gyro peak.
GATE_WINDOW_S = 1.0

# Built-in sport actions this tool is willing to request. The robot's own
# controller executes them; nothing here commands joint targets.
SPORT_ACTIONS = {
    'frontjump': 'FrontJump',
    'frontflip': 'FrontFlip',
    'frontpounce': 'FrontPounce',
    'backflip': 'BackFlip',
    'leftflip': 'LeftFlip',
    'freejump': 'FreeJump',
    'freebound': 'FreeBound',
    'dance1': 'Dance1',
    'dance2': 'Dance2',
    'hello': 'Hello',
    'stretch': 'Stretch',
    'heart': 'Heart',
    'handstand': 'HandStand',
}

DEFAULT_INTERFACE_HINT = '192.168.123.x host NIC wired to the robot'


class Streams:
    """Thread-safe capture of the two telemetry streams.

    Scalars are extracted inside the DDS callback because the transport reuses
    the message object; storing the message itself would alias every sample.
    """

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.low = []
        self.sport = []
        self.low_gaps = 0
        self.sport_gaps = 0
        self.last_low = None
        self.last_sport = None

    def low_handler(self, msg):
        stamp = self.clock()
        imu = msg.imu_state
        motors = msg.motor_state
        row = (
            stamp,
            float(msg.tick),
            [float(motors[i].q) for i in range(MOTOR_COUNT)],
            [float(motors[i].dq) for i in range(MOTOR_COUNT)],
            [float(motors[i].tau_est) for i in range(MOTOR_COUNT)],
            [int(motors[i].temperature) for i in range(MOTOR_COUNT)],
            [int(motors[i].lost) for i in range(MOTOR_COUNT)],
            [int(v) for v in msg.foot_force],
            [int(v) for v in msg.foot_force_est],
            [float(v) for v in imu.quaternion],
            [float(v) for v in imu.gyroscope],
            [float(v) for v in imu.accelerometer],
            [float(v) for v in imu.rpy],
            float(msg.power_v),
            float(msg.power_a),
        )
        with self.lock:
            if self.last_low is not None:
                gap = stamp - self.last_low
                if gap > 0.01:
                    self.low_gaps += 1
            self.last_low = stamp
            self.low.append(row)

    def sport_handler(self, msg):
        stamp = self.clock()
        row = (
            stamp,
            int(msg.mode),
            float(msg.progress),
            int(msg.gait_type),
            float(msg.body_height),
            [float(v) for v in msg.position],
            [float(v) for v in msg.velocity],
            float(msg.yaw_speed),
            [int(v) for v in msg.foot_force],
        )
        with self.lock:
            if self.last_sport is not None:
                gap = stamp - self.last_sport
                if gap > 0.5:
                    self.sport_gaps += 1
            self.last_sport = stamp
            self.sport.append(row)

    def snapshot(self):
        with self.lock:
            return list(self.low), list(self.sport), self.low_gaps, self.sport_gaps


def _zoh(source_times, source_values, target_times):
    """Zero-order hold of `source` onto `target` (nearest previous sample)."""
    source_times = np.asarray(source_times, dtype=np.float64)
    source_values = np.asarray(source_values, dtype=np.float64)
    if source_times.size == 0:
        return np.full((target_times.size,) + source_values.shape[1:], np.nan)
    index = np.searchsorted(source_times, target_times, side='right') - 1
    index = np.clip(index, 0, source_times.size - 1)
    return source_values[index]


def build_arrays(low, sport):
    """Assemble the npz payload on the low-state (fast) timeline."""
    if not low:
        raise RuntimeError('no rt/lowstate samples captured')
    low = sorted(low, key=lambda r: r[0])
    stamp = np.array([r[0] for r in low], dtype=np.float64)
    timestamps = stamp - stamp[0]

    def column(index):
        return np.array([r[index] for r in low], dtype=np.float64)

    quat_wxyz = np.array([r[9] for r in low], dtype=np.float64)
    quat_xyzw = quat_wxyz[:, [1, 2, 3, 0]]

    payload = {
        'timestamps': timestamps,
        # Unicode, not object: the import path reads the archive with
        # allow_pickle=False, which refuses to load object arrays.
        'joint_names': np.array(SDK_NAMES),
        'joint_positions': np.array([r[2] for r in low], dtype=np.float64),
        'joint_velocities': np.array([r[3] for r in low], dtype=np.float64),
        'joint_torques': np.array([r[4] for r in low], dtype=np.float64),
        'motor_temperature': np.array([r[5] for r in low], dtype=np.int64),
        'motor_lost': np.array([r[6] for r in low], dtype=np.int64),
        'low_foot_forces': np.array([r[7] for r in low], dtype=np.int64),
        'low_foot_forces_est': np.array([r[8] for r in low], dtype=np.int64),
        # The IMU attitude is the base attitude both the adapter and rebuild_flight
        # consume; the Unitree wire order is wxyz, the pipeline contract is xyzw.
        'base_quaternions_xyzw': quat_xyzw,
        'low_imu_quaternions_wxyz': quat_wxyz,
        'low_imu_quaternions_xyzw': quat_xyzw,
        'low_imu_gyroscope': np.array([r[10] for r in low], dtype=np.float64),
        'low_imu_accelerometer': np.array([r[11] for r in low], dtype=np.float64),
        'low_imu_rpy': np.array([r[12] for r in low], dtype=np.float64),
        'power_v': column(13),
        'power_a': column(14),
        'low_tick': column(1),
        'low_rx_rate_hz': np.full(timestamps.size, np.nan),
    }
    if timestamps.size > 1:
        span = max(timestamps[-1], 1e-9)
        payload['low_rx_rate_hz'] = np.full(timestamps.size, (timestamps.size - 1) / span)

    if sport:
        sport = sorted(sport, key=lambda r: r[0])
        sport_times = np.array([r[0] for r in sport], dtype=np.float64) - stamp[0]
        payload['base_positions'] = _zoh(sport_times, [r[5] for r in sport], timestamps)
        payload['base_velocity_raw'] = _zoh(sport_times, [r[6] for r in sport], timestamps)
        payload['sport_mode'] = _zoh(sport_times, [[r[1]] for r in sport], timestamps)[:, 0]
        payload['sport_progress'] = _zoh(sport_times, [[r[2]] for r in sport], timestamps)[:, 0]
        payload['sport_gait_type'] = _zoh(sport_times, [[r[3]] for r in sport], timestamps)[:, 0]
        payload['sport_body_height'] = _zoh(sport_times, [[r[4]] for r in sport], timestamps)[:, 0]
        payload['sport_yaw_speed'] = _zoh(sport_times, [[r[7]] for r in sport], timestamps)[:, 0]
        sport_arrival = _zoh(sport_times, [[r[0]] for r in sport], timestamps)[:, 0]
        payload['sport_rx_age'] = timestamps - sport_arrival
    else:
        for name, shape in (('base_positions', (3,)), ('base_velocity_raw', (3,))):
            payload[name] = np.full((timestamps.size,) + shape, np.nan)
        for name in ('sport_mode', 'sport_progress', 'sport_gait_type',
                     'sport_body_height', 'sport_yaw_speed', 'sport_rx_age'):
            payload[name] = np.full(timestamps.size, np.nan)
    return payload


def standing_report(payload):
    """Observables used both for the pre-jump gate and the post-run summary."""
    force = payload['low_foot_forces'].astype(np.float64)
    total = force.sum(axis=1)
    steady = total[:max(1, total.size // 10)]
    return {
        'samples': int(total.size),
        'joint_rate_hz': float(np.nanmax(payload['low_rx_rate_hz'])),
        'foot_force_total_median_n': float(np.median(steady)),
        'foot_force_total_min_n': float(total.min()),
        'foot_force_total_max_n': float(total.max()),
        'accel_norm_median_m_s2': float(np.median(np.linalg.norm(payload['low_imu_accelerometer'], axis=1))),
        'gyro_max_rad_s': float(np.linalg.norm(payload['low_imu_gyroscope'], axis=1).max()),
    }


def recent_payload(payload, seconds):
    """Keep only the last `seconds` of a payload.

    The gate has to describe the robot's *current* posture: a capture buffer that
    still holds the stand-up transient would never clear its gyro peak.
    """
    times = payload['timestamps']
    if times.size == 0:
        return payload
    keep = times >= times[-1] - seconds
    return {name: (value[keep] if getattr(value, 'shape', ())[:1] == times.shape else value)
            for name, value in payload.items()}


def roll_pitch_deg(quat_wxyz):
    """Roll/pitch of the base from the IMU attitude (Unitree wire order is wxyz)."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.where(norm == 0, 1.0, norm)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return float(np.degrees(np.median(roll))), float(np.degrees(np.median(pitch)))


def posture_report(payload):
    """The evidence the gate looked at, so a refusal is diagnosable on the spot."""
    force = payload['low_foot_forces'].astype(np.float64)
    report = {
        'foot_force_per_foot_median_n': [float(np.median(force[:, i])) for i in range(force.shape[1])],
        'foot_force_total_median_n': float(np.median(force.sum(axis=1))),
    }
    if 'sport_body_height' in payload and np.isfinite(payload['sport_body_height']).any():
        report['body_height_median_m'] = float(np.nanmedian(payload['sport_body_height']))
    if 'sport_mode' in payload and np.isfinite(payload['sport_mode']).any():
        report['sport_mode'] = float(np.nanmedian(payload['sport_mode']))
    roll, pitch = roll_pitch_deg(payload['low_imu_quaternions_wxyz'])
    report['roll_deg'], report['pitch_deg'] = roll, pitch
    report['accel_norm_median_m_s2'] = float(np.median(
        np.linalg.norm(payload['low_imu_accelerometer'], axis=1)))
    return report


def gate_failures(report, min_foot_force_n, max_gyro_rad_s):
    """Reasons a built-in action must not be requested. A standing Go2 reads about
    126 N total (31.5 N per foot, see the existing recording's foot-force channel);
    a robot lying in damping reads a small, nearly constant residue."""
    failures = []
    total = report['foot_force_total_median_n']
    if total < min_foot_force_n:
        failures.append(f'total foot force {total:.0f} N < {min_foot_force_n:.0f} N '
                        '(a standing Go2 reads about 126 N)')
    if report['gyro_max_rad_s'] > max_gyro_rad_s:
        failures.append(f'gyro {report["gyro_max_rad_s"]:.2f} rad/s > {max_gyro_rad_s:.2f} rad/s '
                        '(robot is not quiet)')
    return failures


def flight_report(payload, separation_ratio=0.5, min_frames=5):
    """Locate the airborne window the way rebuild_flight's sensor rule does.

    Reports the airtime and the vertical takeoff speed gravity would require for
    it, so the vertical mode of the rebuild can be chosen against evidence.
    """
    force = payload['low_foot_forces'].astype(np.float64).sum(axis=1)
    if force.size == 0:
        return {'airborne': False}
    baseline = float(np.median(force[:max(1, force.size // 10)]))
    airborne = force < separation_ratio * baseline
    runs = []
    start = None
    for index, flag in enumerate(airborne):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, airborne.size - 1))
    runs = [run for run in runs if run[1] - run[0] + 1 >= min_frames]
    if not runs:
        return {'airborne': False, 'foot_force_total_median_n': baseline}
    first, last = max(runs, key=lambda run: run[1] - run[0])
    times = payload['timestamps']
    airtime = float(times[last] - times[first])
    accel = np.linalg.norm(payload['low_imu_accelerometer'][first:last + 1], axis=1)
    return {
        'airborne': True,
        'foot_force_total_median_n': baseline,
        'separation_s': float(times[first]),
        'landing_s': float(times[last]),
        'airtime_s': airtime,
        'airborne_frames': int(last - first + 1),
        'gravity_consistent_takeoff_vz_m_s': 9.81 * airtime / 2.0,
        'mean_accel_norm_in_flight_m_s2': float(accel.mean()) if accel.size else float('nan'),
        'all_airborne_windows_s': [[float(times[a]), float(times[b])] for a, b in runs],
    }


def _load_sdk(interface, domain):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_
    ChannelFactoryInitialize(domain, interface)
    low_sub = ChannelSubscriber('rt/lowstate', LowState_)
    sport_sub = ChannelSubscriber('rt/sportmodestate', SportModeState_)
    return low_sub, sport_sub


def _sport_client():
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    client = SportClient()
    client.SetTimeout(10.0)
    client.Init()
    return client


def _lease_wait(client):
    try:
        client.WaitLeaseApplied()
    except Exception as exc:  # the lease is a no-op on firmware that has none
        print(f'[sport] lease wait skipped: {exc}')


def _wait_for_standing(streams, args, timeout):
    """Poll the live streams until the jump gate passes, or until `timeout` expires."""
    deadline = time.monotonic() + timeout
    payload, note = None, ''
    while True:
        payload = build_arrays(*streams.snapshot()[:2])
        report = standing_report(recent_payload(payload, GATE_WINDOW_S))
        failures = gate_failures(report, args.min_foot_force_n, args.max_gyro_rad_s)
        if not failures:
            return True, payload, ''
        note = '; '.join(failures)
        if time.monotonic() >= deadline:
            return False, payload, note
        print(f'[stand] waiting: {note}')
        time.sleep(1.0)


def _bring_to_stand(client, streams, args):
    """Ask for the robot's own stand, escalating to RecoveryStand when lying down."""
    payload, note = None, 'not attempted'
    for first, second in (('StandUp', 'BalanceStand'), ('RecoveryStand', 'BalanceStand')):
        print(f'[stand] {first}() -> code={getattr(client, first)()}')
        ok, payload, note = _wait_for_standing(streams, args, args.stand_wait)
        if ok:
            print(f'[stand] {second}() -> code={getattr(client, second)()}')
            return _wait_for_standing(streams, args, 3.0)
        print(f'[stand] {first} did not reach the gate: {note}')
    return False, payload, note


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Record one Go2 motion from rt/lowstate + rt/sportmodestate. '
                    'Never publishes LowCmd.')
    parser.add_argument('--iface', help=f'DDS network interface, e.g. eth0 ({DEFAULT_INTERFACE_HINT})')
    parser.add_argument('--domain-id', type=int, default=0)
    parser.add_argument('--output', type=Path, default=None,
                        help='output directory (default outputs/real/record_<stamp>)')
    parser.add_argument('--duration', type=float, default=16.0, help='post-trigger capture seconds')
    parser.add_argument('--preroll', type=float, default=4.0, help='standby seconds before the jump')
    parser.add_argument('--action', choices=sorted(SPORT_ACTIONS) + ['none'], default='frontjump',
                        help="built-in sport action to request; 'none' records only")
    parser.add_argument('--trigger', choices=('sdk', 'manual'), default='sdk',
                        help='sdk: this tool requests the action; manual: the operator uses the remote/app')
    parser.add_argument('--stand-first', action='store_true',
                        help='ask the robot for its own stand (StandUp, else RecoveryStand) '
                             'and wait for the gate before requesting the action')
    parser.add_argument('--stand-wait', type=float, default=10.0,
                        help='seconds to wait for the standing gate after --stand-first')
    parser.add_argument('--min-foot-force-n', type=float, default=60.0,
                        help='total foot force required before a jump is requested')
    parser.add_argument('--max-gyro-rad-s', type=float, default=1.0,
                        help='quiet-stand gyro limit required before a jump is requested')
    parser.add_argument('--check-only', action='store_true',
                        help='only verify the telemetry streams, never command motion')
    parser.add_argument('--execute', action='store_true',
                        help='authorise robot motion; without it this is a dry run')
    parser.add_argument('--yes', action='store_true', help='skip the interactive MOVE confirmation')
    args = parser.parse_args(argv)

    output = args.output or Path('outputs/real') / time.strftime('record_%Y%m%dT%H%M%S')
    plan = {
        'interface': args.iface,
        'domain_id': args.domain_id,
        'action': args.action,
        'trigger': args.trigger,
        'stand_first': args.stand_first,
        'stand_wait_s': args.stand_wait,
        'preroll_s': args.preroll,
        'duration_s': args.duration,
        'output': str(output),
    }
    if not args.execute:
        print('DRY RUN (no DDS, no motion). Add --execute on the robot host.')
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    if not args.iface:
        parser.error('--iface is required with --execute')
    if args.iface == 'lo':
        parser.error('loopback is not a robot interface')

    print('SAFETY: clear the area (>= 3 m ahead), soft mat, robot on the ground,')
    print('        remote in hand, battery charged. This tool only observes and asks the')
    print('        robot for a built-in sport action; it never commands joint targets.')
    if not args.yes:
        reply = input('Type MOVE to arm the recording: ').strip()
        if reply != 'MOVE':
            print('aborted: confirmation not given')
            return 1

    low_sub, sport_sub = _load_sdk(args.iface, args.domain_id)
    streams = Streams()
    low_sub.Init(streams.low_handler, 0)
    sport_sub.Init(streams.sport_handler, 0)
    print(f'[stream] waiting {args.preroll:.1f}s for rt/lowstate and rt/sportmodestate')

    try:
        time.sleep(args.preroll)
        low_now, sport_now, _, _ = streams.snapshot()
        if not low_now:
            print('[stream] ERROR: no rt/lowstate samples; check --iface and the robot link')
            return 1
        if args.check_only:
            payload = build_arrays(*streams.snapshot()[:2])
            print('[stream] rt/lowstate samples=%d sportmodestate samples=%d' % (len(low_now), len(sport_now)))
            window = recent_payload(payload, GATE_WINDOW_S)
            print('[stream] standing ' + json.dumps(standing_report(window), ensure_ascii=False))
            print('[stream] posture ' + json.dumps(posture_report(window), ensure_ascii=False))
            output.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output / 'check_only.npz', **payload)
            print(f'[stream] wrote {output / "check_only.npz"}')
            return 0

        payload = build_arrays(*streams.snapshot()[:2])
        client = _sport_client() if (args.action != 'none' and args.trigger == 'sdk') else None
        if client is not None:
            _lease_wait(client)
        if args.stand_first and args.action != 'none':
            if client is None:
                print('[stand] --stand-first requires --trigger sdk; this tool will not drive the '
                      'robot while the operator owns the trigger')
                return 1
            ok, payload, note = _bring_to_stand(client, streams, args)
            if not ok:
                print(f'[stand] ERROR: robot did not reach the standing gate: {note}')
                print('[stand] posture ' + json.dumps(
                    posture_report(recent_payload(payload, GATE_WINDOW_S)), ensure_ascii=False))
                return 1
            print('[stand] standing confirmed')

        window = recent_payload(payload, GATE_WINDOW_S)
        gate = standing_report(window)
        print('[gate] ' + json.dumps(gate, ensure_ascii=False))
        print('[gate] posture ' + json.dumps(posture_report(window), ensure_ascii=False))
        if args.action != 'none':
            failures = gate_failures(gate, args.min_foot_force_n, args.max_gyro_rad_s)
            if failures:
                for item in failures:
                    print(f'[gate] ERROR: {item}')
                print('[gate] hint: stand the robot first (--stand-first, or the app/remote); '
                      'no action was requested')
                return 1
            if client is not None:
                code = getattr(client, SPORT_ACTIONS[args.action])()
                print(f'[sport] {SPORT_ACTIONS[args.action]}() -> code={code}')
            else:
                print('[sport] manual trigger: use the remote/app now')
        print(f'[record] capturing {args.duration:.1f}s')
        time.sleep(args.duration)
    finally:
        low_sub.Close()
        sport_sub.Close()

    low, sport, low_gaps, sport_gaps = streams.snapshot()
    payload = build_arrays(low, sport)
    flight = flight_report(payload)
    meta = {
        'session': plan,
        'stream': {'low_samples': len(low), 'sport_samples': len(sport),
                   'low_gaps_gt_10ms': low_gaps, 'sport_gaps_gt_500ms': sport_gaps},
        'standing': standing_report(payload),
        'flight': flight,
        'notes': ['low_imu_quaternions_wxyz is the raw Unitree order',
                  'base_positions/base_velocity_raw come from the sport state estimator '
                  'and are unusable in flight',
                  'no LowCmd was ever published by this tool'],
    }
    output.mkdir(parents=True, exist_ok=True)
    payload['meta_json'] = np.array(json.dumps(meta, ensure_ascii=False))
    recording = output / 'recording.npz'
    np.savez_compressed(recording, **payload)
    (output / 'recording_summary.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    print()
    print(f'[done] {recording}  ({payload["timestamps"].size} samples / '
          f'{payload["timestamps"][-1]:.2f} s)')
    print(f'[done] streams: lowstate {len(low)} (gaps>10ms {low_gaps}), sportmodestate {len(sport)}')
    if flight.get('airborne'):
        print(f"[done] airborne {flight['separation_s']:.2f} -> {flight['landing_s']:.2f} s "
              f"({flight['airtime_s']:.3f} s); gravity-consistent takeoff v_z would be "
              f"{flight['gravity_consistent_takeoff_vz_m_s']:.2f} m/s")
    else:
        print('[done] no airborne window found by the foot-force rule; check the capture')
    print()
    print('next:')
    print(f'  python -m rl_infra.cli.prepare_motion {recording} --adapter unitree-recording \\')
    print('    --asset assets/robots/go2/isaaclab/asset_manifest.json --output assets/motions/<NAME> \\')
    print('    --motion-id <NAME> --revision recording-v1 --fps 50 --time-grid retime --contacts infer')
    print('  # then, to rebuild the airborne base path:')
    print('  python -m rl_infra.motions.rebuild_flight --source assets/motions/<NAME> \\')
    print(f'    --recording {recording} --asset assets/robots/go2/isaaclab/asset_manifest.json \\')
    print('    --output assets/motions/<NAME>_imu --motion-id <NAME>_imu --revision rebuilt-v1 \\')
    print('    --vertical-mode ballistic')
    return 0


if __name__ == '__main__':
    sys.exit(main())
