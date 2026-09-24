"""Offline checks for the real-robot recorder.

No DDS, no robot: the capture path is driven with synthetic LowState and
SportModeState messages so the written payload can be checked against the two
consumers that read it (`prepare_motion --adapter unitree-recording` and
`sim2real.motions.rebuild_flight`).
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sim2real.cli.record_real import (SDK_NAMES, Streams, build_arrays, flight_report,
                                     gate_failures, main, posture_report, recent_payload,
                                     standing_report)

# Field sets the two downstream consumers require.
PIPELINE_FIELDS = {'timestamps', 'joint_names', 'joint_positions', 'base_positions',
                   'base_quaternions_xyzw'}
REBUILD_FIELDS = {'timestamps', 'base_quaternions_xyzw', 'base_velocity_raw',
                  'low_foot_forces', 'low_imu_accelerometer', 'low_imu_gyroscope'}

STANDING_JOINTS = np.array([-0.018, 0.799, -1.348, 0.077, 0.714, -1.414,
                            -0.006, 0.685, -1.351, 0.090, 0.667, -1.373])


class Clock:
    """Injectable monotonic clock; the DDS callback rate is not reproducible in tests."""

    def __init__(self, start=12345.6):
        self.t = start

    def __call__(self):
        return self.t


def _capture(hz=500.0, seconds=4.0, airborne=(2.0, 2.3), force=34.5):
    """Standing, one airborne window, standing again."""
    clock = Clock()
    streams = Streams(clock=clock)
    step = 1.0 / hz
    for index in range(int(seconds * hz)):
        t = index * step
        clock.t = 12345.6 + t
        in_air = airborne[0] <= t <= airborne[1]
        footing = 0.0 if in_air else force
        streams.low_handler(NS(
            tick=int((12345.6 + t) * 1000),
            imu_state=NS(quaternion=[1.0, 0.0, 0.0, 0.0],
                         gyroscope=[0.0, 0.0, 0.0],
                         accelerometer=[0.0, 0.0, 0.0 if in_air else 9.81],
                         rpy=[0.0, 0.0, 0.0]),
            motor_state=[NS(q=float(q), dq=0.0, tau_est=0.0, temperature=41, lost=0)
                         for q in STANDING_JOINTS],
            foot_force=[int(footing)] * 4, foot_force_est=[int(footing)] * 4,
            power_v=29.1, power_a=3.0))
        if index % 10 == 0:
            streams.sport_handler(NS(
                mode=0, progress=0.0, gait_type=0, body_height=0.34,
                position=[0.0, 0.0, 0.34], velocity=[0.0, 0.0, 0.0],
                yaw_speed=0.0, foot_force=[int(footing)] * 4))
    low, sport, _, _ = streams.snapshot()
    return build_arrays(low, sport)


def test_payload_satisfies_both_downstream_contracts():
    payload = _capture()
    assert PIPELINE_FIELDS <= set(payload)
    assert REBUILD_FIELDS <= set(payload)
    assert payload['timestamps'].size == 2000
    assert payload['joint_positions'].shape == (2000, 12)
    assert payload['base_quaternions_xyzw'].shape == (2000, 4)
    assert list(payload['joint_names']) == SDK_NAMES


def test_payload_reloads_without_pickle(tmp_path):
    """The import path reads with allow_pickle=False, which refuses object arrays."""
    path = tmp_path / 'recording.npz'
    np.savez_compressed(path, **_capture())
    with np.load(path, allow_pickle=False) as archive:
        assert archive['joint_names'].tolist() == SDK_NAMES
        assert archive['timestamps'].dtype.kind == 'f'
        assert archive['low_foot_forces'].dtype.kind in 'iu'


def test_flight_report_recovers_the_airborne_window():
    payload = _capture(airborne=(2.0, 2.3))
    report = flight_report(payload)
    assert report['airborne'] is True
    assert report['separation_s'] == pytest.approx(2.0, abs=0.01)
    assert report['landing_s'] == pytest.approx(2.3, abs=0.01)
    assert report['airtime_s'] == pytest.approx(0.3, abs=0.01)
    assert report['gravity_consistent_takeoff_vz_m_s'] == pytest.approx(9.81 * 0.3 / 2, rel=0.1)


def test_dry_run_never_initialises_dds(capsys):
    assert main(['--iface', 'eth0', '--action', 'frontjump']) == 0
    assert 'DRY RUN' in capsys.readouterr().out


def test_execute_requires_a_robot_interface():
    with pytest.raises(SystemExit):
        main(['--execute', '--yes'])
    with pytest.raises(SystemExit):
        main(['--execute', '--yes', '--iface', 'lo'])


def test_gate_accepts_a_standing_robot():
    payload = _capture(airborne=(9.9, 9.9), force=35.0)
    report = standing_report(recent_payload(payload, 1.0))
    assert report['foot_force_total_median_n'] == pytest.approx(140.0)
    assert gate_failures(report, 60.0, 1.0) == []


def test_gate_refuses_the_lying_in_damping_signature():
    """A small, flat, constant reading is what the robot reported while lying down."""
    payload = _capture(airborne=(9.9, 9.9), force=12.0)
    report = standing_report(recent_payload(payload, 1.0))
    assert report['foot_force_total_median_n'] == pytest.approx(48.0)
    failures = gate_failures(report, 60.0, 1.0)
    assert len(failures) == 1 and 'foot force' in failures[0]


def test_gate_window_ignores_the_stand_up_transient():
    """Standing up is fast and noisy; the gate must judge the last second only."""
    payload = _capture(airborne=(9.9, 9.9), force=35.0)
    payload['low_imu_gyroscope'][:-600] = 5.0  # transient ends at 2.798 s, before the window
    assert standing_report(payload)['gyro_max_rad_s'] > 1.0
    windowed = standing_report(recent_payload(payload, 1.0))
    assert gate_failures(windowed, 60.0, 1.0) == []


def test_posture_report_lists_per_foot_load_and_attitude():
    payload = _capture(airborne=(9.9, 9.9))
    report = posture_report(recent_payload(payload, 1.0))
    assert len(report['foot_force_per_foot_median_n']) == 4
    assert report['roll_deg'] == pytest.approx(0.0, abs=1e-6)
    assert report['pitch_deg'] == pytest.approx(0.0, abs=1e-6)
    assert report['body_height_median_m'] == pytest.approx(0.34)
