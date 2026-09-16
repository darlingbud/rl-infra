from types import SimpleNamespace as NS

import numpy as np
import pytest

from sim2real.collection.sdk import feedback_row, target
from sim2real.cli.collect_real import parse_args


def message():
    return NS(motor_state=[NS(q=i, dq=i+1, tau_est=i+2, temperature=30, lost=0) for i in range(12)],
              imu_state=NS(quaternion=[1., 0, 0, 0], gyroscope=[0, 0, 0], accelerometer=[0, 0, 9.81]),
              tick=15, foot_force=[0]*4, power_v=28.)


def test_native_copy_and_order():
    msg = message()
    row = feedback_row(msg, list(range(11, -1, -1)), 8, 1.5)
    assert row['measured_q'][0] == 11
    assert row['feedback_seq'] == 8
    assert row['valid']
    msg.motor_state[11].q = 999
    assert row['measured_q'][0] == 11
    msg.imu_state.quaternion[:] = [0]*4
    assert not feedback_row(msg, list(range(12)), 9, 2.)['valid']


def test_sim_defaults_are_not_measurements():
    row = feedback_row(message(), list(range(12)), 0, 1., 'sdk_sim2sim')
    for name in ('foot_force_sdk', 'battery_voltage', 'motor_temperature', 'motor_lost'):
        assert np.isnan(row[name]).all()
    assert np.isfinite(row['tau_est']).all()


def test_model_clipping_flag_respected():
    c = dict(action=dict(kind='reference_residual', squash='tanh', scale=.5, clip=None, clip_target_to_limits=False),
             lower=[-1.]*12, upper=[1.]*12)
    np.testing.assert_allclose(target(np.full(12, 1.1), np.zeros(12), c), 1.1)
    c['action']['clip_target_to_limits'] = True
    np.testing.assert_allclose(target(np.full(12, 1.1), np.zeros(12), c), 1.)
    with pytest.raises(ValueError):
        target(np.zeros(12), np.full(12, np.nan), c)


def test_real_cli_is_offline_without_execute():
    a = parse_args(['unused.json'])
    assert not a.execute and a.iface is None
    # Real deployment now warns on joint-speed deviations by default; the
    # operator remains responsible for stopping the run manually.
    assert a.joint_speed_mode == 'warn'
    for options in (['--execute'], ['--execute', '--iface', 'lo'],
                    ['--execute', '--iface', 'eth0', '--dry-run'], ['--duration', 'nan']):
        with pytest.raises(SystemExit):
            parse_args(['unused.json', *options])
