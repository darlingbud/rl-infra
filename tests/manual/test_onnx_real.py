"""Offline single-run controller safety checks; no actual DDS channel is opened."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import threading
import time
import numpy as np
from rl_infra.backends.unitree import session as session_module
from rl_infra.validation.deployment.onnx import (OnnxReal, CausalVelocityEMA, NumpyLogBuffer,
                                   pace_policy_deadline, physical_joint_limits)

class RealCommissionTests(unittest.TestCase):
    def test_physical_limit_boundary_uses_float32_command_domain(self):
        lower, upper = physical_joint_limits(
            [-1.0472, -1.5708, -2.7227] * 2
            + [-1.0472, -0.5236, -2.7227] * 2,
            [1.0472, 3.4907, -0.83776] * 2
            + [1.0472, 4.5379, -0.83776] * 2,
            np.arange(12),
        )
        target = np.float32(-0.83776)
        self.assertEqual(upper.dtype, np.float32)
        self.assertFalse(target > upper[8])
        self.assertEqual(target, upper[8])

    def test_numpy_log_buffer_preallocates_and_rejects_overflow(self):
        rows = NumpyLogBuffer(2, 3)
        self.assertTrue(np.isnan(rows.array).all())
        rows.append([1, 2, 3])
        rows.append((4, 5, 6))
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows)
        np.testing.assert_allclose(np.asarray(list(rows)), [[1, 2, 3], [4, 5, 6]])
        with self.assertRaisesRegex(RuntimeError, 'capacity exceeded'):
            rows.append([7, 8, 9])

    def test_numpy_log_buffer_checks_row_width(self):
        rows = NumpyLogBuffer(1, 3)
        with self.assertRaisesRegex(ValueError, 'row width'):
            rows.append([1, 2])

    def test_stamped_state_snapshot_preserves_sample_timestamp(self):
        c = OnnxReal.__new__(OnnxReal)
        c._state_lock = threading.Lock()
        c.args = NS(state_timeout=1.)
        c.state_stamp = time.monotonic() - .01
        c._latest_state = (np.zeros(12), np.ones(12), np.array([1., 0., 0., 0.]),
                           np.full(3, 2.))
        c._latest_tau_est = np.full(12, 3.)
        c._latest_accelerometer = np.full(3, 4.)
        values = c.read_state_with_tau_and_accel_stamped()
        self.assertEqual(len(values), 7)
        self.assertEqual(values[-1], c.state_stamp)
        np.testing.assert_allclose(values[5], 3.)

    def test_deadline_warn_resynchronizes_instead_of_aborting(self):
        tick, misses, delay, warning = pace_policy_deadline(
            tick=1.0, dt=.02, misses=4, max_misses=5, mode='warn', now=1.03)
        self.assertEqual(tick, 1.03)
        self.assertEqual(misses, 0)
        self.assertEqual(delay, 0.0)
        self.assertEqual(warning[0], 5)
        self.assertAlmostEqual(warning[1], .01)

    def test_deadline_abort_remains_default_safety_behavior(self):
        with self.assertRaisesRegex(RuntimeError, 'Repeated policy deadline misses'):
            pace_policy_deadline(
                tick=1.0, dt=.02, misses=4, max_misses=5, mode='abort', now=1.03)

    def test_velocity_filter_rejects_invalid_alpha_and_input(self):
        with self.assertRaises(ValueError):
            CausalVelocityEMA(0.)
        with self.assertRaises(ValueError):
            CausalVelocityEMA(1.1)
        with self.assertRaises(ValueError):
            CausalVelocityEMA(.5).update([np.nan])

    def test_joint_speed_warn_does_not_abort(self):
        c=OnnxReal.__new__(OnnxReal)
        c.args=NS(min_voltage=24,max_temperature=70,max_joint_speed=18,joint_speed_mode='warn')
        c.low_state=NS(power_v=28,motor_state=[NS(temperature=30) for _ in range(12)])
        c.speed_warning_active=False
        c.voltage_warning_active=False
        c.temperature_warning_active=False
        quat=np.array([1.,0,0,0])
        c._check_runtime_state(np.zeros(12),np.full(12,19.),quat,quat)
        self.assertTrue(c.speed_warning_active)
        c.args.joint_speed_mode='stop'
        with self.assertRaises(RuntimeError):
            c._check_runtime_state(np.zeros(12),np.full(12,19.),quat,quat)
        c.args.joint_speed_mode='warn'
        c.low_state.power_v=20
        c._check_runtime_state(np.zeros(12),np.zeros(12),quat,quat)
        self.assertTrue(c.voltage_warning_active)
        c.low_state.power_v=28
        c.low_state.motor_state[0].temperature=75
        c._check_runtime_state(np.zeros(12),np.zeros(12),quat,quat)
        self.assertTrue(c.temperature_warning_active)

    def test_read_only_never_releases_or_publishes(self):
        c=OnnxReal.__new__(OnnxReal)
        events=[]
        c.args=NS(execute=False)
        c.initialize=lambda: events.append('subscribe')
        c.preflight=lambda: events.append('preflight')
        c.release_sport_mode=lambda: self.fail('read-only released sport mode')
        c.run_real()
        self.assertEqual(events,['subscribe','preflight'])

    def test_wrong_confirmation_never_releases(self):
        c=OnnxReal.__new__(OnnxReal)
        c.args=NS(execute=True)
        c.initialize=lambda: None
        c.preflight=lambda: None
        c.release_sport_mode=lambda: self.fail('release before confirmation')
        with patch('builtins.input',return_value='NO'), self.assertRaises(RuntimeError):
            c.run_real()

    def test_standing_precedes_rl(self):
        c=OnnxReal.__new__(OnnxReal); events=[]
        c.args=NS(execute=True,lowcmd_rate=500,diagnose_lowcmd=0,diagnose_hold=0,
                  diagnose_stand_cycle=False,prestand_damp_time=4,stand_time=8,
                  official_stand_hold_time=1,track_start_time=2,hold_time=3,damp_time=4)
        c.initialize=lambda: None; c.preflight=lambda: None
        c.release_sport_mode=lambda: events.append('release')
        c.wait_for_fresh_state=lambda *a: (np.zeros(12),None,None,None)
        c.damped_descent=lambda t: events.append('damping')
        c.interpolate=lambda goal,t,kp,kd: events.append(('interpolate',t))
        c.rollout_stages=lambda rows: events.append('RL')
        c.damp=lambda: events.append('stop')
        c.write_log=lambda rows: None
        c.make_log_buffer=lambda: []
        c.real_kp_sdk=np.full(12,60); c.real_kd_sdk=np.full(12,5)
        c.ref_q=np.zeros((2,12))
        with patch('builtins.input',return_value='MOVE'), patch.object(session_module,'RecurrentThread'), \
                patch.object(session_module.time,'sleep'), patch.object(session_module.gc, 'collect', return_value=3), \
                patch.object(session_module.gc, 'disable') as disable, patch.object(session_module.gc, 'enable') as enable, \
                patch.object(session_module.gc, 'isenabled', side_effect=[True, True]):
            c.run_real()
        self.assertEqual(events,['release','damping',('interpolate',8),('interpolate',2),'RL','damping','stop'])
        disable.assert_called_once_with()
        enable.assert_called_once_with()

    def test_gc_is_restored_when_rollout_raises(self):
        c = OnnxReal.__new__(OnnxReal)
        c.args = NS(execute=True, lowcmd_rate=500, prestand_damp_time=0, stand_time=0,
                    official_stand_hold_time=0, track_start_time=0, hold_time=0, damp_time=0)
        c.initialize=lambda: None; c.preflight=lambda: None; c.release_sport_mode=lambda: None
        c.wait_for_fresh_state=lambda *a: (np.zeros(12), None, None, None)
        c.interpolate=lambda *a: None
        c.rollout_stages=lambda rows: (_ for _ in ()).throw(RuntimeError('rollout failed'))
        c.damp=lambda: None; c.write_log=lambda rows: None
        c.real_kp_sdk=np.ones(12); c.real_kd_sdk=np.ones(12); c.ref_q=np.zeros((1,12))
        c.make_log_buffer=lambda: []
        with patch('builtins.input', return_value='MOVE'), patch.object(session_module,'RecurrentThread'), \
                patch.object(session_module.time,'sleep'), patch.object(session_module.gc, 'collect', return_value=0), \
                patch.object(session_module.gc, 'disable'), patch.object(session_module.gc, 'enable') as enable, \
                patch.object(session_module.gc, 'isenabled', side_effect=[True, True]):
            c.run_real()
        enable.assert_called_once_with()

    def test_watchdog_latches_damping(self):
        c=OnnxReal.__new__(OnnxReal)
        c.publish_enabled=True; c.state_stamp=0; c.fault=None
        c.args=NS(state_timeout=.1,damp_kd=5)
        motors=[NS(kp=40,kd=.5,tau=2,dq=1) for _ in range(20)]
        c.command=NS(motor_cmd=motors)
        c.crc=NS(Crc=lambda cmd: 1)
        sent=[]; c.publisher=NS(Write=lambda cmd: sent.append(cmd))
        c._publish()
        self.assertTrue(c.fault)
        self.assertEqual(len(sent),1)
        self.assertTrue(all(m.kp==0 and m.kd==5 and m.tau==0 and m.dq==0 for m in motors))
        with self.assertRaises(RuntimeError): c.read_state()
