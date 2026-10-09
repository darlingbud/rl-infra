"""Offline tests: no ChannelFactoryInitialize and no actual DDS publisher."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np

try:
    from rl_infra.backends.unitree import session as session_module
    from rl_infra.cli.onnx_real import OnnxReal, CausalVelocityEMA
except (ModuleNotFoundError, ImportError):
    OnnxReal = session_module = None


@unittest.skipIf(OnnxReal is None, 'Requires onnxruntime + unitree_sdk2py in the environment')
class RealCommissionTests(unittest.TestCase):
    def test_velocity_filter_matches_validation_ema(self):
        f = CausalVelocityEMA(0.5)
        np.testing.assert_allclose(f.update([0., 2.]), [0., 2.])
        np.testing.assert_allclose(f.update([2., 0.]), [1., 1.])
        f.reset()
        np.testing.assert_allclose(f.update([4., -2.]), [4., -2.])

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
        quat=np.array([1.,0,0,0])
        c._check_runtime_state(np.zeros(12),np.full(12,19.),quat,quat)
        self.assertTrue(c.speed_warning_active)
        c.args.joint_speed_mode='stop'
        with self.assertRaises(RuntimeError):
            c._check_runtime_state(np.zeros(12),np.full(12,19.),quat,quat)
        c.args.joint_speed_mode='warn'
        c.low_state.power_v=20
        with self.assertRaises(RuntimeError):
            c._check_runtime_state(np.zeros(12),np.zeros(12),quat,quat)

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
        c.real_kp_sdk=np.full(12,60); c.real_kd_sdk=np.full(12,5)
        c.ref_q=np.zeros((2,12))
        with patch('builtins.input',return_value='MOVE'), patch.object(session_module,'RecurrentThread'), patch.object(session_module.time,'sleep'):
            c.run_real()
        self.assertEqual(events,['release','damping',('interpolate',8),('interpolate',2),'RL','damping','stop'])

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


if __name__=='__main__': unittest.main()
