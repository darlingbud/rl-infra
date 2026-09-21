import unittest
import math
import torch

from sim2real.learning.metrics import RolloutMetrics, compact_metrics, ScalarFilter, TrackingRewardPercent
from sim2real.tasks.mimic import evaluate_termination
from types import SimpleNamespace


class MetricsTests(unittest.TestCase):
    def test_tracking_percent_uses_weight_dt_and_preserves_raw(self):
        term = lambda weight, tracking: SimpleNamespace(weight=weight, tracking=tracking)
        reward = SimpleNamespace(kind='zest', scale_by_dt=True, terms={
            'base_position':term(3.,True), 'joint_velocity':term(1.,True),
            'disabled':term(0.,True), 'penalty':term(-.1,False),
            'survival':term(1.,False), 'missing':term(2.,True)})
        derive = TrackingRewardPercent(reward,.02)
        raw = {'Reward/zest/base_position':.03, 'Reward/zest/joint_velocity':.02,
               'Reward/zest/disabled':0., 'Reward/zest/penalty':-.01,
               'Reward/zest/survival':.02}
        before = raw.copy()
        self.assertEqual(derive(raw), {'RewardPercent/base_position':50.,
                                     'RewardPercent/joint_velocity':100.})
        self.assertEqual(raw,before)
        self.assertEqual(derive({}),{})
        reward.scale_by_dt = False
        self.assertEqual(TrackingRewardPercent(reward,.02)(
            {'Reward/zest/joint_velocity':.5}), {'RewardPercent/joint_velocity':50.})

    def test_compact_selection_preserves_primary_signals(self):
        keep = ['Episode/return','Episode/duration_s','Episode/completed_count',
                'Termination/base_contact_episode_fraction','Termination/failure_episode_fraction',
                'Tracking/foot_position_rms_m','Tracking/FL_foot_position_error_m',
                'Tracking/all_feet_within_2cm_fraction','Reward/zest/joint_velocity',
                'Sampling/probability_bin_0','Sampling/normalized_entropy']
        drop = ['Episode/length_steps','Termination/base_contact_count',
                'Termination/normal_timeout_episode_fraction','Tracking/FL_foot_within_2cm_fraction',
                'Sampling/failure_ema_bin_0','Sampling/failures_bin_0','Reference/wrap_count']
        raw = {name:1. for name in keep+drop}
        self.assertEqual(set(compact_metrics(raw)),set(keep))
        self.assertEqual(len(raw),len(keep)+len(drop))

    def test_writer_filters_only_duplicate_curves(self):
        calls=[]
        base=SimpleNamespace(add_scalar=lambda *args,**kwargs:calls.append((args,kwargs)),flush=lambda:42)
        writer=ScalarFilter(base)
        writer.add_scalar('Train/mean_reward',1,2)
        writer.add_scalar('Train/mean_episode_length/time',1,2)
        writer.add_scalar('PPO/approx_kl',.01,2)
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][0],('PPO/approx_kl',.01,2))
        self.assertEqual(writer.flush(),42)

    def test_sample_weighting_rms_counts_and_drain(self):
        m = RolloutMetrics()
        m.add('error',torch.tensor([1.,3.]))
        m.add('error',torch.tensor([8.]))
        m.add('rms',torch.tensor([3.,4.]),'rms')
        m.add('count',torch.tensor([True,False]),'sum')
        m.add('count',torch.tensor([True]),'sum')
        m.add('maximum',torch.tensor([1.,3.]),'max')
        m.add('maximum',torch.tensor([2.,8.]),'max')
        m.add('empty',torch.tensor([]))
        m.set('probability',torch.tensor(.25))
        m.set_vector('bin_',torch.tensor([.2,.3,.5]))
        result = m.drain()
        self.assertEqual(result['error'],4.)
        self.assertAlmostEqual(result['rms'],(12.5)**.5,places=6)
        self.assertEqual(result['count'],2.)
        self.assertEqual(result['maximum'],8.)
        self.assertEqual(result['probability'],.25)
        self.assertAlmostEqual(result['bin_0'],.2,places=6)
        self.assertAlmostEqual(result['bin_1'],.3,places=6)
        self.assertAlmostEqual(result['bin_2'],.5,places=6)
        self.assertNotIn('empty',result)
        self.assertEqual(m.drain(),{})

    def test_metric_vector_requires_one_dimension(self):
        with self.assertRaisesRegex(ValueError,'one-dimensional'):
            RolloutMetrics().set_vector('bad_',torch.ones(2,2))

    def test_reasons_overlap_without_changing_failure(self):
        config=SimpleNamespace(base_contact_force_n=1.,base_position_error_m=.10,
                               base_height_error_m=.25,base_horizontal_error_m=.5,
                               base_roll_pitch_rad=1.,base_orientation_error_rad=math.radians(20),
                               base_orientation_abort_rad=math.radians(46),base_speed_m_s=5.,foot_position_error_m=.15)
        p=torch.tensor([[0.,0.,1.]])
        ref=torch.zeros_like(p)
        q=torch.tensor([[1.,0.,0.,0.]])
        feet=torch.zeros(1,4,3)
        force=torch.ones(1,1,3)*2
        args=(p,ref,q,q,feet+p[:,None,:],feet,force,torch.zeros_like(p),config)
        reasons,_,_=evaluate_termination(*args)
        self.assertTrue(reasons['base_contact'].item())
        self.assertTrue(reasons['base_height'].item())
        self.assertFalse(reasons['foot_position'].item())
        self.assertTrue(torch.stack(list(reasons.values())).any(0).item())

    def test_full_xyz_foot_error_terminates_above_eight_cm(self):
        config=SimpleNamespace(base_contact_force_n=1.,base_position_error_m=.10,
                               base_height_error_m=.25,base_horizontal_error_m=.5,
                               base_roll_pitch_rad=1.,base_orientation_error_rad=math.radians(20),
                               base_orientation_abort_rad=math.radians(46),base_speed_m_s=5.,foot_position_error_m=.08)
        base=torch.zeros(2,3)
        quat=torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]])
        feet=torch.zeros(2,4,3)
        reference=feet.clone()
        feet[0,2,0]=.08  # Exactly 0.08 m: strict threshold does not terminate.
        feet[1,1,:2]=torch.tensor([.049,.065])  # 3D length > 0.08 m, each component below it.
        force=torch.zeros(2,1,3)
        reasons,_,_=evaluate_termination(base,base,quat,quat,feet,reference,force,torch.zeros_like(base),config)
        torch.testing.assert_close(reasons['foot_position'],torch.tensor([False,True]))

    def test_base_metrics_and_component_termination(self):
        # The 3D norm stays a metric; termination uses z height and xy horizontal.
        config=SimpleNamespace(base_contact_force_n=1.,
            base_position_error_m=.10,base_height_error_m=.25,base_horizontal_error_m=.5,
            base_roll_pitch_rad=1.,base_orientation_error_rad=math.radians(20),
            base_orientation_abort_rad=math.radians(46),base_speed_m_s=5.,foot_position_error_m=.08)
        reference=torch.tensor([[12.,-8.,0.]]).repeat(4,1).double()
        delta=torch.tensor([[0.,0.,0.],[0.,0.,0.],[0.,0.,0.],[0.,0.,0.]],dtype=torch.float64)
        delta[0,0]=.10
        delta[1,:2]=torch.tensor([.08,.08],dtype=torch.float64)
        delta[2]=torch.tensor([.06,0.,.085],dtype=torch.float64)
        delta[3,2]=.26
        reference[0]=0  # Zero origin for the exact boundary sample avoids cancellation roundoff.
        base=reference+delta
        quat=torch.tensor([1.,0.,0.,0.],dtype=torch.float64).repeat(4,1)
        feet=base[:,None,:].repeat(1,4,1)
        ref_feet=reference[:,None,:].repeat(1,4,1)
        reasons,errors,_=evaluate_termination(base,reference,quat,quat,feet,ref_feet,
            torch.zeros(4,1,3),torch.zeros(4,3),config)
        self.assertNotIn('base_position',reasons)
        # Errors above the old 0.10 norm no longer terminate; z beyond 0.25 does.
        torch.testing.assert_close(reasons['base_height'],torch.tensor([False,False,False,True]))
        self.assertFalse(reasons['base_horizontal'].any())
        torch.testing.assert_close(errors['base_position_error_m'],
            torch.tensor([.10,(.08**2+.08**2)**.5,(.06**2+.085**2)**.5,.26],dtype=torch.float64))
        self.assertFalse(reasons['foot_position'].any())

    def test_reference_orientation_uses_shortest_so3_angle(self):
        config=SimpleNamespace(base_contact_force_n=1.,
            base_position_error_m=.10,base_height_error_m=.25,base_horizontal_error_m=.5,
            base_roll_pitch_rad=1.,base_orientation_error_rad=math.radians(20),
            base_orientation_abort_rad=math.radians(20),base_speed_m_s=5.,foot_position_error_m=.08)
        def yaw(degrees):
            a=math.radians(degrees)/2
            return [math.cos(a),0.,0.,math.sin(a)]
        current=torch.tensor([yaw(19.999),yaw(20),yaw(20.001),yaw(179),yaw(30),yaw(30)],dtype=torch.float64)
        reference=torch.tensor([yaw(0),yaw(0),yaw(0),yaw(-179),yaw(30),yaw(0)],dtype=torch.float64)
        reference[4]*=-2  # Quaternion sign and scale must not change orientation.
        base=torch.zeros(6,3,dtype=torch.float64)
        feet=torch.zeros(6,4,3,dtype=torch.float64)
        reasons,_,_=evaluate_termination(base,base,current,reference,feet,feet,
            torch.zeros(6,1,3),base,config)
        torch.testing.assert_close(reasons['base_orientation_tracking'],
            torch.tensor([False,False,True,False,False,True]))
        self.assertFalse(reasons['base_orientation'].any())  # Pure yaw is not absolute tilt.

    def test_absolute_roll_pitch_and_root_speed_termination(self):
        config=SimpleNamespace(base_contact_force_n=1.,base_position_error_m=.10,
                               base_height_error_m=.25,base_horizontal_error_m=.5,
                               base_roll_pitch_rad=1.,base_orientation_error_rad=math.radians(20),
                               base_orientation_abort_rad=math.radians(46),base_speed_m_s=5.,foot_position_error_m=.7)
        base=torch.zeros(2,3)
        half=torch.tensor(.55)
        quat=torch.stack((torch.tensor([1.,0.,0.,0.]),
                          torch.tensor([half.cos(),half.sin(),0.,0.])))
        feet=torch.zeros(2,4,3)
        force=torch.zeros(2,1,3)
        velocity=torch.tensor([[5.,0.,0.],[5.01,0.,0.]])
        reasons,_,_=evaluate_termination(base,base,quat,quat,feet,feet,force,velocity,config)
        torch.testing.assert_close(reasons['base_orientation'],torch.tensor([False,True]))
        torch.testing.assert_close(reasons['base_speed'],torch.tensor([False,True]))


if __name__ == '__main__':
    unittest.main()
