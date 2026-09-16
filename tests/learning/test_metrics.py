import unittest
import torch

from sim2real.learning.metrics import RolloutMetrics, compact_metrics, ScalarFilter
from sim2real.tasks.mimic import evaluate_termination
from types import SimpleNamespace


class MetricsTests(unittest.TestCase):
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
        config=SimpleNamespace(base_contact_force_n=1.,base_height_error_m=.25,
                               base_roll_pitch_rad=1.,base_speed_m_s=5.,foot_position_error_m=.15)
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

    def test_full_xyz_foot_error_terminates_above_fifteen_cm(self):
        config=SimpleNamespace(base_contact_force_n=1.,base_height_error_m=.25,
                               base_roll_pitch_rad=1.,base_speed_m_s=5.,foot_position_error_m=.15)
        base=torch.zeros(2,3)
        quat=torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]])
        feet=torch.zeros(2,4,3)
        reference=feet.clone()
        feet[0,2,:2]=torch.tensor([.09,.12])  # Exactly 0.15 m: strict threshold does not terminate.
        feet[1,1,0]=.151
        force=torch.zeros(2,1,3)
        reasons,_,_=evaluate_termination(base,base,quat,quat,feet,reference,force,torch.zeros_like(base),config)
        torch.testing.assert_close(reasons['foot_position'],torch.tensor([False,True]))

    def test_absolute_roll_pitch_and_root_speed_termination(self):
        config=SimpleNamespace(base_contact_force_n=1.,base_height_error_m=.2,
                               base_roll_pitch_rad=1.,base_speed_m_s=5.,foot_position_error_m=.7)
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
