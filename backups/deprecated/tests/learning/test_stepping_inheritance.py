# Archived historical reward/observation contract; not part of active runtime.
"""Original stepping observation ordering, anchor transforms and adaptive phases."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from sim2real.config.runtime import compose_experiment
from sim2real.motions.sampling import AdaptiveFrameSampler
from sim2real.policy.tensor import History, anchor_errors, interface

ROOT = Path(__file__).resolve().parents[2]


class InheritanceTests(unittest.TestCase):
    def test_dimensions_terms_and_network(self):
        c = compose_experiment(ROOT,['experiment=keyframe_kuabu']).config
        names = list(c.observation.joint_position_offsets)
        spec = interface(c,names)
        self.assertEqual(spec['observations']['actor']['dimension'],690)
        self.assertEqual(spec['observations']['critic']['dimension'],723)
        self.assertEqual(c.observation.future_reference_steps,5)
        self.assertEqual(c.observation.history_length,10)
        self.assertEqual([term['name'] for term in spec['observations']['actor']['current_terms']],
                         ['motion_command','future_motion_command','motion_anchor_orientation'])
        self.assertNotIn('motion_command',[term['name'] for term in spec['observations']['actor']['history_terms']])
        self.assertEqual(spec['history']['layout'],'term_major')
        self.assertEqual(c.network.actor_hidden_dims,[512,256,128])
        self.assertEqual(c.network.critic_hidden_dims,[512,256,128])
        self.assertEqual(c.motion.start_mode,'adaptive')
        self.assertEqual(c.observation.joint_position_offsets['RL_thigh_joint'],1.)
        self.assertEqual(c.observation.joint_position_offsets['FR_hip_joint'],-.1)

        boss = compose_experiment(ROOT,['experiment=jumping_jack_boss']).config
        boss_spec = interface(boss,names)
        self.assertEqual(boss_spec['observations']['actor']['dimension'],336)
        self.assertEqual(boss.observation.future_reference_steps,0)
        self.assertEqual(boss.observation.history_length,4)

    def test_term_history_and_partial_reset(self):
        h = History(2,2,3,'cpu','oldest_first','repeat_first','term_major',[2,1])
        first = torch.tensor([[1.,2.,3.],[10.,20.,30.]])
        torch.testing.assert_close(h.push(first),torch.tensor([[1.,2.,1.,2.,3.,3.],[10.,20.,10.,20.,30.,30.]]))
        h.reset(torch.tensor([0]))
        second = first+1
        torch.testing.assert_close(h.push(second),torch.tensor([[2.,3.,2.,3.,4.,4.],[10.,20.,11.,21.,30.,31.]]))

    def test_anchor_orientation_six_dimensions_and_position(self):
        q = torch.tensor([[2**-.5,0.,0.,2**-.5]])
        identity = torch.tensor([[1.,0.,0.,0.]])
        p,ori = anchor_errors(torch.zeros(1,3),q,torch.tensor([[1.,0.,0.]]),identity)
        torch.testing.assert_close(p,torch.tensor([[0.,-1.,0.]]),atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(ori,torch.tensor([[0.,1.,-1.,0.,0.,0.]]),atol=1e-6,rtol=1e-6)
        _,same = anchor_errors(torch.zeros(1,3),q,torch.zeros(1,3),-q)
        torch.testing.assert_close(same,torch.tensor([[1.,0.,0.,1.,0.,0.]]),atol=1e-6,rtol=1e-6)

    def sampler(self, frames=141):
        return AdaptiveFrameSampler(frames,50.,SimpleNamespace(start_mode='adaptive',alpha=.005,
            base_temperature=1.,uniform_floor_weight=.15),'cpu')

    def test_failure_ema_and_uniform_floor(self):
        sampler = self.sampler()
        self.assertEqual(sampler.bin_count,141)
        torch.testing.assert_close(sampler.probabilities(),torch.full((141,),1/141))
        sampler.record(torch.full((1000,),90),torch.zeros(1000))
        expected = torch.zeros(141)
        expected[90] = .005
        torch.testing.assert_close(sampler.counts,expected)
        self.assertGreater(float(sampler.probabilities()[90]),1/141)
        self.assertTrue(bool((sampler.probabilities()>=.15/141).all()))
        sampler.record(torch.tensor([1,140]),torch.ones(2))
        # Unvisited frames do not decay.
        torch.testing.assert_close(sampler.counts,expected)
        sampler.record(torch.tensor([90]),torch.ones(1))
        expected[90] *= .995
        torch.testing.assert_close(sampler.counts,expected)

    def test_sampling_bounds_reproducibility_and_temperature(self):
        import math
        sampler = self.sampler(frames=3)
        sampler.counts.copy_(torch.tensor([0.,0.,1.]))
        expected = .85*torch.softmax(sampler.counts*math.log(4),dim=0)+.15/3
        torch.testing.assert_close(sampler.probabilities(),expected)
        torch.manual_seed(99)
        frames = sampler.sample(2000)
        self.assertGreaterEqual(int(frames.min()),0)
        self.assertLessEqual(int(frames.max()),2)
        torch.manual_seed(99)
        torch.testing.assert_close(frames,sampler.sample(2000))


if __name__ == '__main__':
    unittest.main()
