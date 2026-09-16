from types import SimpleNamespace as NS
import unittest
import torch
from omegaconf import OmegaConf
from sim2real.config.schema import Motion, Experiment
from sim2real.motions.sampling import AdaptiveFrameSampler, TrackingSimilarity


class RSITests(unittest.TestCase):
    def sampler(self, **overrides):
        values = dict(start_mode='adaptive', alpha=.005, base_temperature=1., uniform_floor_weight=.15)
        values.update(overrides)
        return AdaptiveFrameSampler(4, 50., NS(**values), 'cpu')

    def test_duplicate_mean_and_empty_batch(self):
        a, b = self.sampler(), self.sampler()
        a.record(torch.tensor([2,2]), torch.tensor([.2,.8]))
        b.record(torch.tensor([2]), torch.tensor([.5]))
        torch.testing.assert_close(a.counts,b.counts)
        b.record(torch.empty(0,dtype=torch.long),torch.empty(0))
        torch.testing.assert_close(a.counts,b.counts)
        self.assertAlmostEqual(a.counts[2].item(),.0025)

    def test_empty_episode_batch_does_not_allocate_histograms(self):
        from unittest.mock import patch
        sampler = self.sampler()
        with patch('torch.zeros_like',side_effect=AssertionError('empty batch allocated')), \
             patch('torch.bincount',side_effect=AssertionError('empty batch counted')):
            sampler.record(torch.empty(0,dtype=torch.long),torch.empty(0))

    def test_probability_bounds(self):
        a = self.sampler()
        a.counts.copy_(torch.tensor([0.,.5,1.,0.]))
        p = a.probabilities()
        self.assertAlmostEqual(p.sum().item(),1.)
        self.assertTrue(bool((p >= .15/4).all()))
        self.assertGreater(p[2],p[1])
        one = AdaptiveFrameSampler(1,50.,a.config,'cpu')
        torch.testing.assert_close(one.probabilities(),torch.ones(1))

    def test_invalid_config(self):
        for values in (dict(alpha=0),dict(alpha=2),dict(base_temperature=0),
                       dict(base_temperature=float('nan')),dict(uniform_floor_weight=1.1)):
            with self.assertRaises(ValueError):
                self.sampler(**values)

    def test_checkpoint_restores_probabilities_and_validates_values(self):
        source,target = self.sampler(),self.sampler()
        source.record(torch.tensor([1,3]),torch.tensor([.1,.8]))
        state = source.state_dict()
        target.load_state_dict(state)
        torch.testing.assert_close(source.probabilities(),target.probabilities())
        source.counts.zero_()
        self.assertGreater(target.counts.sum().item(),0.)
        state['failure_ema'][0] = float('nan')
        with self.assertRaises(ValueError):
            target.load_state_dict(state)

    def test_similarity_excludes_other_rewards_and_dt(self):
        c = NS(kind='zest',scale_by_dt=True,terms={
            'base_position':NS(weight=2.,tracking=True),'joint_position':NS(weight=1.,tracking=True),
            'survival':NS(weight=100.,tracking=False),'action_smoothness':NS(weight=-100.,tracking=False)})
        for dt in (.02,1.):
            components = {k:torch.tensor([v])*dt for k,v in dict(
                base_position=1.,joint_position=1.,survival=100.,action_smoothness=-100.).items()}
            torch.testing.assert_close(TrackingSimilarity(c,dt)(components),torch.tensor([2/3]))

    def test_reject_legacy_motion_rsi(self):
        from omegaconf.errors import ConfigKeyError
        with self.assertRaises(ConfigKeyError):
            OmegaConf.merge(OmegaConf.structured(Motion),{'rsi':{'start_mode':'random'}})
        with self.assertRaises(ConfigKeyError):
            OmegaConf.merge(OmegaConf.structured(Motion),{'start_mode':'first'})

    def test_default_yaml_matches_schema(self):
        from pathlib import Path
        path = Path(__file__).resolve().parents[2]/'configs/learning/rsi/default.yaml'
        c = OmegaConf.merge(OmegaConf.structured(Experiment),{'rsi':OmegaConf.load(path)})
        self.assertEqual(c.rsi.alpha,.005)
        self.assertEqual(c.rsi.uniform_floor_weight,.15)
        self.assertEqual(c.rsi.start_mode,'adaptive')

    def test_tracking_marker_not_name_whitelist(self):
        c = NS(kind='zest',scale_by_dt=True,terms={
            'keybody_tracking':NS(weight=2.,tracking=True),'root_pose_tracking':NS(weight=.6,tracking=True),
            'feet_air_time':NS(weight=2.5,tracking=False)})
        parts = {'keybody_tracking':torch.tensor([.04,0.]),
                 'root_pose_tracking':torch.tensor([.012,0.]),
                 'feet_air_time':torch.tensor([-1.,-1.])}
        torch.testing.assert_close(TrackingSimilarity(c,.02)(parts),torch.tensor([1.,0.]))
