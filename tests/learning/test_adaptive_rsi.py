from types import SimpleNamespace as NS
import unittest
import torch
from omegaconf import OmegaConf
from rl_infra.config.schema import Motion, Experiment
from rl_infra.motions.sampling import AdaptiveFrameSampler, TrackingSimilarity, episode_similarity


class RSITests(unittest.TestCase):
    def test_episode_horizon_penalizes_early_failure(self):
        # Same .9 tracking quality: 100/500 steps scores .18, full episode .9.
        score = episode_similarity(torch.tensor([90.,450.]),torch.tensor([100,500]),
                                   torch.tensor([100,500]),500)
        torch.testing.assert_close(score,torch.tensor([.18,.9]))
        sampler = self.sampler(alpha=1.)
        sampler.record(torch.tensor([0,1]),score)
        self.assertGreater(sampler.probabilities()[0],sampler.probabilities()[1])

    def test_staggered_first_episode_uses_available_budget(self):
        # Clock starts at400: budget100, not500; early failure still penalized.
        score = episode_similarity(torch.tensor([90.,45.]),torch.tensor([100,50]),
                                   torch.tensor([500,450]),500)
        torch.testing.assert_close(score,torch.tensor([.9,.45]))

    def test_motion_end_and_episode_timeout_take_shorter_horizon(self):
        score = episode_similarity(torch.tensor([40.,80.,.8]),torch.tensor([50,100,1]),
                                   torch.tensor([50,500,1]),500,
                                   motion_steps=torch.tensor([100,200,0]))
        torch.testing.assert_close(score,torch.tensor([.4,.8,.8]))

    def test_similarity_empty_completed_batch(self):
        result = episode_similarity(torch.empty(0),torch.empty(0,dtype=torch.long),
                                    torch.empty(0,dtype=torch.long),500)
        self.assertEqual(result.numel(),0)

    def sampler(self, layout=4, **overrides):
        values = dict(start_mode='adaptive', bin_length=1, initial_failure=0., alpha=.005, base_temperature=1., uniform_floor_weight=.15)
        values.update(overrides)
        return AdaptiveFrameSampler(layout, 50., NS(**values), 'cpu')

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
        for initial in (-.01,1.01,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                self.sampler(initial_failure=initial)
        for values in (dict(bin_length=0),dict(bin_length=-1),dict(bin_length=1.5),dict(bin_length=True),
                       dict(alpha=0),dict(alpha=2),dict(base_temperature=0),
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
        self.assertEqual(c.rsi.bin_length,5)
        self.assertEqual(c.rsi.initial_failure,0.)

    def test_initial_failure_and_unvisited_bins(self):
        for initial in (0.,.7,1.):
            sampler = self.sampler(initial_failure=initial)
            torch.testing.assert_close(sampler.counts,torch.full((4,),initial))
            torch.testing.assert_close(sampler.probabilities(),torch.full((4,),.25))
            sampler.record(torch.tensor([1]),torch.tensor([.8]))
            expected = torch.full((4,),initial)
            expected[1] = .995*initial+.005*.2
            torch.testing.assert_close(sampler.counts,expected)

    def test_restore_overrides_initial_failure(self):
        source = self.sampler(initial_failure=.7)
        target = self.sampler(initial_failure=0.)
        target.load_state_dict(source.state_dict())
        torch.testing.assert_close(target.counts,source.counts)

    def test_grouped_bin_updates_and_temperature(self):
        import math
        sampler = self.sampler(bin_length=2,alpha=1.)
        sampler.record(torch.tensor([0,1,3]),torch.tensor([.2,.8,.1]))
        torch.testing.assert_close(sampler.counts,torch.tensor([.5,.9]))
        self.assertEqual(sampler.bin_count,2)
        self.assertAlmostEqual(sampler.temperature,1/math.log(3))

    def test_partial_bin_uniform_frames_and_bin_floor(self):
        # 4 frames / 3 frames per bin -> bins [0,1,2], [3].
        torch.manual_seed(42)
        sampler = self.sampler(bin_length=3,uniform_floor_weight=1.)
        draws = sampler.sample(30000)
        fractions = torch.bincount(draws,minlength=4).float()/len(draws)
        torch.testing.assert_close(fractions,torch.tensor([1/6,1/6,1/6,.5]),atol=.015,rtol=0.)
        self.assertEqual(sampler.sample(0).numel(),0)

    def test_bin_larger_than_clip(self):
        sampler = self.sampler(bin_length=100)
        self.assertEqual(sampler.bin_count,1)
        torch.testing.assert_close(sampler.probabilities(),torch.ones(1))
        draws = sampler.sample(1000)
        self.assertEqual(set(draws.tolist()),{0,1,2,3})

    # ---- 多轨迹：RSI 的采样范围 = 所有轨迹的联合帧空间 ----
    def test_multi_clip_bins_do_not_straddle_clips(self):
        # 两条轨迹 4+2 帧、每桶 3 帧 → 桶 [0,1,2] [3] | [4,5]，不跨轨迹成桶。
        sampler = self.sampler(layout=[4, 2], bin_length=3)
        torch.testing.assert_close(sampler.bin_starts, torch.tensor([0, 3, 4]))
        torch.testing.assert_close(sampler.bin_sizes, torch.tensor([3, 1, 2]))
        torch.testing.assert_close(sampler.bin_clips, torch.tensor([0, 0, 1]))
        torch.testing.assert_close(sampler.frame_to_bin, torch.tensor([0, 0, 0, 1, 2, 2]))
        self.assertEqual(sampler.layout, [4, 2])
        self.assertEqual(sampler.frame_count, 6)
        self.assertEqual(sampler.bin_count, 3)

    def test_multi_clip_sampling_covers_every_clip(self):
        # 均匀采样下两条轨迹都必须被抽到，且"帧 → 桶 → 轨迹"三者始终一致。
        torch.manual_seed(0)
        sampler = self.sampler(layout=[5, 7], bin_length=2, uniform_floor_weight=1.)
        draws = sampler.sample(4000)
        self.assertTrue(bool((draws >= 0).all() and (draws < 12).all()))
        self.assertTrue(bool((draws < 5).any()))
        self.assertTrue(bool((draws >= 5).any()))
        torch.testing.assert_close(sampler.bin_clips[sampler.frame_to_bin[draws]],
                                   (draws >= 5).long())

    def test_multi_clip_failures_land_in_their_own_clip(self):
        # 同一批里两条轨迹各有一条失败：计数分别落在自己那半区，互不串桶。
        sampler = self.sampler(layout=[4, 4], bin_length=1, alpha=1.)
        sampler.record(torch.tensor([2, 6]), torch.tensor([.2, .6]))
        torch.testing.assert_close(sampler.counts,
                                   torch.tensor([0., 0., .8, 0., 0., 0., .4, 0.]))

    def test_multi_clip_checkpoint_layout(self):
        source = self.sampler(layout=[4, 4])
        source.record(torch.tensor([1, 6]), torch.tensor([.5, .9]))
        state = source.state_dict()
        self.assertEqual(state['format'], 'binned-rsi-v3')
        self.assertEqual(state['layout'], [4, 4])
        target = self.sampler(layout=[4, 4])
        target.load_state_dict(state)
        torch.testing.assert_close(target.probabilities(), source.probabilities())
        # 轨迹集合或帧数变化必须拒绝恢复（否则桶↔轨迹的对应会错位）。
        for layout in ([4, 3], [8], [2, 2, 4]):
            with self.assertRaises(ValueError):
                self.sampler(layout=layout).load_state_dict(state)

    def test_single_clip_accepts_legacy_v2_checkpoint(self):
        # 兼容旧的单轨迹检查点：v2 的 frame_count 等价于 layout=[frame_count]。
        sampler = self.sampler(layout=4)
        sampler.load_state_dict({'format':'binned-rsi-v2','frame_count':4,'bin_length':1,
                                 'failure_ema':torch.tensor([.1,.2,.3,.4])})
        torch.testing.assert_close(sampler.counts, torch.tensor([.1,.2,.3,.4]))
        with self.assertRaises(ValueError):
            self.sampler(layout=5).load_state_dict({'format':'binned-rsi-v2','frame_count':4,
                                                    'bin_length':1,'failure_ema':torch.zeros(4)})

    def test_checkpoint_rejects_bin_changes_even_same_bin_count(self):
        source = self.sampler(bin_length=4)
        target = self.sampler(bin_length=5)
        with self.assertRaises(ValueError):
            target.load_state_dict(source.state_dict())
        copy = self.sampler(bin_length=4)
        source.record(torch.tensor([0,3]),torch.tensor([.1,.3]))
        copy.load_state_dict(source.state_dict())
        torch.testing.assert_close(copy.probabilities(),source.probabilities())

    def test_hydra_bin_length_override(self):
        from pathlib import Path
        from rl_infra.config.runtime import compose_experiment
        root = Path(__file__).resolve().parents[2]
        config = compose_experiment(root,['rsi.bin_length=25','rsi.initial_failure=0.7']).config
        self.assertEqual(config.rsi.bin_length,25)
        self.assertEqual(config.rsi.initial_failure,.7)

    def test_tracking_marker_not_name_whitelist(self):
        c = NS(kind='zest',scale_by_dt=True,terms={
            'keybody_tracking':NS(weight=2.,tracking=True),'root_pose_tracking':NS(weight=.6,tracking=True),
            'feet_air_time':NS(weight=2.5,tracking=False)})
        parts = {'keybody_tracking':torch.tensor([.04,0.]),
                 'root_pose_tracking':torch.tensor([.012,0.]),
                 'feet_air_time':torch.tensor([-1.,-1.])}
        torch.testing.assert_close(TrackingSimilarity(c,.02)(parts),torch.tensor([1.,0.]))
