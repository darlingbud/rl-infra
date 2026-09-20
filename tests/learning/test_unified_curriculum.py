from copy import deepcopy
from pathlib import Path
import unittest
from omegaconf import OmegaConf
import torch
from sim2real.curricula.unified import GateAccumulator, UnifiedCurriculum


class UnifiedCourseTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        from sim2real.config.runtime import compose_experiment
        self.config = OmegaConf.to_container(compose_experiment(root).config.randomization.capability,resolve=True)
        # Course mechanics are exercised directly; the shipped default now
        # disables the course so DR starts at full strength.
        self.config['enabled'] = True

    def counts(self, samples=100, within=95, episodes=100, successes=95):
        return dict(samples=samples,within={n:within for n in self.config['passing']['error_gates']},
                    episodes=episodes,successes=successes)

    def test_window_upgrade_and_reset(self):
        course = UnifiedCurriculum(self.config)
        for _ in range(19):
            self.assertFalse(course.observe(self.counts())['upgraded'])
        event = course.observe(self.counts())
        self.assertTrue(event['upgraded'])
        self.assertEqual(course.strength,.05)
        self.assertEqual(len(course.window),0)
        self.assertFalse(course.observe(self.counts())['upgraded'])

    def test_weight_counts_not_iteration_means(self):
        self.config['passing']['window_iterations'] = 2
        course = UnifiedCurriculum(self.config)
        course.observe(self.counts(10000,10000,100,100))
        # Unweighted per-iteration mean would be 50%, but pooled fraction is >99%.
        self.assertTrue(course.observe(self.counts(1,0,1,1))['upgraded'])

    def test_each_gate_and_episode_success_required(self):
        self.config['passing']['window_iterations'] = 1
        course = UnifiedCurriculum(self.config)
        bad = self.counts()
        bad['within']['base_position_error_m'] = 94
        self.assertFalse(course.observe(bad)['upgraded'])
        self.assertFalse(course.observe(self.counts(successes=94))['upgraded'])
        self.assertFalse(course.observe(self.counts(episodes=0,successes=0))['upgraded'])

    def test_empty_iteration_blocks_upgrade(self):
        self.config['passing']['window_iterations'] = 2
        course = UnifiedCurriculum(self.config)
        course.observe(self.counts(0,0,0,0))
        self.assertFalse(course.observe(self.counts())['upgraded'])
        self.assertTrue(course.observe(self.counts())['upgraded'])

    def test_max_level_and_disabled(self):
        self.config['passing']['window_iterations'] = 1
        course = UnifiedCurriculum(self.config)
        for _ in range(20):
            self.assertTrue(course.observe(self.counts())['upgraded'])
        self.assertEqual(course.strength,1.)
        self.assertFalse(course.observe(self.counts())['upgraded'])
        self.config['enabled'] = False
        self.assertFalse(UnifiedCurriculum(self.config).observe(self.counts())['upgraded'])

    def test_resume_and_reject_old_state(self):
        course = UnifiedCurriculum(self.config)
        for _ in range(25):
            course.observe(self.counts())
        resumed = UnifiedCurriculum(self.config)
        resumed.load_state_dict(course.state_dict())
        self.assertEqual(resumed.state_dict(),course.state_dict())
        for _ in range(15):
            self.assertEqual(resumed.observe(self.counts()),course.observe(self.counts()))
        with self.assertRaises(ValueError):
            resumed.load_state_dict({'levels':{'c1':.2}})

    def test_terminal_and_nonfinite_counts(self):
        acc = GateAccumulator(self.config['passing'],'cpu')
        acc.add({'foot_position_max_m':torch.tensor([.04,.1,float('nan')]),
                 'base_position_error_m':torch.tensor([.01,.04,.04]),
                 'base_orientation_error_rad':torch.tensor([.01,.04,.04])},
                torch.tensor([False,True,True]),torch.tensor([True,False,True]))
        counts = acc.drain()
        self.assertEqual(counts,dict(samples=3,within={'foot_position_max_m':1,'base_position_error_m':3,'base_orientation_error_rad':3},
                                     episodes=3,successes=1))
        self.assertEqual(acc.drain()['samples'],0)

    def test_invalid_counts(self):
        course = UnifiedCurriculum(self.config)
        bad = self.counts(within=101)
        with self.assertRaises(ValueError):
            course.observe(bad)
        self.assertEqual(len(course.window),0)
