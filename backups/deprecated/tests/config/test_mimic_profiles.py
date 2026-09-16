"""Archived TWIST/legacy experiment profiles, replaced by the single default contract."""
from pathlib import Path
import unittest

from omegaconf import OmegaConf

from sim2real.config.runtime import compose_experiment
from sim2real.curricula.capability import passes_capability_thresholds


ROOT = Path(__file__).resolve().parents[2]


class MimicProfilesTests(unittest.TestCase):
    def test_bst_only_changes_motion_and_identity(self):
        a = OmegaConf.to_container(compose_experiment(ROOT,
            ['experiment=kaihetiao0915_mimic_dr']).config, resolve=True)
        b = OmegaConf.to_container(compose_experiment(ROOT,
            ['experiment=bst_cross_leg_wbto_mimic_dr']).config, resolve=True)
        self.assertEqual(b['motion']['bundle'], 'assets/motions/bst_cross_leg_wbto')
        for c in (a, b):
            c.pop('name')
            c['motion'].pop('bundle')
            c['randomization']['capability'].pop('name')
        self.assertEqual(a, b)

    def test_kaihetiao_starts_at_zero_dr_with_curriculum_enabled(self):
        c = compose_experiment(ROOT, ['experiment=kaihetiao0915_mimic_dr']).config
        self.assertTrue(c.randomization.enabled)
        self.assertTrue(c.randomization.capability.enabled)
        self.assertFalse(c.randomization.ramp.enabled)
        self.assertEqual(dict(c.randomization.levels), dict(c1=0., c2=0., c3=0., c4=0.))
        self.assertEqual(c.randomization.level, 0.)
        self.assertEqual(c.train.resume_mode, 'none')
        self.assertEqual(c.train.iterations, 10000)
        self.assertEqual(c.motion.bundle, 'assets/motions/kaihe0915')
        self.assertEqual((c.robot.stiffness, c.robot.damping), (50., 4.))

    def test_profiles_and_gate(self):
        c = compose_experiment(ROOT, ['experiment=kaihe0915_feet_only',
            'reward=mimic_reward', 'task=mimic_termination',
            'capability=mimic_curriculum']).config
        self.assertEqual(c.reward.kind, 'twist_mimic')
        self.assertEqual(c.robot.stiffness, 50.)
        self.assertEqual(c.robot.damping, 4.)
        self.assertEqual(c.reward.terms.keybody_tracking.parameters.scale, 100.)
        self.assertEqual(c.task.foot_metric_frame, 'heading')
        self.assertEqual(c.task.foot_error_frame, 'base')
        self.assertEqual(c.task.foot_position_error_m, .15)
        self.assertEqual(c.task.base_height_error_m, .1)
        self.assertIsNone(c.task.base_position_error_m)
        self.assertIsNone(c.task.base_orientation_error_rad)
        self.assertTrue(c.task.terminate_at_motion_end)
        passing = OmegaConf.to_container(c.randomization.capability.passing)
        self.assertEqual(passing['window_iterations'], 20)
        self.assertIsNone(passing['tracking_error_max'])
        self.assertEqual(passing['metric_max'], {'foot_rms': .02})
        good = {'success_rate': .95, 'foot_rms': .02, 'tracking_error': 100.}
        self.assertTrue(passes_capability_thresholds(good, passing))
        self.assertFalse(passes_capability_thresholds(dict(good, foot_rms=.0201), passing))
        self.assertFalse(passes_capability_thresholds(dict(good, success_rate=.949), passing))
        self.assertEqual(dict(c.randomization.capability.level_step),
                         dict(c1=.2, c2=.2, c3=.2, c4=.2))

    def test_unrelated_experiment_keeps_legacy_profiles(self):
        c = compose_experiment(ROOT, ['experiment=zuoyou_kuabu_wbto_dr_privileged']).config
        self.assertEqual(c.reward.kind, 'stepping_legacy')
        self.assertEqual(c.robot.stiffness, 40.)
        self.assertEqual(c.robot.damping, .5)
        self.assertEqual(c.task.foot_metric_frame, 'world')
        self.assertEqual(c.randomization.capability.passing.tracking_error_max, .08)
