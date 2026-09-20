from pathlib import Path
import unittest

from sim2real.config.runtime import compose_experiment, ConfigurationError

ROOT = Path(__file__).resolve().parents[2]


class CollectionTests(unittest.TestCase):
    def test_shared_profile_overrides_dr_without_changing_policy_or_reward(self):
        for experiment in ['default']:
            with self.subTest(experiment=experiment):
                c = compose_experiment(ROOT, ['experiment='+experiment, 'validation/collection=go2_nominal']).config
                self.assertTrue(c.collection.enabled)
                self.assertFalse(c.randomization.enabled)
                self.assertFalse(c.randomization.capability.enabled)
                self.assertEqual(c.train.num_envs, 1)
                self.assertEqual(c.train.resume_mode, 'none')
                self.assertIsNone(c.train.checkpoint)
                self.assertEqual(c.collection.policy_every_steps, 1)
        baseline = compose_experiment(ROOT).config
        self.assertFalse(baseline.collection.enabled)
        self.assertEqual(baseline.train.num_envs, 4096)
        self.assertFalse(baseline.randomization.capability.enabled)
        self.assertEqual(c.observation,baseline.observation)
        self.assertEqual(c.reward,baseline.reward)

    def test_backend_choice_and_invalid_nominal_settings(self):
        for backend in ['isaaclab', 'sdk_sim2sim', 'real']:
            c = compose_experiment(ROOT, ['validation/collection=go2_nominal', 'collection.backend='+backend]).config
            self.assertEqual(c.collection.backend, backend)
        for override in ['collection.backend=unknown', 'collection.duration_s=-1',
                         'collection.missing_value=zero', 'collection.policy_every_steps=2',
                         'collection.robot_interface_id=other', 'randomization.enabled=true',
                         'randomization.capability.enabled=true', 'collection.signal_groups=[timing]']:
            with self.subTest(override=override), self.assertRaises(ConfigurationError):
                compose_experiment(ROOT, ['validation/collection=go2_nominal', override])
