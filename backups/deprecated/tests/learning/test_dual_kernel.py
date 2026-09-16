# Archived historical reward/observation contract; not part of active runtime.
from pathlib import Path
import unittest
import torch
from sim2real.config.runtime import compose_experiment
from sim2real.mdp.stepping_legacy import tracking_kernel, validate_config

ROOT = Path(__file__).resolve().parents[2]


class DualKernelTests(unittest.TestCase):
    def test_candidate_and_legacy_are_isolated(self):
        old = compose_experiment(ROOT, ['experiment=kuabu_freebase_stepping', 'reward=stepping_legacy']).config
        new = compose_experiment(ROOT, ['experiment=kuabu_freebase_stepping',
                                        'reward=stepping_dual_kernel']).config
        validate_config(new.reward)
        for name in old.reward.terms:
            self.assertEqual(old.reward.terms[name].weight, new.reward.terms[name].weight)
            if name not in ('base_position', 'base_orientation', 'foot_position'):
                self.assertEqual(old.reward.terms[name], new.reward.terms[name])
            else:
                self.assertNotIn('std_wide', old.reward.terms[name].parameters)
                p = new.reward.terms[name].parameters
                error = torch.tensor([0., p.std**2, 4*p.std**2])
                expected = .8*torch.exp(-error/p.std**2)+.2*torch.exp(-error/p.std_wide**2)
                torch.testing.assert_close(tracking_kernel(error, p), expected)
                self.assertEqual(tracking_kernel(error, p)[0].item(), 1.)

    def test_invalid_width_and_mix(self):
        for key, value in [('std_wide', .04), ('wide_mix', 1.1), ('wide_mix', -0.1)]:
            with self.assertRaises(ValueError):
                compose_experiment(ROOT, ['experiment=kuabu_freebase_stepping',
                    'reward=stepping_dual_kernel', f'reward.terms.base_position.parameters.{key}={value}'])
