"""Check actual periodic references against training and NumPy playback actions."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from rl_infra.config.experiment import compose_experiment
from rl_infra.environment.motion.validation import inspect_motion
from rl_infra.environment.motion.loop import effective_loop, runtime_reference_arrays
from rl_infra.learning.action.numpy import action_target as numpy_target
from rl_infra.learning.action.tensor import action_target
from rl_infra.policy.contract import interface

ROOT = Path(__file__).resolve().parents[2]


class ActionTargetLimitsTests(unittest.TestCase):
    def test_actual_reference_respects_current_clipping_contract(self):
        c = compose_experiment(ROOT, ['motion.bundle=assets/motions/panda_walk_roll08',
                                      'motion.loop_mode=manifest']).config
        motion = inspect_motion(ROOT / c.motion.bundle)
        arrays = runtime_reference_arrays(motion, effective_loop(motion, c.motion.loop_mode, c.motion.loop_stationary_s))
        reference = arrays['joint_pos'].copy()
        asset = json.loads((ROOT / c.sim.robot.models.isaaclab.asset_manifest).read_text())
        names = arrays['joint_names'].tolist()
        lower = np.array([asset['joints'][n]['lower'] for n in names], dtype=np.float32)
        upper = np.array([asset['joints'][n]['upper'] for n in names], dtype=np.float32)
        center = (lower + upper) / 2
        half = (upper - lower) / 2 * c.robot.soft_joint_limit_factor
        lower, upper = center - half, center + half
        self.assertEqual(reference.shape[1],12)
        self.assertFalse(c.action.clip_target_to_limits)
        self.assertIn('joint_position_limit', c.reward.terms)
        self.assertIn('raw_action_limits', c.reward.terms)
        zeros = np.zeros_like(reference)
        expected = reference
        np.testing.assert_array_equal(numpy_target(zeros, reference, c.action, lower, upper), expected)
        actual = action_target(torch.from_numpy(zeros), torch.from_numpy(reference), c.action,
                               torch.from_numpy(lower), torch.from_numpy(upper))
        torch.testing.assert_close(actual, torch.from_numpy(expected), rtol=0, atol=0)
        metadata = interface(c, names)['action']
        self.assertFalse(metadata['clip_target_to_limits'])
        self.assertEqual(metadata['order'], ['scale','add_endpoint_reference'])

    def test_default_direct_action_is_not_clipped_or_squashed(self):
        c = compose_experiment(ROOT).config
        self.assertEqual(c.action.squash, 'none')
        self.assertIsNone(c.action.clip)
        raw = np.array([[10.,-10.]], dtype=np.float32)
        ref = np.array([[.5,-.5]], dtype=np.float32)
        expected = ref + c.action.scale * raw
        np.testing.assert_allclose(numpy_target(raw,ref,c.action,-1,1),expected)
        torch.testing.assert_close(action_target(torch.from_numpy(raw),torch.from_numpy(ref),c.action,-1,1),
                                   torch.from_numpy(expected))

    def test_explicit_clipped_and_unclipped_residual_parity(self):
        raw = np.array([[100., -100.]], dtype=np.float32)
        ref = np.array([[.95, -.95]], dtype=np.float32)
        lower, upper = np.array([-1., -1.], dtype=np.float32), np.array([1., 1.], dtype=np.float32)
        config = SimpleNamespace(squash='tanh', clip=None, scale=.5)
        for enabled in [True, False]:
            config.clip_target_to_limits = enabled
            expected = np.array([[1., -1.]] if enabled else [[1.45, -1.45]], dtype=np.float32)
            np.testing.assert_allclose(numpy_target(raw, ref, config, lower, upper), expected)
            torch.testing.assert_close(action_target(torch.from_numpy(raw), torch.from_numpy(ref), config,
                                                     torch.from_numpy(lower), torch.from_numpy(upper)), torch.from_numpy(expected))
        config.clip = .2
        np.testing.assert_allclose(numpy_target(raw, ref, config, lower, upper), [[1.05, -1.05]], rtol=1e-6)

    def test_nonfinite_raw_is_still_rejected(self):
        config = SimpleNamespace(squash='tanh', clip=None, scale=.5, clip_target_to_limits=False)
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            numpy_target(np.array([np.nan]), np.zeros(1), config, -1, 1)
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            action_target(torch.tensor([float('nan')]), torch.zeros(1), config, -1, 1)
