# Archived: retired grouped/initialization DR contract.
"""Reset safety, rejection semantics and real training-asset geometry checks."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from sim2real.config.runtime import compose_experiment
from sim2real.tasks.reset_noise import ResetGeometry, sample_joint_positions, noise_amplitude

ROOT = Path(__file__).resolve().parents[2]


class SamplingTests(unittest.TestCase):
    def test_curriculum_boundaries(self):
        c = compose_experiment(ROOT,['experiment=keyframe_kuabu']).config
        for iteration, amplitude in [(0,0.),(499,0.),(500,0.),(1250,.01),(2000,.02),(3000,.02)]:
            self.assertAlmostEqual(noise_amplitude(c.randomization.reset,c.curriculum,iteration),amplitude)
        disabled = compose_experiment(ROOT,['experiment=keyframe_kuabu','curriculum=disabled']).config
        self.assertEqual(noise_amplitude(disabled.randomization.reset,disabled.curriculum,0),.02)

    def setUp(self):
        self.config = SimpleNamespace(max_attempts=5, joint_position_rad=.02)
        self.reference = torch.zeros(20,12)

    def test_bounded_reproducible_nonmutating(self):
        def sample():
            torch.manual_seed(8)
            return sample_joint_positions(self.reference, -.5, .5, self.config,
                                          lambda q: torch.ones(len(q), dtype=torch.bool))
        result, fallback = sample()
        self.assertTrue(bool((result.abs() <= .02).all()))
        self.assertTrue(bool((result != 0).any()))
        self.assertFalse(bool(fallback.any()))
        torch.testing.assert_close(result, sample()[0])
        torch.testing.assert_close(self.reference, torch.zeros_like(self.reference))

    def test_retries_and_fallback(self):
        calls = []
        def valid(q):
            calls.append(q.clone())
            # Reference allowed; reject every perturbed proposal.
            return (q == 0).all(-1)
        result, fallback = sample_joint_positions(self.reference,-1,1,self.config,valid)
        self.assertEqual(len(calls), 6)
        self.assertTrue(bool(fallback.all()))
        torch.testing.assert_close(result,self.reference)

    def test_invalid_reference_fails_closed(self):
        with self.assertRaisesRegex(ValueError, 'Unsafe reference'):
            sample_joint_positions(self.reference,-1,1,self.config,lambda q: torch.zeros(len(q),dtype=torch.bool))

    def test_joint_limits_reject_not_clip(self):
        result, fallback = sample_joint_positions(self.reference,0,0,self.config,
                                                  lambda q: torch.ones(len(q),dtype=torch.bool))
        self.assertTrue(bool(fallback.all()))
        torch.testing.assert_close(result,self.reference)


class GeometryTests(unittest.TestCase):
    def synthetic(self, kind, half, z, rotation=None, second=None):
        checker = ResetGeometry.__new__(ResetGeometry)
        p = torch.tensor([[0.,0.,z]])
        r = torch.eye(3)[None] if rotation is None else rotation
        shapes = [(p,r,kind,torch.tensor(half))]
        if second is not None:
            shapes.append((torch.tensor([second]),r,kind,torch.tensor(half)))
        checker.geometry = lambda *args: shapes
        checker.pairs = [(0,1)] if second is not None else []
        return checker.valid(torch.zeros(1,3),torch.tensor([[1.,0.,0.,0.]]),torch.zeros(1,1),0.,.001).item()

    def test_ground_uses_shape_radius_not_center(self):
        self.assertFalse(self.synthetic('sphere',[.022]*3,.01))
        self.assertTrue(self.synthetic('sphere',[.022]*3,.022))
        self.assertTrue(self.synthetic('sphere',[.022]*3,.0215))
        self.assertFalse(self.synthetic('box',[.01,.02,.1],.05))

    def test_rotated_cylinder_ground_support(self):
        self.assertFalse(self.synthetic('cylinder',[.02,.02,.1],.05))
        r = torch.tensor([[[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]])
        self.assertTrue(self.synthetic('cylinder',[.02,.02,.1],.05,r))

    def test_capsule_ground_support(self):
        self.assertFalse(self.synthetic('capsule',[.02,.02,.12],.11))
        self.assertTrue(self.synthetic('capsule',[.02,.02,.12],.12))
        r = torch.tensor([[[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]])
        self.assertTrue(self.synthetic('capsule',[.02,.02,.12],.02,r))

    def test_self_overlap_and_separation(self):
        self.assertFalse(self.synthetic('box',[.1]*3,1.,second=[.15,0.,1.]))
        self.assertTrue(self.synthetic('box',[.1]*3,1.,second=[.21,0.,1.]))

    def test_real_assets_all_reference_frames_and_samples(self):
        torch.set_num_threads(1)
        urdf = ROOT/'assets/robots/go2/isaaclab/urdf/go2_description.urdf'
        config = compose_experiment(ROOT,['experiment=keyframe_kuabu']).config.randomization.reset
        self.assertTrue(config.enabled)
        self.assertEqual(config.max_attempts,5)
        for name in ('side_step_keyframe','side_step_keyframe_opposite'):
            with np.load(ROOT/f'assets/motions/{name}/motion.npz') as arrays:
                checker = ResetGeometry(urdf,'base',arrays['joint_names'].tolist())
                base = arrays['body_names'].tolist().index('base')
                p = checker.tensor(arrays['body_pos_w'][:,base])
                quat = checker.tensor(arrays['body_quat_w'][:,base])
                q = checker.tensor(arrays['joint_pos'])
            valid = lambda candidate: checker.valid(p,quat,candidate,0.,config.penetration_tolerance_m,True)
            self.assertTrue(bool(valid(q).all()))
            torch.manual_seed(21)
            result, fallback = sample_joint_positions(q,-10,10,config,valid)
            self.assertTrue(bool(valid(result).all()))
            self.assertTrue(bool(((result-q).abs() <= .020001).all()))
            self.assertTrue(bool((~fallback).any()))
            torch.testing.assert_close(result[fallback],q[fallback])
            lowered = p.clone()
            lowered[:,2] -= .1
            self.assertFalse(bool(checker.valid(lowered,quat,q,0.,.001,True).all()))

    def test_hydra_validation_and_disable(self):
        for override in ('randomization.reset.joint_position_rad=-1',
                         'randomization.reset.penetration_tolerance_m=-1',
                         'randomization.reset.max_attempts=0'):
            with self.assertRaises(ValueError):
                compose_experiment(ROOT,['experiment=keyframe_kuabu',override])
        config = compose_experiment(ROOT,['experiment=keyframe_kuabu','randomization.reset.enabled=false']).config
        self.assertFalse(config.randomization.reset.enabled)


if __name__ == '__main__':
    unittest.main()
