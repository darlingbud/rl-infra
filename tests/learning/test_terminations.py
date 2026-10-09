"""CPU checks of current local-foot and absolute-tilt failure semantics."""
from pathlib import Path
import unittest
import torch
from rl_infra.config.runtime import compose_experiment
from rl_infra.tasks.mimic import evaluate_termination


class TerminationTests(unittest.TestCase):
    def setUp(self):
        self.config = compose_experiment(Path(__file__).resolve().parents[2],
                                         []).config.task
        self.pos = torch.zeros(2,3)
        self.quat = torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]])
        self.feet = torch.zeros(2,4,3)
        self.force = torch.zeros(2,1,3)

    def evaluate(self, pos=None, quat=None, feet=None):
        reasons, _, _ = evaluate_termination(self.pos if pos is None else pos, self.pos,
                          self.quat if quat is None else quat, self.quat,
                          self.feet if feet is None else feet, self.feet,
                          self.force, torch.zeros_like(self.pos), self.config)
        return torch.stack(list(reasons.values())).any(0).tolist()

    def test_current_contact_and_boundary(self):
        self.assertEqual(self.config.base_contact_force_n, 1.)
        self.force[0,0,0] = 1.01
        self.force[1,0,0] = 1.
        self.assertEqual(self.evaluate(), [True,False])

    def test_vertical_error_uses_reference_position_distance(self):
        self.assertEqual(self.evaluate(), [False,False])
        # Termination is on the z component: only height errors beyond 0.25 m fail.
        pos = self.pos.clone()
        pos[:,2] = torch.tensor([-.26,.09])
        self.assertEqual(self.evaluate(pos=pos, feet=self.feet+pos[:,None,:]), [True,False])
        pos[:,2] = torch.tensor([-.25,.25])
        self.assertEqual(self.evaluate(pos=pos, feet=self.feet+pos[:,None,:]), [False,False])

    def test_any_foot_full_xyz_error(self):
        feet = self.feet.clone()
        feet[0,2,:2] = torch.tensor([.049,.065])
        feet[1,1,0] = .08
        self.assertEqual(self.evaluate(feet=feet), [True,False])

    def test_relative_yaw_and_independent_absolute_roll(self):
        quat = self.quat.clone()
        # Reference-relative yaw fails, but matching reference yaw does not.
        # Absolute roll still fails even when the reference shares that roll.
        quat[0] = torch.tensor([2**-.5,2**-.5,0.,0.])
        quat[1] = torch.tensor([0.,0.,0.,1.])
        self.assertEqual(self.evaluate(quat=quat), [True,True])
        self.quat.copy_(quat)
        self.assertEqual(self.evaluate(), [True,False])


if __name__ == '__main__':
    unittest.main()
