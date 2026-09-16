"""CPU checks of current local-foot and absolute-tilt failure semantics."""
from pathlib import Path
import unittest
import torch
from sim2real.config.runtime import compose_experiment
from sim2real.tasks.mimic import evaluate_termination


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

    def test_reference_height_not_absolute_height(self):
        self.assertEqual(self.evaluate(), [False,False])
        pos = self.pos.clone()
        pos[:,2] = torch.tensor([-.151,.15])
        self.assertEqual(self.evaluate(pos=pos, feet=self.feet+pos[:,None,:]), [True,False])

    def test_any_foot_full_xyz_error(self):
        feet = self.feet.clone()
        feet[0,2,:2] = torch.tensor([.091,.12])
        feet[1,1,:2] = torch.tensor([.09,.12])
        self.assertEqual(self.evaluate(feet=feet), [True,False])

    def test_absolute_roll_not_reference_tilt_or_yaw(self):
        quat = self.quat.clone()
        # Absolute roll fails even if the reference shares that roll; yaw is free.
        quat[0] = torch.tensor([2**-.5,2**-.5,0.,0.])
        quat[1] = torch.tensor([0.,0.,0.,1.])
        self.assertEqual(self.evaluate(quat=quat), [True,False])
        self.quat.copy_(quat)
        self.assertEqual(self.evaluate(), [True,False])


if __name__ == '__main__':
    unittest.main()
