from pathlib import Path
import unittest
import torch
from rl_infra.tasks.actuator import torque_limit
from rl_infra.learning.foot_amplitude import FootAmplitude
from rl_infra.config.runtime import compose_experiment

ROOT = Path(__file__).resolve().parents[2]


class MimicTests(unittest.TestCase):
    def test_directional_envelope(self):
        v = torch.tensor([0.,10.,10.,13.5,21.75,30.,40.])
        e = torch.tensor([10.,10.,-10.,10.,10.,10.,10.])
        actual = torque_limit(e,v,torch.tensor(20.2),torch.tensor(23.4),13.5,30.)
        torch.testing.assert_close(actual,torch.tensor([23.4,20.2,23.4,20.2,10.1,0.,0.]))
        torch.testing.assert_close(torque_limit(-e,-v,torch.tensor(20.2),torch.tensor(23.4),13.5,30.),actual)

    def test_current_physics_profile(self):
        c = compose_experiment(ROOT).config
        self.assertEqual(c.robot.actuator_kind,'ideal_pd')
        self.assertEqual(dict(c.robot.torque_speed),{})
        self.assertEqual(c.robot.soft_joint_limit_factor,.9)
        self.assertTrue(c.robot.models.isaaclab.self_collisions)
        self.assertTrue(c.robot.models.isaaclab.replace_cylinders_with_capsules)
        self.assertEqual(c.sim.dt,.004)
        self.assertEqual(c.sim.decimation,5)
        self.assertEqual(c.sim.material_combine_mode,'multiply')

    def test_amplitude_grace_and_partial_reset(self):
        metric = FootAmplitude(2,4,4,'cpu')
        for t in range(4):
            a = torch.full((2,4,3),100.)
            result = metric.update(a,a)
            self.assertEqual(result['FootAmplitude/mean_relative_error'].numel(),0)
        for t in range(4):
            ref = torch.full((2,4,3),t*.01)
            actual = ref.clone()
            actual[0] *= .5
            result = metric.update(actual,ref)
        torch.testing.assert_close(result['FootAmplitude/mean_relative_error'],torch.tensor([.5,0.]))
        metric.reset(torch.tensor([0]))
        self.assertEqual(metric.age.tolist(),[0,8])

    def test_static_amplitude_finite(self):
        metric = FootAmplitude(1,4,2,'cpu')
        for i in range(4):
            result = metric.update(torch.zeros(1,4,3),torch.zeros(1,4,3))
        torch.testing.assert_close(result['FootAmplitude/max_relative_error'],torch.zeros(1))
