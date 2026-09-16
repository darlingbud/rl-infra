# Archived historical reward/observation contract; not part of active runtime.
import unittest
from pathlib import Path

import torch

from sim2real.config.runtime import compose_experiment
from sim2real.mdp.twist_mimic import FeetAirTime, evaluate, joint_weight_tensor
from sim2real.mdp.zest import TrackingState


ROOT = Path(__file__).resolve().parents[2]


def state(batch=1):
    return TrackingState(
        base_pos_w=torch.zeros(batch, 3),
        base_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(batch, 1),
        base_ang_vel_w=torch.zeros(batch, 3),
        base_lin_vel_w=torch.zeros(batch, 3),
        joint_pos=torch.zeros(batch, 12),
        keybody_pos_w=torch.zeros(batch, 4, 3),
        keybody_quat_w=torch.tensor([[[1., 0., 0., 0.]]]).repeat(batch, 4, 1),
        joint_vel=torch.zeros(batch, 12))


class TwistMimicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = compose_experiment(ROOT, ['experiment=kaihetiao_ik_twist_mimic']).config
        cls.reward = cls.config.reward
        cls.joint_names = list(cls.reward.twist_mimic.joint_weights)
        cls.weights = joint_weight_tensor(cls.reward.twist_mimic, cls.joint_names)

    def evaluate(self, current=None, reference=None, torque=None, air=None, foot_velocity=None, contact_force=None):
        current, reference = current or state(), reference or state()
        air = air or FeetAirTime(1, 4, 'cpu')
        return evaluate(
            current, reference, torch.zeros(1, 12), torch.zeros(1, 12), torch.zeros(1, 12),
            torch.zeros(1, 12) if torque is None else torque,
            torch.full((12,), -1.), torch.full((12,), 1.), torch.full((12,), 10.),
            self.reward, .02, joint_weights=self.weights,
            current_base_lin_vel_b=torch.zeros(1, 3), current_base_ang_vel_b=torch.zeros(1, 3),
            foot_velocity_w=torch.zeros(1,4,3) if foot_velocity is None else foot_velocity,
            contact_force=torch.zeros(1,4,3) if contact_force is None else contact_force,
            feet_air_time=air)

    def test_experiment_contract_and_perfect_tracking_total(self):
        self.assertEqual(self.config.reward.kind, 'twist_mimic')
        self.assertEqual(self.config.task.base_roll_pitch_rad, 1.)
        self.assertEqual(self.config.task.base_speed_m_s, 5.)
        total, components = self.evaluate()
        self.assertAlmostEqual(total.item(), .088, places=7)
        self.assertEqual(len(components), 15)

    def test_joint_weight_mapping_and_position_limit(self):
        torch.testing.assert_close(self.weights, torch.tensor([1., .8, .8]*4))
        current = state()
        current.joint_pos[0, 0] = 1.
        _, terms = self.evaluate(current=current)
        self.assertAlmostEqual(terms['joint_position_limit'].item(), -.005, places=7)
        expected = .6*.02*torch.exp(torch.tensor(-.15)).item()
        self.assertAlmostEqual(terms['joint_position_tracking'].item(), expected, places=7)

    def test_torque_penalty_begins_at_85_point_5_percent(self):
        torque = torch.zeros(1, 12)
        torque[0, 0] = 8.55
        _, at_threshold = self.evaluate(torque=torque)
        self.assertAlmostEqual(at_threshold['joint_torque_limit'].item(), 0., places=7)
        torque[0, 0] = 9.
        _, above = self.evaluate(torque=torque)
        self.assertAlmostEqual(above['joint_torque_limit'].item(), -.001, places=7)

    def test_air_time_is_a_short_swing_penalty(self):
        air = FeetAirTime(1, 4, 'cpu')
        no_contact = torch.zeros(1, 4, dtype=torch.bool)
        for _ in range(20):
            self.assertEqual(air.update(no_contact, torch.ones(1), .02, .5).item(), 0.)
        landing = torch.tensor([[True, False, False, False]])
        self.assertAlmostEqual(air.update(landing, torch.ones(1), .02, .5).item(), -.08, places=6)

    def test_kaihe0915_reward_override_preserves_bandwidth(self):
        from sim2real.mdp.stepping_legacy import tracking_kernel
        old = compose_experiment(ROOT, ['experiment=zuoyou_kuabu_wbto_dr_privileged']).config
        new = compose_experiment(ROOT, ['experiment=kaihe0915_feet_only']).config
        reward = new.reward
        self.assertEqual(reward.kind, 'twist_mimic')
        self.assertEqual(len(reward.terms), 15)
        self.assertEqual(reward.terms.root_velocity_tracking.weight, .5)
        self.assertEqual(reward.terms.joint_velocity_tracking.weight, .1)
        self.assertEqual(reward.terms.keybody_tracking.weight, 2.)
        squared = 4*torch.tensor([0., .02, .05, .1]).square()
        torch.testing.assert_close(
            torch.exp(-reward.terms.keybody_tracking.parameters.scale*squared),
            tracking_kernel(squared,old.reward.terms.foot_position.parameters))
        self.assertEqual(new.task.foot_error_frame,'base')
        self.assertEqual(new.task.foot_metric_frame,'heading')
        self.assertIsNone(new.task.base_position_error_m)
        self.assertIsNone(new.task.base_orientation_error_rad)
        self.assertTrue(new.task.terminate_at_motion_end)
        # Original TWIST and feet-only profiles must remain untouched.
        self.assertEqual(self.reward.terms.keybody_tracking.parameters.scale,10.)
        self.assertEqual(old.reward.terms.foot_position.weight,3.)
        self.reward = reward
        try:
            total, _ = self.evaluate()
            self.assertAlmostEqual(total.item(), .076, places=7)
            current = state()
            current.base_pos_w[:,0] += 2.
            current.keybody_pos_w[:,:,0] += 2.
            _, terms = self.evaluate(current=current)
            self.assertAlmostEqual(terms['keybody_tracking'].item(), .04, places=7)
            current.keybody_pos_w[:,:,0] += .05
            _, terms = self.evaluate(current=current)
            self.assertAlmostEqual(terms['keybody_tracking'].item(), .04*torch.exp(torch.tensor(-1.)).item(), places=7)
        finally:
            del self.reward

    def test_all_adapted_kernels_match_old_error_scales(self):
        old = compose_experiment(ROOT,['experiment=zuoyou_kuabu_wbto_dr_privileged']).config.reward.terms
        new = compose_experiment(ROOT,['experiment=kaihe0915_feet_only']).config.reward
        p = lambda name: new.terms[name].parameters
        self.assertTrue(all(v == 1. for v in new.twist_mimic.joint_weights.values()))
        self.assertAlmostEqual(p('joint_position_tracking').scale,1/old.joint_position.parameters.std**2)
        self.assertAlmostEqual(p('joint_velocity_tracking').scale,1/(12*old.joint_velocity.parameters.std**2))
        self.assertAlmostEqual(p('root_pose_tracking').scale,1/old.base_position.parameters.std**2)
        self.assertAlmostEqual(p('root_pose_tracking').scale*p('root_pose_tracking').orientation_scale,
                               1/old.base_orientation.parameters.std**2)
        self.assertAlmostEqual(p('root_velocity_tracking').scale,1/old.base_linear_velocity.parameters.std**2)
        self.assertAlmostEqual(p('root_velocity_tracking').scale*p('root_velocity_tracking').angular_scale,
                               1/old.base_angular_velocity.parameters.std**2)

    def test_adapted_slip_force_and_swing_contact(self):
        self.reward = compose_experiment(ROOT,['experiment=kaihe0915_feet_only']).config.reward
        try:
            velocity, force = torch.zeros(1,4,3),torch.zeros(1,4,3)
            velocity[:,:,0] = .1
            force[:,:,2] = 10.
            _, terms = self.evaluate(foot_velocity=velocity,contact_force=force)
            # Equal all-foot speeds have the same total as TWO G1 feet at weight -.1.
            self.assertAlmostEqual(terms['feet_slip'].item(),-.1*2*(.1**.5)*.02,places=7)
            force[:,:,2] = -10.
            _, terms = self.evaluate(foot_velocity=velocity,contact_force=force)
            self.assertEqual(terms['feet_slip'].item(),0.)
            rho = 16.087/34.393234
            self.assertEqual(self.reward.terms.feet_contact_force.parameters.max_force_n,200.)
            self.assertAlmostEqual(self.reward.terms.feet_contact_force.weight,-.0005/rho)
            # L2 norm of forces [120,160,0,0] is the threshold, not a per-foot test.
            force.zero_()
            force[0,0,2],force[0,1,2] = 120.,160.
            _, terms = self.evaluate(contact_force=force)
            self.assertAlmostEqual(terms['feet_contact_force'].item(),0.,places=7)
            force *= 2
            _, terms = self.evaluate(contact_force=force)
            self.assertAlmostEqual(terms['feet_contact_force'].item(),-.0005/rho*200*.02,places=7)
            # Nominal static support, whether on four or two feet, is penalty-free.
            for count in (2,4):
                force.zero_()
                force[0,:count,2] = 16.087*9.81/count
                _, terms = self.evaluate(contact_force=force)
                self.assertEqual(terms['feet_contact_force'].item(),0.)
        finally:
            del self.reward

    def test_twist_local_termination_and_current_contact(self):
        from sim2real.tasks.joint_tracking import termination_reasons,foot_error_vector
        from sim2real.mdp.zest import rotate
        cfg = compose_experiment(ROOT,['experiment=kaihe0915_feet_only']).config.task
        actual, reference = state(),state()
        reference.keybody_pos_w[:,:,2] = -.3
        angle = torch.tensor(.5)
        actual.base_quat_w[0] = torch.tensor([torch.cos(angle/2),torch.sin(angle/2),0.,0.])
        actual.base_pos_w[:,0] = 1.
        actual.keybody_pos_w = rotate(actual.base_quat_w[:,None,:].expand(-1,4,-1),reference.keybody_pos_w)+actual.base_pos_w[:,None,:]
        forces = torch.zeros(1,3,1,3)
        forces[:,1,:,2] = 5.  # Old contact must not trigger current-only TWIST failure.
        def reasons():
            return termination_reasons(actual.base_pos_w,reference.base_pos_w,
                actual.base_quat_w,reference.base_quat_w,actual.keybody_pos_w,
                reference.keybody_pos_w,forces,cfg,torch.zeros(1,3))
        self.assertFalse(any(v.item() for v in reasons().values()))
        heading_error = foot_error_vector(actual.base_pos_w,reference.base_pos_w,
            actual.base_quat_w,reference.base_quat_w,actual.keybody_pos_w,reference.keybody_pos_w,'heading')
        self.assertGreater(heading_error.norm(dim=-1).max().item(),.1)
        actual.keybody_pos_w[0,0,0] += .16
        self.assertTrue(reasons()['foot_position'].item())
        forces[:,0,:,2] = 1.1
        self.assertTrue(reasons()['base_contact'].item())


if __name__ == '__main__':
    unittest.main()
