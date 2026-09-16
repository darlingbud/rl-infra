"""Archived historical rewards; current coverage: tests/learning/test_reward_contract.py.

Includes retired mixed-coordinate/dual-kernel and reward-sigma curricula.
"""
import copy
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from sim2real.config.runtime import ConfigurationError, compose_experiment
from sim2real.motions.requirements import check_reward_reference
from sim2real.motions.validation import MotionValidationError
from sim2real.mdp.zest import TrackingState, evaluate, multiply, rotate, orientation_error_squared, scheduled_keybody_sigma


ROOT = Path(__file__).resolve().parents[2]


def state(joints=12, bodies=4):
    return TrackingState(torch.zeros(2,3), torch.tensor([[1.,0,0,0]]).repeat(2,1),
                         torch.zeros(2,3), torch.zeros(2,3), torch.zeros(2,joints),
                         torch.zeros(2,bodies,3),torch.tensor([1.,0,0,0]).repeat(2,bodies,1),
                         joint_vel=torch.zeros(2,joints))


def quaternion(angle):
    return torch.tensor([math.cos(angle/2),0,0,math.sin(angle/2)])


class ZestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = compose_experiment(ROOT,['experiment=keyframe_kuabu','reward=zest']).config.reward

    def evaluate(self,current=None,reference=None,dt=.02,**changes):
        current = current or state()
        reference = reference or state(current.joint_pos.shape[-1],current.keybody_pos_w.shape[1])
        if self.config.zest.keybody_frame == 'contact' and reference.keybody_contact is None:
            reference.keybody_contact = torch.ones(reference.keybody_pos_w.shape[:-1])
        zero = torch.zeros_like(current.joint_pos)
        args = dict(raw_action=zero, previous_action=zero, joint_acceleration=zero, torque=zero,
                    lower=-torch.ones_like(zero), upper=torch.ones_like(zero),
                    torque_lower=-10*torch.ones_like(zero), torque_upper=10*torch.ones_like(zero),
                    terminated=torch.zeros(2,dtype=torch.bool))
        args.update(changes)
        return evaluate(current,reference,**args,config=self.config,dt=dt)

    def test_perfect_tracking_is_eight_times_control_dt(self):
        total, terms = self.evaluate()
        self.assertEqual(len(terms),12)
        torch.testing.assert_close(total,torch.full((2,),8*.02))
        self.assertEqual(self.config.zest.kappa,.25)
        self.assertEqual(self.config.zest.keybody_names,['FL_foot','FR_foot','RL_foot','RR_foot'])

    def test_dt_applied_once_to_all_terms(self):
        current = state()
        current.joint_pos[:] = 2
        a, terms_a = self.evaluate(current,dt=.01)
        b, terms_b = self.evaluate(current,dt=.02)
        torch.testing.assert_close(b,2*a)
        for name in terms_a:
            torch.testing.assert_close(terms_b[name],2*terms_a[name])

    def test_each_tracking_sigma_and_kappa(self):
        for name, attribute, sigma in [('base_position','base_pos_w',.4),
                                      ('base_angular_velocity','base_ang_vel_w',1.5),
                                      ('base_linear_velocity','base_lin_vel_w',.6)]:
            with self.subTest(name=name):
                current = state()
                getattr(current,attribute)[:,0] = sigma
                _,terms = self.evaluate(current,dt=1)
                torch.testing.assert_close(terms[name],torch.full((2,),math.exp(-.25)))
        current = state()
        current.base_quat_w[:] = quaternion(.5)
        _,terms = self.evaluate(current,dt=1)
        torch.testing.assert_close(terms['base_orientation'],torch.full((2,),math.exp(-.25)))

    def test_joint_dimension_normalization(self):
        for count in (2,12,29):
            with self.subTest(count=count):
                current = state(joints=count)
                current.joint_pos[:] = .3
                _,terms = self.evaluate(current,dt=1)
                torch.testing.assert_close(terms['joint_position'],torch.full((2,),math.exp(-.25)))

    def test_keybody_dimension_not_xyz_dimension(self):
        for count in (1,4,9):
            current = state(bodies=count)
            current.keybody_pos_w[:,:,0] = .2
            current.keybody_quat_w[:] = quaternion(.4)
            _,terms = self.evaluate(current,dt=1)
            torch.testing.assert_close(terms['keybody_position'],torch.full((2,),math.exp(-.25)))
            torch.testing.assert_close(terms['keybody_orientation'],torch.full((2,),math.exp(-.25)))

    def test_keybodies_relative_to_each_robots_own_base(self):
        reference = state()
        reference.keybody_pos_w[:,:,0] = .2
        reference.keybody_quat_w[:] = quaternion(.3)
        current = copy.deepcopy(reference)
        rotation = quaternion(1.1).repeat(2,1)
        current.base_pos_w += torch.tensor([8.,-3.,2.])
        current.base_quat_w = rotation
        expanded = rotation[:,None,:].expand(-1,4,-1)
        current.keybody_pos_w = rotate(expanded,reference.keybody_pos_w)+current.base_pos_w[:,None,:]
        current.keybody_quat_w = multiply(expanded,reference.keybody_quat_w)
        _,terms = self.evaluate(current,reference,dt=1)
        torch.testing.assert_close(terms['keybody_position'],torch.ones(2))
        torch.testing.assert_close(terms['keybody_orientation'],torch.ones(2))
        self.assertTrue((terms['base_position'] < .01).all())

    def test_so3_quaternion_sign_and_wrap(self):
        q = quaternion(.7)
        torch.testing.assert_close(orientation_error_squared(q,-q),torch.tensor(0.))
        near_pi = quaternion(math.pi-.01)
        other_side = quaternion(-math.pi+.01)
        torch.testing.assert_close(orientation_error_squared(near_pi,other_side),torch.tensor(.02**2),atol=1e-7,rtol=1e-5)
        torch.testing.assert_close(orientation_error_squared(quaternion(math.pi),quaternion(0)),torch.tensor(math.pi**2))

    def test_unsquared_norms_and_asymmetric_limit_excess(self):
        current = state(joints=2)
        current.joint_pos[:] = torch.tensor([-2.,3.])
        _,terms = self.evaluate(current,dt=1,raw_action=torch.tensor([[3.,4.],[3.,4.]]),
                               joint_acceleration=torch.tensor([[3.,4.],[3.,4.]]),
                               torque=torch.tensor([[-12.,13.],[-12.,13.]]))
        torch.testing.assert_close(terms['action_smoothness'],torch.full((2,),-.15*5))
        torch.testing.assert_close(terms['joint_acceleration'],torch.full((2,),-1e-5*5))
        torch.testing.assert_close(terms['joint_position_limit'],torch.full((2,),-3.))
        torch.testing.assert_close(terms['joint_torque_limit'],torch.full((2,),-.5))
        _,terms = self.evaluate(dt=1)
        for name in ('joint_position_limit','joint_torque_limit'):
            torch.testing.assert_close(terms[name],torch.zeros(2))

    def test_joint_acceleration_optional_deadband(self):
        config = compose_experiment(
            ROOT,['experiment=keyframe_kuabu','reward=zest',
                  '+reward.terms.joint_acceleration.parameters.threshold=3']).config.reward
        current, reference = state(joints=2), state(joints=2)
        zero = torch.zeros_like(current.joint_pos)
        _,terms = evaluate(current,reference,zero,zero,torch.tensor([[2.,7.],[5.,3.]]),zero,
                           -torch.ones_like(zero),torch.ones_like(zero),-10*torch.ones_like(zero),
                           10*torch.ones_like(zero),torch.zeros(2,dtype=torch.bool),config,1.)
        torch.testing.assert_close(terms['joint_acceleration'],torch.tensor([-4e-5,-2e-5]))

    def test_survival_failure_mask(self):
        total,terms = self.evaluate(terminated=torch.tensor([False,True]))
        torch.testing.assert_close(terms['survival'],torch.tensor([.02,0]))
        torch.testing.assert_close(total,torch.tensor([8*.02,7*.02]))

    def test_invalid_config_and_legacy_reward_unchanged(self):
        for override in ('reward.scale_by_dt=false', '~reward.terms.survival',
                         'reward.zest.keybody_names=[]','reward.terms.joint_acceleration.weight=1',
                         'reward.terms.base_position.parameters.sigma=0','reward.zest.torque_source=unknown',
                         'reward.zest.keybody_frame=unknown'):
            with self.subTest(override=override),self.assertRaises(ConfigurationError):
                compose_experiment(ROOT,['experiment=keyframe_kuabu',override])
        old = compose_experiment(ROOT,['experiment=stepping']).config.reward
        self.assertEqual(old.kind,'joint_tracking')
        self.assertFalse(old.scale_by_dt)
        self.assertEqual(set(old.terms),{'joint_tracking','action_rate'})

    def test_reference_requires_named_keybody_poses_but_not_contact_labels(self):
        import numpy as np
        names = ['base','FL_foot','FR_foot','RL_foot','RR_foot']
        motion = SimpleNamespace(manifest={'base_body_name':'base'}, arrays={'body_names': np.array(['base'])})
        asset = {'body_names':names}
        with self.assertRaisesRegex(MotionValidationError,'missing keybodies'):
            check_reward_reference(self.config,motion,asset)
        motion.arrays['body_names'] = np.array(names)
        check_reward_reference(self.config,motion,asset)


class StrictFeetTests(unittest.TestCase):
    evaluate = ZestTests.evaluate

    @classmethod
    def setUpClass(cls):
        cls.config = compose_experiment(ROOT,['experiment=keyframe_kuabu']).config.reward

    def test_perfect_tracking_and_original_config_preserved(self):
        total,_ = self.evaluate()
        torch.testing.assert_close(total,torch.full((2,),9.5*.02))
        self.assertEqual(self.config.zest.keybody_frame,'contact')
        original = compose_experiment(ROOT,['experiment=keyframe_kuabu','reward=zest']).config.reward
        self.assertEqual(original.zest.keybody_frame,'base')
        self.assertEqual(original.terms.keybody_position.parameters.sigma,.2)
        self.assertEqual(original.terms.keybody_position.weight,1)

    def test_two_cm_all_feet_or_four_cm_one_foot(self):
        for one_foot in (False,True):
            current=state()
            if one_foot:
                current.keybody_pos_w[:,0,0] += .04
            else:
                current.keybody_pos_w[:,:,0] += .02
            _,terms=self.evaluate(current,dt=1)
            expected = 4*(.7*math.exp(-.04)+.3*math.exp(-1))
            torch.testing.assert_close(terms['keybody_position'],torch.full((2,),expected),atol=1e-5,rtol=1e-5)

    def test_base_motion_not_removed_from_world_foot_error(self):
        current=state()
        current.base_pos_w[:,0] += .1
        current.keybody_pos_w[:,:,0] += .1
        _,terms=self.evaluate(current,dt=1)
        error = .1**2
        expected = 4*(.7*math.exp(-.25*error/.05**2)+.3*math.exp(-.25*error/.01**2))
        torch.testing.assert_close(terms['keybody_position'],torch.full((2,),expected),atol=1e-5,rtol=1e-5)
        current.keybody_pos_w[:,:,0] -= .1
        _,terms=self.evaluate(current,dt=1)
        torch.testing.assert_close(terms['keybody_position'],torch.full((2,),4.))

    def test_contact_mask_selects_world_for_support_and_base_frame_for_swing(self):
        reference = state(bodies=2)
        reference.keybody_contact = torch.tensor([[1.,0.],[1.,0.]])
        current = copy.deepcopy(reference)
        current.base_pos_w[:,0] += .1
        current.keybody_pos_w[:,:,0] += .1
        _,terms = self.evaluate(current,reference,dt=1)
        error = .1**2/2
        expected = 4*(.7*math.exp(-.25*error/.05**2)+.3*math.exp(-.25*error/.01**2))
        torch.testing.assert_close(terms['keybody_position'],torch.full((2,),expected),atol=1e-5,rtol=1e-5)

    def test_joint_tracking_matches_original_stepping_kernel(self):
        current = state()
        current.joint_pos[:] = .12
        _,terms = self.evaluate(current,dt=1)
        torch.testing.assert_close(terms['joint_position'],torch.full((2,),1.5*math.exp(-1)))

    def test_joint_velocity_tracking_and_dimension_normalization(self):
        for joints in (6,12):
            current,reference = state(joints),state(joints)
            reference.joint_vel[:] = 2.
            current.joint_vel[:] = 3.
            _,terms = self.evaluate(current,reference,dt=1)
            self.assertEqual(len(terms),13)
            torch.testing.assert_close(terms['joint_velocity'],torch.full((2,),.5*math.exp(-1)))
            _,scaled = self.evaluate(current,reference,dt=.02)
            torch.testing.assert_close(scaled['joint_velocity'],terms['joint_velocity']*.02)
        current.joint_vel = None
        with self.assertRaisesRegex(ValueError,'requires current and reference'):
            self.evaluate(current,reference)

    def test_foot_sigma_curriculum_and_fixed_evaluation(self):
        c = compose_experiment(ROOT,['experiment=keyframe_kuabu','reward.zest.keybody_position_sigma_start=.015']).config
        for iteration,expected in [(0,.015),(500,.015),(1250,.0125),(2000,.01),(10000,.01)]:
            self.assertAlmostEqual(scheduled_keybody_sigma(c.reward,c.curriculum,iteration),expected)
        disabled = compose_experiment(ROOT,['experiment=keyframe_kuabu','curriculum=disabled']).config
        self.assertEqual(scheduled_keybody_sigma(disabled.reward,disabled.curriculum,0),.01)
        original = compose_experiment(ROOT,['experiment=keyframe_kuabu','reward=zest']).config
        self.assertEqual(scheduled_keybody_sigma(original.reward,original.curriculum,0),.2)
        current = state()
        current.keybody_pos_w[:,:,0] = .05
        _,wide = self.evaluate(current,dt=1,keybody_position_sigma=.015)
        _,tight = self.evaluate(current,dt=1,keybody_position_sigma=.01)
        wide_expected = 4*(.7*math.exp(-.25)+.3*math.exp(-.25*(.05/.015)**2))
        tight_expected = 4*(.7*math.exp(-.25)+.3*math.exp(-.25*(.05/.01)**2))
        torch.testing.assert_close(wide['keybody_position'],torch.full((2,),wide_expected))
        torch.testing.assert_close(tight['keybody_position'],torch.full((2,),tight_expected))
        # Only the tight 30% component is scheduled; the wide component keeps
        # large-error gradients available throughout the curriculum.
        self.assertGreater(float(wide['keybody_position'][0]/tight['keybody_position'][0]),1.02)
        self.assertEqual(self.config.terms.keybody_position.parameters.sigma,.01)

    def test_default_fixed_kernel_keeps_reset_curriculum(self):
        c = compose_experiment(ROOT,['experiment=keyframe_kuabu']).config
        self.assertIsNone(c.reward.zest.keybody_position_sigma_start)
        self.assertTrue(c.curriculum.enabled)
        self.assertTrue(c.randomization.reset.enabled)
        for iteration in (0,500,1250,2000,10000):
            self.assertEqual(scheduled_keybody_sigma(c.reward,c.curriculum,iteration),.01)
        self.assertEqual(c.reward.terms.keybody_position.weight,4.)
        self.assertEqual(c.reward.terms.joint_position.weight,1.5)

    def test_invalid_initial_sigma_rejected(self):
        for value in ['0','-1','.nan','.inf','.005']:
            with self.assertRaises(ConfigurationError):
                compose_experiment(ROOT,['experiment=keyframe_kuabu',f'reward.zest.keybody_position_sigma_start={value}'])


if __name__ == '__main__':
    unittest.main()
