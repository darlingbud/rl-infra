from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import math
import unittest
import numpy as np
from omegaconf import OmegaConf
import torch
from rl_infra.mdp.zest import TrackingState, evaluate, validate_config, rotate, multiply
from rl_infra.motions.requirements import check_reward_reference
from rl_infra.motions.validation import MotionValidationError


class RewardContractTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        self.c = OmegaConf.load(root/'configs/learning/reward/default.yaml')
        self.c.zest.keybody_names = ['FL_foot','FR_foot','RL_foot','RR_foot']
        # Kernel and contract cases cover every tracking term, including
        # joint_velocity, which the shipped default disables (weight 0).
        self.c.terms.joint_velocity.weight = 1.0
        validate_config(self.c)

    def state(self):
        return TrackingState(torch.zeros(2,3),torch.tensor([[1.,0,0,0]]).repeat(2,1),
                             torch.zeros(2,3),torch.zeros(2,3),torch.zeros(2,12),
                             torch.zeros(2,4,3),torch.tensor([1.,0,0,0]).repeat(2,4,1),
                             joint_vel=torch.zeros(2,12),keybody_contact=torch.ones(2,4))

    def evaluate(self, current=None, reference=None, dt=.02, **kw):
        c,r = current or self.state(), reference or self.state()
        z = torch.zeros(2,12)
        args=dict(raw_action=z,previous_action=z,joint_acceleration=z,torque=z,
                  lower=z-1,upper=z+1,torque_lower=z-10,torque_upper=z+10,
                  terminated=torch.zeros(2,dtype=torch.bool),config=self.c,dt=dt,
                  foot_velocity_w=torch.zeros(2,4,3),contact_force_w=torch.zeros(2,4,3))
        args.update(kw)
        return evaluate(c,r,**args)

    def test_perfect_tracking_and_raw_kernels(self):
        total,terms,kernels = self.evaluate()
        self.assertEqual(len(terms),15)
        maximum = sum(t.weight for t in self.c.terms.values() if t.weight > 0)*.02
        torch.testing.assert_close(total,torch.full((2,),maximum))
        torch.testing.assert_close(kernels,torch.ones(2,5))

    def test_joint_velocity_equivalent_kernel_and_joint_count(self):
        current = self.state()
        current.joint_vel[0].fill_(.5)
        current.joint_vel[1,0] = .5
        _,terms,_ = self.evaluate(current=current)
        expected = torch.exp(-torch.tensor([1.,1./12]))*.02
        torch.testing.assert_close(terms['joint_velocity'],expected)
        current.joint_vel = None
        with self.assertRaisesRegex(ValueError,'requires actual and reference'):
            self.evaluate(current=current)

    def test_foot_orientation_does_not_affect_reward(self):
        current = self.state()
        current.keybody_quat_w[:] = torch.tensor([0.,1.,0.,0.])
        torch.testing.assert_close(self.evaluate(current=current), self.evaluate())

    def test_resolved_runtime_config_preserves_every_term(self):
        from rl_infra.config.schema import Reward
        runtime = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Reward),self.c))
        state = self.state()
        state.joint_pos.fill_(.2)
        state.keybody_pos_w.fill_(.03)
        extra = dict(raw_action=torch.full((2,12),.1),contact_force_w=torch.full((2,4,3),160.),
                     foot_velocity_w=torch.full((2,4,3),.2))
        expected = self.evaluate(current=state,**extra)
        actual = self.evaluate(current=state,config=runtime,**extra)
        torch.testing.assert_close(actual,expected)
        self.c.terms.base_position.weight = 0
        _,_,kernels = self.evaluate()
        torch.testing.assert_close(kernels,torch.ones(2,4))

    def test_config_selection_shared_by_reward_rsi_and_critic(self):
        from rl_infra.config.reward import tracking_names
        from rl_infra.motions.sampling import TrackingSimilarity
        from rl_infra.policy.observation_spec import widths
        del self.c.terms.base_orientation
        self.c.terms.base_position.tracking = False
        self.c.terms.base_linear_velocity.weight = 0
        validate_config(self.c)
        names = tracking_names(self.c)
        self.assertEqual(names, ('joint_position','joint_velocity','keybody_position'))
        current = self.state()
        current.joint_pos.fill_(.3)
        _, components, kernels = self.evaluate(current=current)
        self.assertEqual(kernels.shape, (2,3))
        expected = torch.stack([components[n]/(.02*self.c.terms[n].weight) for n in names],-1)
        torch.testing.assert_close(kernels,expected)
        similarity = TrackingSimilarity(self.c,.02)
        self.assertEqual(similarity.selected,names)
        weights = torch.tensor([self.c.terms[n].weight for n in names])
        torch.testing.assert_close(similarity(components),(kernels*weights).sum(-1)/weights.sum())
        self.assertEqual(widths(12,4,31,27,0,len(names))['tracking_rewards'],3)

    def test_slip_huber_actual_force_mask_and_average(self):
        self.c.terms.feet_slip.weight = -.25
        r = self.state()
        r.keybody_contact = None
        v = torch.zeros(2,4,3)
        v[:,:,0] = torch.tensor([.05,.2,100.,100.])
        forces = torch.zeros(2,4,3)
        forces[0,:,2] = torch.tensor([6.,-6.,5.,0.])
        # Large horizontal force alone must not activate the vertical-force gate.
        forces[:,3,0] = 100.
        _,terms,_ = self.evaluate(reference=r,foot_velocity_w=v,contact_force_w=forces,dt=.02)
        expected = -.25*.02*(.125+1.5)/2
        torch.testing.assert_close(terms['feet_slip'],torch.tensor([expected,0.]))
        v[:,:,0] = .1
        forces[:,:,2] = 6.
        _,terms,_ = self.evaluate(reference=r,foot_velocity_w=v,contact_force_w=forces,dt=1.)
        torch.testing.assert_close(terms['feet_slip'],torch.full((2,),-.25*.5))

    def test_slip_parameters_validated(self):
        for key in ('speed_scale','contact_force_threshold_n'):
            for value in (0.,-1.,float('nan'),float('inf')):
                c = deepcopy(self.c)
                c.terms.feet_slip.parameters[key] = value
                with self.assertRaisesRegex(ValueError,'positive speed scale'):
                    validate_config(c)

    def test_contact_force_l2_and_dt_once(self):
        forces = torch.zeros(2,4,3)
        forces[:,:,2] = 150. # L2=300, excess=100, not sum=600
        a,terms,_ = self.evaluate(contact_force_w=forces,dt=.01)
        b,terms_b,_ = self.evaluate(contact_force_w=forces,dt=.02)
        expected = self.c.terms.feet_contact_force.weight*100*.01
        torch.testing.assert_close(terms['feet_contact_force'],torch.full((2,),expected))
        torch.testing.assert_close(b,2*a)
        for n in terms:
            torch.testing.assert_close(terms_b[n],2*terms[n])

    def test_local_coordinates_remove_roll_as_well_as_translation(self):
        r = self.state()
        r.keybody_pos_w[:,:,1] = .3
        c = deepcopy(r)
        q = torch.tensor([math.cos(.6),math.sin(.6),0.,0.]).repeat(2,1)
        c.base_quat_w = q
        c.base_pos_w += torch.tensor([1.,2.,3.])
        c.keybody_pos_w = rotate(q[:,None,:].expand(-1,4,-1),r.keybody_pos_w)+c.base_pos_w[:,None,:]
        c.keybody_quat_w = multiply(q[:,None,:].expand(-1,4,-1),r.keybody_quat_w)
        _,_,kernels = self.evaluate(c,r)
        torch.testing.assert_close(kernels[:,-1:],torch.ones(2,1))

    def test_sigma_dimension_and_survival(self):
        c = self.state()
        c.keybody_pos_w[:,:,0] = .1
        _,terms,kernels = self.evaluate(c,terminated=torch.tensor([True,False]))
        expected = math.exp(-.25*.1**2/self.c.terms.keybody_position.parameters.sigma**2)
        torch.testing.assert_close(kernels[:,-1],torch.full((2,),expected))
        torch.testing.assert_close(terms['survival'],torch.tensor([0.,.02]))

    def test_fourth_power_foot_aggregation(self):
        self.c.terms.keybody_position.parameters.sigma = .05
        for feet, expected in [(1,math.exp(-.5)),(2,math.exp(-math.sqrt(.5))),(4,math.exp(-1.))]:
            current = self.state()
            # Each selected foot is 10 cm away along a 3D direction.
            current.keybody_pos_w[:,:feet,:2] = torch.tensor([.06,.08])
            _,_,kernels = self.evaluate(current=current)
            torch.testing.assert_close(kernels[:,-1],torch.full((2,),expected))

    def test_m1zdr_nominal_scales_with_existing_error_definitions(self):
        # Common base frames isolate kernel calibration from coordinate semantics.
        current = self.state()
        current.base_pos_w[:,0] = .03
        current.base_quat_w[:] = torch.tensor([math.cos(.05),0.,0.,math.sin(.05)])
        current.base_lin_vel_w[:,0] = .2
        current.base_ang_vel_w[:,0] = .3
        current.joint_pos[:] = .07
        local = torch.zeros(2,4,3)
        local[:,:,0] = .04
        current.keybody_pos_w = rotate(current.base_quat_w[:,None,:].expand(-1,4,-1),local)+current.base_pos_w[:,None,:]
        _,terms,_ = self.evaluate(current=current)
        calibration = {
            'base_position': (3., .03**2, .10),
            'base_orientation': (3., .1**2, .20),
            'base_linear_velocity': (0., .2**2, .3),
            'base_angular_velocity': (0., .3**2, .5),
            'joint_position': (1.5, .07**2, .20),
            'keybody_position': (3., .04**2, .02),
        }
        for name,(weight,error,std) in calibration.items():
            with self.subTest(term=name):
                self.assertEqual(self.c.terms[name].weight,weight)
                expected = .02*weight*math.exp(-error/std**2)
                torch.testing.assert_close(terms[name],torch.full((2,),expected))

    def test_reject_ambiguous_foot_aggregation(self):
        self.c.terms.keybody_position.parameters.aggregation = 'rms'
        with self.assertRaisesRegex(ValueError,'power_mean_4'):
            validate_config(self.c)

    def test_unsquared_regularizers(self):
        action = torch.zeros(2,12)
        action[:,:2] = torch.tensor([3.,4.])
        _,terms,_ = self.evaluate(raw_action=action,joint_acceleration=action,dt=1.)
        # ||[3,4]||_2=5, not 25: -0.3 * 5 = -1.5 before dt scaling.
        torch.testing.assert_close(terms['action_smoothness'],torch.full((2,),-1.5))
        torch.testing.assert_close(terms['joint_acceleration'],torch.full((2,),-5e-5))

    def test_joint_position_limit_uses_actual_q_and_soft_bounds(self):
        current, reference = self.state(), self.state()
        current.joint_pos.fill_(-1.)
        reference.joint_pos.fill_(100.)
        current.joint_pos[0,0] = -2.
        current.joint_pos[0,1] = 0.
        current.joint_pos[1,0] = -1.9
        current.joint_pos[1,1] = -.1
        _, terms, _ = self.evaluate(current=current,reference=reference,
            raw_action=torch.full((2,12),100.),lower=torch.full((12,),-1.9),
            upper=torch.full((12,),-.1))
        torch.testing.assert_close(terms['joint_position_limit'],torch.tensor([-.004,0.]),atol=1e-7,rtol=1e-5)

    def test_torque_penalty_uses_ninety_percent_of_dynamic_envelope(self):
        from rl_infra.tasks.actuator import torque_limit
        demand = torch.zeros(2,12)
        demand[:,0] = 20.
        velocity = torch.zeros_like(demand)
        velocity[:,0] = torch.tensor([1.,20.])
        limit = torque_limit(demand,velocity,torch.tensor(20.2),torch.tensor(23.4),13.5,30.)
        _,terms,_ = self.evaluate(torque=demand,torque_lower=-limit,torque_upper=limit)
        expected = -.1*.02*(demand.abs()-.9*limit).clamp_min(0).sum(-1)
        torch.testing.assert_close(terms['joint_torque_limit'],expected)
        self.assertLess(terms['joint_torque_limit'][1], terms['joint_torque_limit'][0])
        _,at_boundary,_ = self.evaluate(torque=.9*limit,torque_lower=-limit,torque_upper=limit)
        torch.testing.assert_close(at_boundary['joint_torque_limit'],torch.zeros(2))
        _,negative,_ = self.evaluate(torque=-demand,torque_lower=-limit,torque_upper=limit)
        torch.testing.assert_close(negative['joint_torque_limit'],expected)

    def test_static_effort_penalty_thresholds(self):
        limit = torch.tensor([23.7,23.7,45.43]*4)
        demand = (.9*limit).repeat(2,1)
        demand[1,0] += 10.
        _,terms,_ = self.evaluate(torque=demand,torque_lower=-limit,torque_upper=limit)
        torch.testing.assert_close(terms['joint_torque_limit'],torch.tensor([0.,-.02]))

    def test_invalid_contract(self):
        self.c.terms.survival.tracking = True
        with self.assertRaises(ValueError):
            validate_config(self.c)

    def test_raw_action_limits_use_squared_excess_mean_and_dt(self):
        self.assertIn('joint_position_limit', self.c.terms)
        self.assertEqual(self.c.terms.raw_action_limits.weight, 0.0)
        _, disabled, _ = self.evaluate(raw_action=torch.full((2,12),100.))
        torch.testing.assert_close(disabled['raw_action_limits'],torch.zeros(2))
        self.c.terms.raw_action_limits.weight = -0.1
        action = torch.zeros(2,12)
        action[0,:4] = torch.tensor([3.,-3.,2.99,-2.99])
        action[1,:2] = torch.tensor([4.,-5.])
        _,terms,kernels = self.evaluate(raw_action=action)
        torch.testing.assert_close(terms['raw_action_limits'],torch.tensor([0.,-.1*.02*5/12]))
        self.assertEqual(kernels.shape[-1],5)
        self.c.terms.raw_action_limits.parameters.threshold = 1.
        _,terms,_ = self.evaluate(raw_action=torch.full((2,12),2.),dt=1.)
        torch.testing.assert_close(terms['raw_action_limits'],torch.full((2,),-.1))
        del self.c.terms['raw_action_limits']
        _,terms,_ = self.evaluate(raw_action=action)
        self.assertNotIn('raw_action_limits',terms)

    def test_raw_action_threshold_validation(self):
        for threshold in (0.,-1.,float('nan'),float('inf')):
            with self.subTest(threshold=threshold):
                self.c.terms.raw_action_limits.parameters.threshold = threshold
                with self.assertRaisesRegex(ValueError,'positive threshold'):
                    validate_config(self.c)

    def test_reward_does_not_require_reference_contacts(self):
        names = list(self.c.zest.keybody_names)
        motion = NS(manifest={'base_body_name':'base'},arrays={
            'body_names':np.array(['base']+names),'contact_names':np.array(names),
            'contact_state':np.array([[1,0,-1,0]])})
        check_reward_reference(self.c,motion,{'body_names':['base']+names})
        del motion.arrays['contact_state']
        del motion.arrays['contact_names']
        check_reward_reference(self.c,motion,{'body_names':['base']+names})
