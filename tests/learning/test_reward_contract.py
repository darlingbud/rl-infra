from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import math
import unittest
import numpy as np
from omegaconf import OmegaConf
import torch
from sim2real.mdp.zest import TrackingState, evaluate, validate_config, rotate, multiply
from sim2real.motions.requirements import check_reward_reference
from sim2real.motions.validation import MotionValidationError


class RewardContractTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        self.c = OmegaConf.load(root/'configs/learning/reward/default.yaml')
        self.c.zest.keybody_names = ['FL_foot','FR_foot','RL_foot','RR_foot']
        validate_config(self.c)

    def state(self):
        return TrackingState(torch.zeros(2,3),torch.tensor([[1.,0,0,0]]).repeat(2,1),
                             torch.zeros(2,3),torch.zeros(2,3),torch.zeros(2,12),
                             torch.zeros(2,4,3),torch.tensor([1.,0,0,0]).repeat(2,4,1),
                             keybody_contact=torch.ones(2,4))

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
        self.assertEqual(len(terms),14)
        torch.testing.assert_close(total,torch.full((2,),.16))
        torch.testing.assert_close(kernels,torch.ones(2,7))

    def test_resolved_runtime_config_preserves_every_term(self):
        from sim2real.config.schema import Reward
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
        torch.testing.assert_close(kernels,torch.ones(2,7))

    def test_slip_reference_mask_not_force(self):
        r = self.state()
        r.keybody_contact[:] = torch.tensor([1.,0.,1.,0.])
        v = torch.zeros(2,4,3)
        v[:,:,0] = torch.tensor([4.,100.,1.,100.])
        _,terms,_ = self.evaluate(reference=r,foot_velocity_w=v,dt=1.)
        torch.testing.assert_close(terms['feet_slip'],torch.full((2,),-.15))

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
        torch.testing.assert_close(kernels[:,5:],torch.ones(2,2))

    def test_sigma_dimension_and_survival(self):
        c = self.state()
        c.keybody_pos_w[:,:,0] = .1
        _,terms,kernels = self.evaluate(c,terminated=torch.tensor([True,False]))
        torch.testing.assert_close(kernels[:,5],torch.full((2,),math.exp(-.25)))
        torch.testing.assert_close(terms['survival'],torch.tensor([0.,.02]))

    def test_unsquared_regularizers(self):
        action = torch.zeros(2,12)
        action[:,:2] = torch.tensor([3.,4.])
        _,terms,_ = self.evaluate(raw_action=action,joint_acceleration=action,dt=1.)
        torch.testing.assert_close(terms['action_smoothness'],torch.full((2,),-.75))
        torch.testing.assert_close(terms['joint_acceleration'],torch.full((2,),-5e-5))

    def test_invalid_contract(self):
        self.c.terms.survival.tracking = True
        with self.assertRaises(ValueError):
            validate_config(self.c)

    def test_unknown_reference_contacts_rejected(self):
        names = list(self.c.zest.keybody_names)
        motion = NS(manifest={'base_body_name':'base'},arrays={
            'body_names':np.array(['base']+names),'contact_names':np.array(names),
            'contact_state':np.array([[1,0,-1,0]])})
        with self.assertRaises(MotionValidationError):
            check_reward_reference(self.c,motion,{'body_names':['base']+names})
