# Archived: retired grouped/initialization DR contract.
from pathlib import Path
import unittest
import numpy as np
import torch
from sim2real.tasks.foot_disk_reset import sample_foot_disk
from sim2real.config.runtime import compose_experiment
from sim2real.artifacts.kinematics import forward

ROOT = Path(__file__).resolve().parents[2]


class FootDiskTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8)
        self.names = [f'{leg}_{part}_joint' for leg in ('FR','FL','RR','RL')
                      for part in ('hip','thigh','calf')]
        self.q = torch.tensor([0.,.8,-1.5]*4).repeat(256,1)
        self.r = torch.tensor([1.,0.,0.,0.]).repeat(256,1)
        self.lo = torch.tensor([-.8,-1.,-2.7]*4)
        self.hi = torch.tensor([.8,2.,-.84]*4)

    def test_disk_bounds_height_distribution_and_input_unchanged(self):
        before = self.q.clone()
        out, rejected, actual = sample_foot_disk(self.q,self.r,self.names,self.lo,self.hi,.05)
        torch.testing.assert_close(self.q,before)
        self.assertLess(float(rejected.float().mean()),.02)
        self.assertLessEqual(float(actual[...,:2].norm(dim=-1).max()),.050001)
        self.assertLess(float(actual[...,2].abs().max()),.0001)
        self.assertAlmostEqual(float(actual[...,:2].norm(dim=-1).mean()),2*.05/3,delta=.002)
        self.assertTrue(bool(((out>=self.lo)&(out<=self.hi)).all()))

    def test_limit_failure_falls_back(self):
        out,rejected,actual = sample_foot_disk(self.q,self.r,self.names,self.q[0],self.q[0],.05)
        self.assertTrue(bool(rejected.all()))
        torch.testing.assert_close(out,self.q)
        torch.testing.assert_close(actual,torch.zeros_like(actual))

    def test_zero_radius(self):
        out,rejected,actual = sample_foot_disk(self.q,self.r,self.names,self.lo,self.hi,0.)
        self.assertFalse(bool(rejected.any()))
        torch.testing.assert_close(out,self.q)
        torch.testing.assert_close(actual,torch.zeros_like(actual))

    def test_world_xy_against_training_urdf_with_tilted_base(self):
        r=torch.randn_like(self.r); r/=r.norm(dim=-1,keepdim=True)
        out,_,actual=sample_foot_disk(self.q,r,self.names,self.lo,self.hi,.05)
        urdf=ROOT/'assets/robots/go2/isaaclab/urdf/go2_description.urdf'
        p=np.zeros((len(out),3))
        old=forward(urdf,'base',p,r.numpy(),self.names,self.q.numpy())
        new=forward(urdf,'base',p,r.numpy(),self.names,out.numpy())
        offsets=np.stack([new[f'{leg}_foot'][0]-old[f'{leg}_foot'][0]
                          for leg in ('FL','FR','RL','RR')],axis=1)
        np.testing.assert_allclose(offsets,actual.numpy(),atol=2.e-7)

    def test_experiment_scoped(self):
        world=compose_experiment(ROOT,['experiment=kuabu_freebase_stepping_dr_world',
                                      'train.resume_mode=none']).config
        ik=compose_experiment(ROOT,['experiment=keyframe_kuabu']).config
        self.assertEqual(world.randomization.reset.mode,'foot_disk')
        self.assertEqual(world.randomization.reset.foot_radius_m,.05)
        self.assertEqual(ik.randomization.reset.mode,'joint_position')


if __name__ == '__main__':
    unittest.main()
