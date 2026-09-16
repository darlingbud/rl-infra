# Archived historical reward/observation contract; not part of active runtime.
from pathlib import Path
import math
import unittest
import torch
from sim2real.config.runtime import compose_experiment
from sim2real.tasks.joint_tracking import termination_reasons

ROOT = Path(__file__).resolve().parents[2]


class SingleKernelConfigTests(unittest.TestCase):
    def test_two_stage_training_sizes(self):
        first=compose_experiment(ROOT,['experiment=kuabu_freebase_stepping']).config
        second=compose_experiment(ROOT,['experiment=kuabu_freebase_stepping_dr_grouped',
                                        'train.checkpoint=/tmp/source.pt']).config
        self.assertEqual(first.train.num_envs,10240)
        self.assertEqual(first.train.iterations,3000)
        self.assertFalse(first.randomization.enabled)
        self.assertTrue(first.motion_curriculum.gravity.enabled)
        self.assertEqual(second.train.num_envs,10240)
        self.assertEqual(second.train.iterations,30000)
        self.assertEqual(second.train.iteration_mode,'additional')
        self.assertEqual(second.train.resume_mode,'finetune')
        self.assertTrue(second.randomization.enabled)
        self.assertFalse(second.motion_curriculum.gravity.enabled)

    def test_full_position_and_yaw_termination(self):
        c=compose_experiment(ROOT,['experiment=kuabu_freebase_stepping']).config
        self.assertEqual(len(c.reward.terms),14)
        self.assertNotIn('joint_limits',c.reward.terms)
        self.assertEqual(c.robot.soft_joint_limit_factor,.9)
        for name in ['stance_velocity','foot_impact','foot_swing_height','foothold_position']:
            self.assertNotIn(name,c.reward.terms)
        self.assertEqual(c.reward.terms.joint_position.weight,1.5)
        self.assertEqual(c.reward.terms.joint_position.parameters.std,0.4156921938165305)
        self.assertEqual(c.reward.terms.survival.weight,1.)
        self.assertEqual(c.reward.terms.swing_force.weight,.75)
        self.assertEqual(c.reward.terms.foot_slip.weight,-.25)
        for name,std in [('base_linear_velocity',.30),('base_angular_velocity',.50),('joint_velocity',1.)]:
            self.assertEqual(c.reward.terms[name].weight,1.)
            self.assertEqual(c.reward.terms[name].parameters.std,std)
        for name,std in [('base_position',.07),('base_orientation',.21),('foot_position',.10)]:
            self.assertEqual(c.reward.terms[name].weight,3.)
            self.assertEqual(c.reward.terms[name].parameters.std,std)
            self.assertNotIn('std_wide',c.reward.terms[name].parameters)
        self.assertEqual(c.task.base_position_error_m,.15)
        self.assertEqual(c.task.base_orientation_error_rad,.45)
        self.assertEqual(c.task.foot_position_error_m,.15)
        p=torch.zeros(4,3,dtype=torch.float64); q=torch.tensor([[1.,0.,0.,0.]]*4,dtype=torch.float64)
        pos=p.clone(); pos[0,0]=.151;pos[1,0]=.149
        quat=q.clone()
        for i,angle in [(2,.451),(3,.449)]:
            quat[i]=torch.tensor([math.cos(angle/2),0,0,math.sin(angle/2)],dtype=torch.float64)
        feet=torch.zeros(4,4,3,dtype=torch.float64)
        reasons=termination_reasons(pos,p,quat,q,feet,feet,torch.zeros(4,3,1,3),c.task)
        self.assertEqual(reasons['base_position'].tolist(),[True,False,False,False])
        self.assertEqual(reasons['base_orientation'].tolist(),[False,False,True,False])
        self.assertNotIn('base_height',reasons)
