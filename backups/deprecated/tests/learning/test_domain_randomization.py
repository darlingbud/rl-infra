# Archived: retired grouped/initialization DR contract.
"""DR contract, command timing and PhysX-adapter tests without a simulator."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from omegaconf import OmegaConf

from sim2real.config.runtime import compose_experiment, ConfigurationError
from sim2real.tasks.domain_randomization import CommandRandomization, level, sample
from sim2real.backends.isaaclab.domain_randomization import DomainRandomization
from sim2real.learning.metrics import RolloutMetrics
from sim2real.tasks.go2_reset import sample_initial_state, feet

ROOT = Path(__file__).resolve().parents[2]


def config(*overrides):
    return compose_experiment(ROOT,['experiment=keyframe_kuabu','randomization=go2_sim2real',*overrides]).config


class DRTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)

    def test_profile_and_validation(self):
        c = config()
        self.assertTrue(c.randomization.enabled)
        self.assertEqual(level(c.randomization,'c1'),1.)
        self.assertEqual(level(config('+randomization.levels.c2=0.3').randomization,'c2'),.3)
        self.assertFalse(compose_experiment(ROOT,['experiment=keyframe_kuabu']).config.randomization.enabled)
        for override in ('randomization.actuator.delay_seconds=[0,0.1]',
                         'randomization.dynamics.mass_scale=[0,1]',
                         'randomization.actuator.target_tau=[-1,1]',
                         'randomization.dynamics.restitution=[0,2]',
                         'randomization.push_interval_s=[0,1]',
                         '+randomization.levels.c5=1',
                         '+randomization.levels.c1=.nan',
                         'randomization.initial_state_level=2',
                         '+randomization.observation_noise.typo=0.1'):
            with self.subTest(override=override), self.assertRaises(ConfigurationError):
                config(override)

    def test_zero_strength_identity_and_sampling(self):
        torch.testing.assert_close(sample([.9,1.1],0.,(200,),'cpu',1.),torch.ones(200))
        a = sample([.8,1.2],.5,(1000,),'cpu',1.)
        self.assertTrue(bool(((a >= .9) & (a <= 1.1)).all()))
        cmd = CommandRandomization(config('randomization.level=0').randomization,4,12,'cpu',.005,4)
        cmd.reset(torch.arange(4),torch.zeros(4,12))
        target = torch.randn(4,12)
        cmd.process(target)
        for _ in range(4):
            torch.testing.assert_close(cmd.apply(),target)

    def test_delay_at_physics_resolution_and_reset_no_leak(self):
        c = config('randomization.actuator.delay_seconds=[0.01,0.01]',
                   'randomization.actuator.actuator_bias=[0.0,0.0]').randomization
        cmd = CommandRandomization(c,3,2,'cpu',.005,4)
        cmd.reset(torch.arange(3),torch.zeros(3,2))
        cmd.process(torch.ones(3,2))
        for expected in (0.,0.,1.,1.):
            torch.testing.assert_close(cmd.apply(),torch.full((3,2),expected))
        old = cmd.current.clone()
        cmd.reset(torch.tensor([1]),torch.full((1,2),7.))
        torch.testing.assert_close(cmd.current[[0,2]],old[[0,2]])
        torch.testing.assert_close(cmd.previous[1],torch.full((2,),7.))
        torch.testing.assert_close(cmd.current[1],torch.full((2,),7.))

    def test_actor_noise_and_calibration_never_mutate_critic(self):
        c = config().randomization
        cmd = CommandRandomization(c,3,12,'cpu',.005,4)
        cmd.reset(torch.arange(3),torch.zeros(3,12))
        state = {key:torch.zeros(3,12) for key in c.observation_noise}
        state['nominal_joint_target'] = torch.ones(3,12)
        out = cmd.actor_state(state)
        self.assertGreater(out['joint_pos_rel'].abs().sum().item(),0.)
        for key in c.observation_noise:
            torch.testing.assert_close(state[key],torch.zeros_like(state[key]))
        torch.testing.assert_close(out['nominal_joint_target'],state['nominal_joint_target'])

    def test_filter_and_substep_fractional_rounding(self):
        c = config('randomization.actuator.target_tau=[0.04,0.04]',
                   'randomization.actuator.delay_seconds=[0.0025,0.0025]',
                   'randomization.actuator.actuator_bias=[0.0,0.0]').randomization
        cmd = CommandRandomization(c,10000,1,'cpu',.005,4)
        cmd.reset(torch.arange(10000),torch.zeros(10000,1))
        self.assertAlmostEqual(cmd.delay.float().mean().item(),.5,delta=.025)
        cmd.process(torch.ones(10000,1))
        torch.testing.assert_close(cmd.current,torch.full((10000,1),.5))

    def test_initial_pose_ik_collision_fallback_and_reference_unchanged(self):
        from sim2real.tasks.reset_noise import ResetGeometry
        c = config('randomization.initial_state_level=1').randomization
        with np.load(ROOT/'assets/motions/side_step_keyframe/motion.npz') as data:
            names = data['joint_names'].tolist()
            base = data['body_names'].tolist().index('base')
            q = torch.tensor(data['joint_pos'][:24],dtype=torch.float32)
            p = torch.tensor(data['body_pos_w'][:24,base],dtype=torch.float32)
            r = torch.tensor(data['body_quat_w'][:24,base],dtype=torch.float32)
        checker = ResetGeometry(ROOT/'assets/robots/go2/isaaclab/urdf/go2_description.urdf','base',names)
        valid = lambda p,r,q: checker.valid(p,r,q,0.,.001,True)
        original = q.clone()
        result = sample_initial_state(p,r,q,names,c,c.reset,-4.,4.,valid)
        self.assertTrue(bool(valid(*result[:3]).all()))
        self.assertTrue(bool((~result[3]).any()))
        torch.testing.assert_close(q,original)
        rejected = sample_initial_state(p,r,q,names,c,c.reset,-4.,4.,lambda p,r,q: torch.zeros(len(q),dtype=torch.bool))
        for expected,actual in zip((p,r,q),rejected):
            torch.testing.assert_close(expected,actual)
        self.assertTrue(bool(rejected[3].all()))


class View:
    def __init__(self):
        self.values = {'masses':torch.ones(4,2),'inertias':torch.ones(4,2,9),
                       'coms':torch.zeros(4,2,7),
                       'material_properties':torch.tensor([.8,.8,0.]).repeat(4,3,1)}
        self.get_calls = {key:0 for key in self.values}
        self.set_calls = {key:0 for key in self.values}

    def __getattr__(self,name):
        if name.startswith('get_'):
            def read():
                self.get_calls[name[4:]] += 1
                return self.values[name[4:]].clone()
            return read
        if name.startswith('set_'):
            def write(value,ids):
                self.set_calls[name[4:]] += 1
                self.values[name[4:]][ids] = value[ids]
            return write
        raise AttributeError(name)


class AdapterTests(unittest.TestCase):
    def test_external_push_and_privileged_bounds_follow_c3(self):
        from sim2real.tasks.foot_force import FootForcePulses
        env = self.fake_env('+randomization.external_force_group=c3',
                            '+randomization.levels.c3=0.5', '+randomization.levels.c4=0',
                            'randomization.push_velocity.x=[0.1,0.1]')
        dr = DomainRandomization(env)
        dr.c.foot_force.enabled = True
        dr.foot_pulses = FootForcePulses(dr.c.foot_force, 4, 'cpu', env.step_dt)
        dr._write_foot_force = lambda: None
        dr.push_remaining.zero_()
        dr.foot_pulses.wait.zero_()
        dr.step()
        torch.testing.assert_close(env.robot.data.root_vel_w[:,0],torch.full((4,),.05))
        self.assertTrue(bool(dr.foot_pulses.force.any()))
        self.assertLessEqual(float(dr.foot_pulses.force.norm(dim=-1).max()),10.)
        obs = dr.critic_state()
        torch.testing.assert_close(obs['dr_push_bounds'][:,0],torch.full((4,),.05))
        dr.c.levels.c3, dr.c.levels.c4 = 0., 1.
        env.robot.data.root_vel_w.fill_(1.)
        dr.push_remaining.zero_()
        dr.foot_pulses.wait.zero_()
        dr.step()
        self.assertFalse(bool(dr.foot_pulses.force.any()))
        torch.testing.assert_close(env.robot.data.root_vel_w,torch.ones(4,6))

    def test_critic_reports_effective_subset_parameters_in_policy_order(self):
        env = self.fake_env('randomization.dynamics.mass_scale=[1.1,1.1]',
                            'randomization.actuator.stiffness_scale=[0.9,1.1]')
        dr = DomainRandomization(env)
        ids = torch.tensor([1,3])
        dr.reset(ids,torch.zeros(2,3))
        obs = dr.critic_state()
        torch.testing.assert_close(obs['dr_mass'][ids],torch.full((2,2),1.1))
        torch.testing.assert_close(obs['dr_mass'][[0,2]],torch.ones(2,2))
        act = env.robot.actuators['joints']
        physical = torch.empty(4,3)
        physical[:,act.joint_indices] = act.stiffness/20.
        torch.testing.assert_close(obs['dr_kp'],physical[:,env.joint_ids])
        frozen = obs['dr_kp'].clone()
        OmegaConf.set_readonly(env.project_config,False)
        env.project_config.randomization.level = 0.
        dr.set_iteration(10)
        torch.testing.assert_close(dr.critic_state()['dr_kp'],frozen)
        dr.reset(torch.tensor([1]),torch.zeros(1,3))
        torch.testing.assert_close(dr.critic_state()['dr_kp'][1],torch.ones(3))
        torch.testing.assert_close(dr.critic_state()['dr_kp'][3],frozen[3])

    def fake_env(self, *overrides):
        c = config(*overrides)
        view = View()
        actuator = SimpleNamespace(stiffness=torch.full((4,3),20.),damping=torch.ones(4,3),
                                   effort_limit=torch.full((4,3),30.),joint_indices=torch.tensor([2,0,1]))
        data = SimpleNamespace(joint_effort_limits=torch.full((4,3),30.),root_vel_w=torch.ones(4,6))
        robot = SimpleNamespace(root_physx_view=view,body_names=['leg','base'],num_joints=3,
                                actuators={'joints':actuator},data=data)
        robot.write_joint_effort_limit_to_sim = lambda values,env_ids: data.joint_effort_limits.__setitem__(env_ids,values)
        robot.write_root_velocity_to_sim = lambda values,env_ids: data.root_vel_w.__setitem__(env_ids,values)
        return SimpleNamespace(project_config=c,robot=robot,num_envs=4,joint_ids=[1,2,0],
                               device='cpu',physics_dt=.005,step_dt=.02,cfg=SimpleNamespace(decimation=4),
                               asset={'base_body_name':'base'},metrics=RolloutMetrics())

    def test_subset_nominal_no_drift_and_strength_actual_path(self):
        env = self.fake_env('randomization.dynamics.mass_scale=[1.1,1.1]',
                            'randomization.actuator.motor_strength_scale=[0.85,0.85]',
                            'randomization.dynamics.com_x=[0.015,0.015]')
        dr = DomainRandomization(env)
        ids = torch.tensor([1,3])
        for _ in range(3):
            dr.reset(ids,torch.zeros(2,3))
        values = env.robot.root_physx_view.values
        torch.testing.assert_close(values['masses'][ids],torch.full((2,2),1.1))
        torch.testing.assert_close(values['inertias'][ids],torch.full((2,2,9),1.1))
        torch.testing.assert_close(values['coms'][ids,1,0],torch.full((2,),.015))
        torch.testing.assert_close(values['masses'][[0,2]],torch.ones(2,2))
        torch.testing.assert_close(values['coms'][ids,0],torch.zeros(2,7))
        torch.testing.assert_close(env.robot.actuators['joints'].effort_limit[ids],torch.full((2,3),25.5))
        torch.testing.assert_close(env.robot.data.joint_effort_limits[ids],torch.full((2,3),25.5))
        for key,nominal in dr.nominal.items():
            torch.testing.assert_close(values[key][[0,2]],nominal[[0,2]])

    def test_zero_level_preserves_physical_values_and_push_components(self):
        env = self.fake_env('randomization.level=0')
        dr = DomainRandomization(env)
        initial_gets = dict(env.robot.root_physx_view.get_calls)
        dr.reset(torch.arange(4),torch.zeros(4,3))
        for key,nominal in dr.nominal.items():
            torch.testing.assert_close(env.robot.root_physx_view.values[key],nominal)
        self.assertEqual(env.robot.root_physx_view.get_calls,initial_gets)
        self.assertFalse(any(env.robot.root_physx_view.set_calls.values()))
        dr.push_remaining.zero_()
        dr.step()
        torch.testing.assert_close(env.robot.data.root_vel_w,torch.ones(4,6))
        active = DomainRandomization(self.fake_env())
        active.push_remaining[:] = 1.
        active.push_remaining[1] = 0.
        active.step()
        velocity = active.robot.data.root_vel_w
        self.assertTrue(bool((velocity[1,:2].abs() <= .3).all()))
        torch.testing.assert_close(velocity[1,2:],torch.ones(4))
        torch.testing.assert_close(velocity[[0,2,3]],torch.ones(3,6))

    def test_reset_reuses_cached_full_physx_tensors_and_restores_once(self):
        env = self.fake_env('randomization.dynamics.mass_scale=[1.1,1.1]')
        dr = DomainRandomization(env)
        initial_gets = dict(env.robot.root_physx_view.get_calls)
        ids = torch.tensor([1,3])
        dr.reset(ids,torch.zeros(2,3))
        self.assertEqual(env.robot.root_physx_view.get_calls,initial_gets)
        self.assertEqual(set(env.robot.root_physx_view.set_calls.values()),{1})
        dr.c.level = 0.
        dr.c.levels = {key:0. for key in ('c1','c2','c3','c4')}
        dr.reset(ids,torch.zeros(2,3))
        self.assertEqual(set(env.robot.root_physx_view.set_calls.values()),{2})
        dr.reset(ids,torch.zeros(2,3))
        self.assertEqual(set(env.robot.root_physx_view.set_calls.values()),{2})
        for key,nominal in dr.nominal.items():
            torch.testing.assert_close(env.robot.root_physx_view.values[key],nominal)


if __name__ == '__main__':
    unittest.main()
