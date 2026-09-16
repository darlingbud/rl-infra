# Archived historical reward/observation contract; not part of active runtime.
"""Numerical parity with legacy source, without importing its project or simulator."""
import ast
import copy
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch
from omegaconf import open_dict, read_write
from sim2real.config.runtime import compose_experiment
from sim2real.mdp.zest import TrackingState, orientation_error_squared
from sim2real.mdp.stepping_legacy import evaluate, reference_touchdown_mask


ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT.parent/'source/unitree_rl_lab/unitree_rl_lab/tasks/mimic'


def legacy_functions(path, namespace):
    tree = ast.parse(path.read_text())
    tree.body = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]+[
        node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), namespace)


class LegacySteppingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        self.c = compose_experiment(ROOT, ['experiment=kuabu_freebase_stepping', 'reward=stepping_legacy', 'task=joint_tracking']).config
        self.names = ['FL_foot','FR_foot','RL_foot','RR_foot']

    def state(self):
        q = torch.randn(8,4); q /= q.norm(dim=-1,keepdim=True)
        feet_q = torch.randn(8,4,4); feet_q /= feet_q.norm(dim=-1,keepdim=True)
        return TrackingState(torch.randn(8,3)*.1,q,torch.randn(8,3),torch.randn(8,3),
            torch.randn(8,12)*.2,torch.randn(8,4,3)*.1,feet_q,torch.randn(8,12))

    def test_legacy_math_and_weights_with_world_foot_target(self):
        current, ref = self.state(), self.state()
        actions, previous = torch.randn(8,12)*20, torch.randn(8,12)*20
        acceleration, torque = torch.randn(8,12)*300, torch.randn(8,12)*40
        lower, upper, effort = -torch.ones(8,12)*.1,torch.ones(8,12)*.1,torch.ones(8,12)*20
        terminated = torch.arange(8)%2 == 0
        schedule = torch.randint(0,2,(10,4)).float()
        frames = torch.arange(8)
        steps = torch.tensor([0,1,24,25,26,40,90,500])
        forces = torch.randn(8,4,3)*150
        history = torch.randn(8,3,4,3)*200
        velocity = torch.randn(8,4,3)*.1
        kw = dict(foot_velocity=velocity,contact_force=forces,contact_history=history,
                  contact_schedule=schedule,frames=frames,episode_steps=steps)
        args = (current,ref,actions,previous,acceleration,torque,lower,upper,effort,terminated,self.c.reward)
        total, terms = evaluate(*args,.02,**kw)
        sensor = NS(data=NS(net_forces_w=forces,net_forces_w_history=history))
        robot = NS(data=NS(joint_acc=acceleration,joint_pos=current.joint_pos,
            computed_torque=torque,joint_effort_limits=effort,soft_joint_pos_limits=torch.stack((lower,upper),-1)))
        command = NS(cfg=NS(body_names=self.names),contacts=schedule[frames],
            motion=NS(contacts=schedule),time_steps=frames,episode_reference_foot_pos_w=ref.keybody_pos_w,
            anchor_pos_w=ref.base_pos_w,robot_anchor_pos_w=current.base_pos_w,
            anchor_quat_w=ref.base_quat_w,robot_anchor_quat_w=current.base_quat_w,
            anchor_lin_vel_w=ref.base_lin_vel_w,robot_anchor_lin_vel_w=current.base_lin_vel_w,
            anchor_ang_vel_w=ref.base_ang_vel_w,robot_anchor_ang_vel_w=current.base_ang_vel_w,
            joint_pos=ref.joint_pos,robot_joint_pos=current.joint_pos,
            joint_vel=ref.joint_vel,robot_joint_vel=current.joint_vel,
            # Deliberate deviation: feed the fixed world target to legacy math.
            body_pos_relative_w=ref.keybody_pos_w,robot_body_pos_w=current.keybody_pos_w,
            robot_body_lin_vel_w=velocity)
        class Scene(dict):
            pass
        scene = Scene(robot=robot,contact_forces=sensor)
        scene.sensors = {'contact_forces':sensor}
        env = NS(scene=scene,episode_length_buf=steps,
                 command_manager=NS(get_term=lambda _:command),
                 action_manager=NS(action=actions,prev_action=previous))
        def entity(name, **kwargs):
            return NS(name=name,body_ids=list(range(4)),joint_ids=list(range(12)),**kwargs)
        ns = dict(torch=torch,math=math,SceneEntityCfg=entity,FOOT_NAMES=self.names,
                  quat_error_magnitude=lambda a,b:orientation_error_squared(a,b).sqrt(),
                  configclass=lambda cls:cls,RewTerm=lambda **kwargs:NS(**kwargs))
        legacy_functions(LEGACY/'mdp/rewards.py',ns)
        mdp = NS(**{k:v for k,v in ns.items() if callable(v)})
        mdp.is_alive = lambda env:(~terminated).float()
        ns['mdp'] = mdp
        legacy_functions(LEGACY/'robots/go2_stepping/reward_math.py',ns)
        legacy_functions(LEGACY/'robots/go2_stepping/rewards_cfg.py',ns)
        legacy = ns['Go2SteppingRewardsCfg']()
        configured = {k:v for k,v in vars(type(legacy)).items() if isinstance(v,NS)}
        self.assertEqual(set(terms),set(configured))
        for name, term in configured.items():
            self.assertEqual(term.weight,self.c.reward.terms[name].weight)
            expected = term.func(env,**getattr(term,'params',{}))*term.weight*.02
            torch.testing.assert_close(terms[name],expected,msg=name)
        half, half_terms = evaluate(*args,.01,**kw)
        torch.testing.assert_close(total,2*half)
        for name in terms:
            torch.testing.assert_close(terms[name],2*half_terms[name])

    def foot_reward(self, current, ref):
        zeros = torch.zeros_like(current.joint_pos)
        _, terms = evaluate(current,ref,zeros,zeros,zeros,zeros,
            zeros-10,zeros+10,zeros+100,torch.zeros(8,dtype=torch.bool),self.c.reward,.02,
            foot_velocity=torch.zeros(8,4,3),contact_force=torch.zeros(8,4,3),
            contact_history=None,contact_schedule=torch.ones(1,4),
            frames=torch.zeros(8,dtype=torch.long),episode_steps=torch.zeros(8))
        return terms['foot_position']

    def test_optional_raw_action_limits(self):
        config = compose_experiment(ROOT, ['experiment=kuabu_freebase_stepping']).config.reward
        self.assertEqual(config.terms.joint_acceleration.weight, -.00001)
        self.assertNotIn('joint_limits',config.terms)
        self.assertEqual(config.terms.raw_action_limits.parameters.threshold, 3.)
        self.assertEqual(config.terms.raw_action_limits.weight, -.1)
        state = self.state()
        zeros = torch.zeros_like(state.joint_pos)
        actions = torch.tensor([0., 2.9, 3., -3., 3.5, -3.5, 4., 0.])[:, None].expand(-1, 12).clone()
        actions[-1, 0] = 4.
        def run(config, dt):
            return evaluate(state,state,actions,actions,zeros,zeros,
                zeros-10,zeros+10,zeros+100,torch.zeros(8,dtype=torch.bool),config,dt,
                foot_velocity=torch.zeros(8,4,3),contact_force=torch.zeros(8,4,3),
                contact_history=None,contact_schedule=torch.ones(1,4),
                frames=torch.zeros(8,dtype=torch.long),episode_steps=torch.zeros(8))
        total, terms = run(config, .02)
        self.assertEqual(set(terms),set(config.terms))
        for name in ['stance_velocity','foot_impact','foot_swing_height','foothold_position']:
            self.assertNotIn(name,terms)
        expected = torch.tensor([0., 0., 0., 0., .25, .25, 1., 1./12]) * -.1 * .02
        torch.testing.assert_close(terms['raw_action_limits'], expected)
        torch.testing.assert_close(run(config, .01)[1]['raw_action_limits'], expected / 2)
        without = copy.deepcopy(config)
        with read_write(without), open_dict(without.terms):
            del without.terms['raw_action_limits']
        old_total, old_terms = run(without, .02)
        self.assertNotIn('raw_action_limits', old_terms)
        torch.testing.assert_close(total, old_total + expected)

    def test_world_foot_tracking_penalizes_whole_robot_translation(self):
        ref = self.state(); current = copy.deepcopy(ref)
        torch.testing.assert_close(self.foot_reward(current,ref),torch.full((8,),.04))
        shift = torch.tensor([.03,0.,0.])
        current.base_pos_w += shift
        current.keybody_pos_w += shift
        torch.testing.assert_close(self.foot_reward(current,ref),torch.full((8,),.04*math.exp(-1)))
        # Common environment placement must not change the reward.
        before = self.foot_reward(current,ref)
        for state in (current,ref):
            state.base_pos_w += torch.tensor([3.,4.,0.])
            state.keybody_pos_w += torch.tensor([3.,4.,0.])
        torch.testing.assert_close(self.foot_reward(current,ref),before)

    def test_world_target_does_not_follow_base_yaw(self):
        ref = self.state(); current = copy.deepcopy(ref)
        ref.base_quat_w[:] = torch.tensor([1.,0.,0.,0.])
        current.base_quat_w[:] = torch.tensor([math.sqrt(.5),0.,0.,math.sqrt(.5)])
        # Changing only the base orientation must not move foot targets.
        torch.testing.assert_close(self.foot_reward(current,ref),torch.full((8,),.04))
        relative = ref.keybody_pos_w-ref.base_pos_w[:,None]
        current.keybody_pos_w = current.base_pos_w[:,None]+torch.stack(
            (-relative[...,1],relative[...,0],relative[...,2]),-1)
        expected = .04*torch.exp(-(current.keybody_pos_w-ref.keybody_pos_w).square().sum((-2,-1))/.06**2)
        torch.testing.assert_close(self.foot_reward(current,ref),expected)
        self.assertTrue((expected < .04).all())

    def test_touchdown_wraps_and_grace_is_not_trajectory_phase(self):
        contacts = torch.tensor([[1.],[1.],[0.]])
        self.assertEqual(reference_touchdown_mask(contacts,torch.tensor([0,1,2]),2).flatten().tolist(),[True,True,False])

    def test_touchdown_tracks_current_reference_and_preserves_masks(self):
        ref = self.state(); current = copy.deepcopy(ref)
        zeros = torch.zeros_like(current.joint_pos)
        forces = torch.zeros(8,4,3); forces[...,2] = 10
        schedule = torch.tensor([[0.]*4,[1.]*4,[1.]*4,[1.]*4])
        frames = torch.ones(8,dtype=torch.long)
        steps = torch.full((8,),25)
        def penalty():
            return evaluate(current,ref,zeros,zeros,zeros,zeros,
                zeros-10,zeros+10,zeros+100,torch.zeros(8,dtype=torch.bool),self.c.reward,.02,
                foot_velocity=torch.zeros(8,4,3),contact_force=forces,contact_history=None,
                contact_schedule=schedule,frames=frames,episode_steps=steps)[1]['foothold_position']
        torch.testing.assert_close(penalty(),torch.zeros(8))
        # Move both feet and their trajectory target: no reset-position penalty.
        ref.keybody_pos_w += torch.tensor([.1,.2,0.])
        current.keybody_pos_w = ref.keybody_pos_w.clone()
        torch.testing.assert_close(penalty(),torch.zeros(8))
        current.keybody_pos_w[...,0] += .05
        torch.testing.assert_close(penalty(),torch.full((8,),-.25*.5*.02))
        steps[:] = 24
        torch.testing.assert_close(penalty(),torch.zeros(8))
        steps[:] = 25; frames[:] = 3
        torch.testing.assert_close(penalty(),torch.zeros(8))
        frames[:] = 1; forces.zero_()
        torch.testing.assert_close(penalty(),torch.zeros(8))

    def test_legacy_reward_override_preserves_explicit_action_change(self):
        from omegaconf import OmegaConf
        a = OmegaConf.to_container(compose_experiment(ROOT,['experiment=kuabu_freebase_dynamics']).config,resolve=True)
        b = OmegaConf.to_container(self.c,resolve=True)
        self.assertTrue(a['action'].pop('clip_target_to_limits'))
        self.assertFalse(b['action'].pop('clip_target_to_limits'))
        self.assertEqual(b['train'].pop('num_envs'),10240)
        self.assertEqual(b['train'].pop('iterations'),3000)
        a['train'].pop('num_envs'); a['train'].pop('iterations')
        for field in ('name','reward'):
            a.pop(field); b.pop(field)
        self.assertEqual(a,b)


if __name__ == '__main__':
    unittest.main()
