"""Exercise the backend's state assembly without importing Isaac Sim."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch

from sim2real.mdp.zest import TrackingState

ROOT = Path(__file__).resolve().parents[2]


class BaseVelocityReferenceTests(unittest.TestCase):
    def test_reward_uses_link_origin_despite_different_com_velocity(self):
        tree = ast.parse((ROOT / 'src/sim2real/backends/isaaclab/joint_env.py').read_text())
        method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_get_rewards')
        # Execute the actual three state-assembly assignments, not a copied
        # implementation. Stop before reward/diagnostics and simulator updates.
        body = [node for node in method.body if isinstance(node,ast.Assign)
                and ast.unparse(node.targets[0]) in ('(data, ref)', 'current', 'reference')]
        self.assertEqual(len(body),3)
        velocity = torch.tensor([[.1, .2, .3]])
        quat = torch.tensor([[1., 0., 0., 0.]])
        data = NS(root_link_pos_w=torch.zeros(1, 3), root_link_quat_w=quat,
                  root_link_lin_vel_w=velocity, root_link_ang_vel_w=torch.zeros(1, 3),
                  body_lin_vel_w=(velocity + .3)[:, None, :],
                  body_ang_vel_w=torch.zeros(1, 1, 3),
                  joint_pos=torch.zeros(1, 12), joint_vel=torch.zeros(1, 12),
                  body_link_pos_w=torch.zeros(1, 1, 3), body_link_quat_w=quat[:, None, :])
        reference = dict(body_pos_w=data.body_link_pos_w, body_quat_w=data.body_link_quat_w,
                         body_lin_vel_w=velocity[:, None, :], body_ang_vel_w=data.body_ang_vel_w,
                         joint_pos=data.joint_pos, joint_vel=data.joint_vel, contact_state=torch.ones(1, 1))
        env = NS(robot=NS(data=data, body_names=['base']), step_reference=reference,
                 frames=torch.tensor([0]), joint_ids=list(range(12)), keybody_ids=[0],
                 reference_keybody_ids=[0], reference_keybody_contact_ids=[0], base_index=0,
                 scene=NS(env_origins=torch.zeros(1, 3)), asset={'base_body_name': 'base'},
                 foot_contact=NS(data=None))
        namespace = {'self': env, 'TrackingState': TrackingState}
        exec(compile(ast.Module(body=body, type_ignores=[]), '<backend-state-assembly>', 'exec'), namespace)
        actual, target = namespace['current'], namespace['reference']
        torch.testing.assert_close(actual.base_lin_vel_w, velocity)
        error = (actual.base_lin_vel_w - target.base_lin_vel_w).square().sum(-1)
        torch.testing.assert_close(torch.exp(-.25*error/.6**2),torch.ones(1))
        self.assertFalse(torch.equal(actual.base_lin_vel_w, data.body_lin_vel_w[:, 0]))
