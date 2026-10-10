"""AMP 判别器：判别输入特征、网络结构与初始化、损失与奖励（对齐 MimicKit）。"""
import math
import unittest

import torch
from omegaconf import OmegaConf

from rl_infra.amp.discriminator import AMPDiscriminator
from rl_infra.amp.features import (axis_angle_to_quat, compute_disc_obs, disc_obs_frame_dim,
                                   joint_rotations, quat_to_tan_norm)
from rl_infra.amp.losses import discriminator_loss
from rl_infra.amp.reward import combined_reward, discriminator_reward


def _go2_batch(batch=2, steps=10, joints=12, keybodies=4):
    torch.manual_seed(0)
    shape_bt = (batch, steps)
    return dict(
        # ref_root_* 是每环境一个（MimicKit 的约定），不是每帧一个。
        ref_root_pos=torch.zeros(batch, 3),
        ref_root_rot=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(batch, 4).contiguous(),
        root_pos=torch.zeros(*shape_bt, 3),
        root_rot=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(*shape_bt, 4).contiguous(),
        root_vel=torch.zeros(*shape_bt, 3),
        root_ang_vel=torch.zeros(*shape_bt, 3),
        joint_rot=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(*shape_bt, joints, 4).contiguous(),
        dof_vel=torch.zeros(*shape_bt, joints),
        key_pos=torch.zeros(*shape_bt, keybodies, 3),
    )


class FeatureTests(unittest.TestCase):
    def test_disc_obs_dim_matches_mimickit_layout(self):
        # Go2：3+6+6*12+3*4 +3+3+12 = 111 维/帧；10 帧 → 1110。
        self.assertEqual(disc_obs_frame_dim(12, 4), 111)
        obs = compute_disc_obs(**_go2_batch())
        self.assertEqual(tuple(obs.shape), (2, 1110))

    def test_quat_to_tan_norm_returns_rotated_axes(self):
        half = math.pi / 4                                  # 绕 z 转 90°
        q = torch.tensor([[math.cos(half), 0.0, 0.0, math.sin(half)]])
        expected = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 1.0]])
        self.assertTrue(torch.allclose(quat_to_tan_norm(q), expected, atol=1e-6))

    def test_joint_rotations_is_hinge_about_axis(self):
        pos = torch.zeros(3, 2)
        pos[:, 1] = math.pi / 2                             # 第二个关节（y 轴）转 90°
        axes = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        rot = joint_rotations(pos, axes)
        self.assertEqual(tuple(rot.shape), (3, 2, 4))
        self.assertTrue(torch.allclose(rot[:, 0], torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(3, 4)))
        half = math.pi / 4
        self.assertTrue(torch.allclose(rot[:, 1], torch.tensor([math.cos(half), 0.0, math.sin(half), 0.0]).expand(3, 4),
                                       atol=1e-6))

    def test_heading_local_features_are_shape_stable(self):
        batch = _go2_batch(batch=2, steps=3)
        obs = compute_disc_obs(**batch, global_obs=False)
        self.assertEqual(tuple(obs.shape), (2, 3 * disc_obs_frame_dim(12, 4)))

    def test_key_pos_is_relative_to_frame_root(self):
        batch = _go2_batch(batch=1, steps=1)
        batch['root_pos'] = torch.full((1, 1, 3), 2.0)
        batch['key_pos'] = torch.full((1, 1, 4, 3), 5.0)
        obs = compute_disc_obs(**batch, global_obs=True, root_height_obs=True, dof_vel_obs=True)
        # 单帧布局 [root_pos 3 | root 6D 6 | 关节 6D 72 | key body 12 | vel 18]，
        # key body 相对位置位于 [81, 93)（5-2=3）。
        self.assertTrue(torch.allclose(obs[0, 81:93], torch.full((12,), 3.0)))


class DiscriminatorTests(unittest.TestCase):
    def test_initialization_matches_mimickit(self):
        disc = AMPDiscriminator(1110, hidden_dims=[64, 32], activation='relu', hidden_bias=0.0)
        linears = [m for m in disc.layers if isinstance(m, torch.nn.Linear)]
        self.assertEqual([m.out_features for m in linears], [64, 32])
        for layer in linears:
            self.assertEqual(float(layer.bias.abs().max()), 0.0)
        self.assertLessEqual(float(disc.logits.weight.abs().max()), 1.0)
        self.assertEqual(float(disc.logits.bias.abs().max()), 0.0)
        # 输出形状：(B, 1)。
        self.assertEqual(tuple(disc(torch.zeros(4, 1110)).shape), (4, 1))
        # logit 权重平方和（logit 正则项）。
        self.assertAlmostEqual(float(disc.logit_weight_square()), float((disc.logits.weight ** 2).sum()), places=6)

    def test_matches_mimickit_quaternion_convention(self):
        """用 MimicKit 的 xyzw 公式重算一遍，验证本仓库 wxyz 实现逐位等价。"""
        def xyzw_rotate(q, v):                                  # MimicKit torch_util.quat_rotate
            q_v, q_w = q[..., :3], q[..., -1:]
            t = 2 * torch.cross(q_v, v, dim=-1)
            return v + q_w * t + torch.cross(q_v, t, dim=-1)

        def mimickit_tan_norm(q):                               # MimicKit torch_util.quat_to_tan_norm
            tan_ref = torch.zeros_like(q[..., :3])
            tan_ref[..., 0] = 1.0
            norm_ref = torch.zeros_like(q[..., :3])
            norm_ref[..., -1] = 1.0
            return torch.cat((xyzw_rotate(q, tan_ref), xyzw_rotate(q, norm_ref)), dim=-1)

        def mimickit_axis_angle(axis, angle):                    # MimicKit axis_angle_to_quat（xyzw）
            theta = (angle / 2).unsqueeze(-1)
            xyz = torch.nn.functional.normalize(axis, dim=-1) * theta.sin()
            return torch.cat((xyz, theta.cos()), dim=-1)

        torch.manual_seed(0)
        q_wxyz = torch.nn.functional.normalize(torch.randn(5, 4), dim=-1)
        q_xyzw = torch.cat((q_wxyz[..., 1:], q_wxyz[..., :1]), dim=-1)
        self.assertTrue(torch.allclose(quat_to_tan_norm(q_wxyz), mimickit_tan_norm(q_xyzw), atol=1e-6))

        axis, angle = torch.randn(3, 3), torch.randn(3)
        theirs = mimickit_axis_angle(axis, angle)
        ours = axis_angle_to_quat(axis, angle)
        self.assertTrue(torch.allclose(ours, torch.cat((theirs[..., 3:], theirs[..., :3]), dim=-1), atol=1e-6))

    def test_invalid_arguments_rejected(self):
        for kwargs in ({'hidden_dims': []}, {'hidden_dims': [0]}, {'activation': 'swish'}, {'obs_dim': 0}):
            with self.assertRaises(ValueError):
                AMPDiscriminator(kwargs.pop('obs_dim', 8), **kwargs)


class LossAndRewardTests(unittest.TestCase):
    def test_loss_components_match_mimickit_formulas(self):
        torch.manual_seed(0)
        disc = AMPDiscriminator(16, hidden_dims=[32, 16], activation='relu', hidden_bias=0.0)
        agent = torch.randn(8, 16)
        demo = torch.randn(8, 16)
        loss, metrics = discriminator_loss(disc, agent_obs=agent, demo_obs=demo,
                                           grad_penalty=5.0, logit_reg=0.01, normalize=None)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(metrics['disc_grad_penalty'], 0.0)
        self.assertAlmostEqual(metrics['disc_logit_loss'], float((disc.logits.weight ** 2).sum()), places=6)
        for key in ('disc_loss', 'disc_agent_acc', 'disc_demo_acc', 'disc_agent_logit', 'disc_demo_logit'):
            self.assertIn(key, metrics)
        self.assertGreaterEqual(metrics['disc_agent_acc'], 0.0)
        self.assertLessEqual(metrics['disc_agent_acc'], 1.0)

    def test_zero_logit_reg_omits_metric(self):
        disc = AMPDiscriminator(8, hidden_dims=[16], activation='relu', hidden_bias=0.0)
        _, metrics = discriminator_loss(disc, agent_obs=torch.randn(4, 8), demo_obs=torch.randn(4, 8),
                                        grad_penalty=0.0, logit_reg=0.0)
        self.assertNotIn('disc_logit_loss', metrics)

    def test_reward_matches_mimickit_formula(self):
        logits = torch.tensor([0.0, 10.0, -10.0])
        reward = discriminator_reward(logits, scale=2.0)
        # logit=0 → -log(0.5)*2；越像 demo（logit 越大）奖励越大；恒为正、负 logit 仅趋近 0。
        self.assertAlmostEqual(float(reward[0]), 2.0 * math.log(2.0), places=6)
        self.assertGreater(float(reward[1]), float(reward[0]))
        self.assertLess(float(reward[2]), float(reward[0]))
        self.assertGreater(float(reward[2]), 0.0)
        mixed = combined_reward(torch.tensor([1.0]), torch.tensor([2.0]), task_weight=0.0, disc_weight=1.0)
        self.assertAlmostEqual(float(mixed), 2.0, places=6)


if __name__ == '__main__':
    unittest.main()
