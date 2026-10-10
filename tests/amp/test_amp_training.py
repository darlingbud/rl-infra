"""AMP 判别器训练侧：归一化器、replay buffer、训练步、专家数据采样。"""
import math
import unittest

import torch
from omegaconf import OmegaConf

from rl_infra.amp.expert import ExpertDiscObservations, MotionClip, joint_axes_from_names
from rl_infra.amp.normalizer import RunningNormalizer
from rl_infra.amp.replay import ReplayBuffer
from rl_infra.amp.trainer import DiscriminatorTrainer
from rl_infra.config.schema import Amp

JOINT_NAMES = [f'{leg}_{part}_joint' for leg in ('FR', 'FL', 'RR', 'RL')
               for part in ('hip', 'thigh', 'calf')]
KEYBODY_NAMES = ['FL_foot', 'FR_foot', 'RL_foot', 'RR_foot']


def amp_config(**overrides):
    config = OmegaConf.structured(Amp)
    config.hidden_dims = [32, 16]
    for key, value in overrides.items():
        OmegaConf.update(config, key, value)
    return config


def motion_clip(frames=40, fps=50.0):
    """匀速沿 +x 前进的合成轨迹：便于校验插值与特征取值。"""
    times = torch.arange(frames, dtype=torch.float32) / fps
    body_names = ['base'] + KEYBODY_NAMES
    body_pos = torch.zeros(frames, len(body_names), 3)
    body_pos[..., 0] = times.unsqueeze(-1)
    body_quat = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(frames, len(body_names), 4).contiguous()
    body_lin = torch.zeros(frames, len(body_names), 3)
    body_lin[..., 0] = 1.0
    return MotionClip(timestamps=times,
                      joint_pos=torch.zeros(frames, len(JOINT_NAMES)),
                      joint_vel=torch.zeros(frames, len(JOINT_NAMES)),
                      body_pos_w=body_pos, body_quat_w=body_quat,
                      body_lin_vel_w=body_lin, body_ang_vel_w=torch.zeros(frames, len(body_names), 3),
                      body_names=body_names, joint_names=list(JOINT_NAMES),
                      joint_axes=joint_axes_from_names(JOINT_NAMES))


class ConfigTests(unittest.TestCase):
    def test_defaults_match_mimickit_go2_amp_config(self):
        """`configs/learning/amp/default.yaml` 的数值必须与 MimicKit 的 go2 AMP 配置一致。"""
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        amp = OmegaConf.load(root / 'configs/learning/amp/default.yaml')
        self.assertEqual(list(amp.hidden_dims), [1024, 512])        # fc_2layers_1024units
        self.assertEqual(amp.activation, 'relu')                     # base_model 默认 ReLU
        self.assertEqual(amp.num_obs_steps, 10)                      # amp_go2_walk_env.yaml
        self.assertTrue(amp.global_obs and amp.root_height_obs and amp.dof_vel_obs)
        self.assertEqual(amp.epochs, 2)                              # disc_epochs
        self.assertEqual(amp.batch_size, 2.0)                        # disc_batch_size
        self.assertEqual(amp.replay_samples, 1000)                   # disc_replay_samples
        self.assertEqual(amp.buffer_size, 200000)                    # disc_buffer_size
        self.assertEqual(amp.logit_reg, 0.01)                        # disc_logit_reg
        self.assertEqual(amp.grad_penalty, 5.0)                      # disc_grad_penalty
        self.assertEqual(amp.reward_scale, 2.0)                      # disc_reward_scale
        self.assertEqual(amp.task_reward_weight, 0.0)                # task_reward_weight
        self.assertEqual(amp.reward_weight, 1.0)                     # disc_reward_weight
        self.assertEqual(amp.optimizer.type, 'SGD')                  # disc_optimizer.type
        self.assertEqual(amp.optimizer.learning_rate, 2.5e-4)
        self.assertEqual(amp.optimizer.momentum, 0.9)                # mp_optimizer 固定 momentum
        self.assertEqual(amp.optimizer.weight_decay, 1e-4)
        self.assertEqual(amp.normalizer.clip, 10.0)                  # Normalizer(clip=10)
        self.assertEqual(amp.discriminator_hidden_bias, 0.0)
        self.assertEqual(amp.discriminator_output.scheme, 'uniform')
        self.assertEqual(amp.discriminator_output.scale, 1.0)        # init_output_scale = 1.0
        self.assertEqual(amp.discriminator_output.bias, 0.0)


class NormalizerTests(unittest.TestCase):
    def test_running_statistics_and_clip(self):
        norm = RunningNormalizer(3, clip=10.0, min_std=1e-4)
        data = torch.randn(500, 3) * 2.0 + 5.0
        norm.record(data).update()
        self.assertTrue(torch.allclose(norm.mean, data.mean(dim=0), atol=1e-4))
        self.assertTrue(torch.allclose(norm.std, data.std(dim=0, unbiased=False), atol=1e-3))
        # clip：超出 10 个标准差的样本被截断。
        extreme = torch.full((1, 3), 1e6)
        self.assertLessEqual(float(norm.normalize(extreme).abs().max()), 10.0)
        # 第二批数据做加权合并。
        norm.record(torch.zeros(500, 3)).update()
        self.assertLess(float(norm.mean.abs().max()), 5.0)

    def test_width_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            RunningNormalizer(3).record(torch.zeros(4, 5))


class ReplayBufferTests(unittest.TestCase):
    def test_capacity_overwrite_and_sampling(self):
        buffer = ReplayBuffer(capacity=8, obs_dim=2)
        buffer.push(torch.arange(8, dtype=torch.float32).unsqueeze(-1).repeat(1, 2))
        self.assertTrue(buffer.is_full)
        self.assertEqual(buffer.sample_count, 8)
        # 周期内不重复：连续两次 sample(4) 恰好覆盖全部 8 条。
        first, second = buffer.sample(4), buffer.sample(4)
        self.assertEqual(sorted(first[:, 0].tolist() + second[:, 0].tolist()),
                         [float(i) for i in range(8)])
        # 环形覆盖最旧样本：写入 4 条 -1 后，缓冲里是 4..7 与 4 条 -1。
        buffer.push(torch.full((4, 2), -1.0))
        self.assertEqual(buffer.sample_count, 8)
        self.assertEqual(buffer.total_samples, 12)
        self.assertEqual(sorted(buffer.sample(8)[:, 0].tolist()),
                         [-1.0] * 4 + [4.0, 5.0, 6.0, 7.0])

    def test_sampling_empty_or_oversized_rejected(self):
        buffer = ReplayBuffer(capacity=4, obs_dim=1)
        with self.assertRaises(ValueError):
            buffer.sample(1)
        buffer.push(torch.zeros(2, 1))
        with self.assertRaises(ValueError):
            buffer.sample(3)


class ExpertSamplingTests(unittest.TestCase):
    def test_obs_dim_and_features(self):
        expert = ExpertDiscObservations([motion_clip()], keybody_names=KEYBODY_NAMES,
                                        num_obs_steps=10, control_dt=1.0 / 50.0, device='cpu')
        self.assertEqual(expert.frame_dim, 111)
        self.assertEqual(expert.obs_dim, 1110)
        obs = expert.sample(4, generator=torch.Generator().manual_seed(0))
        self.assertEqual(tuple(obs.shape), (4, 1110))
        self.assertTrue(torch.isfinite(obs).all())
        # 最后一帧的 root 位置 x 位于 (T-1)*frame_dim 处（帧优先展平）。
        single = expert.disc_obs(expert.clips[0], torch.tensor([0.2]))
        self.assertAlmostEqual(float(single[0, 9 * 111]), 0.2, places=5)
        # 速度段：最后一帧 root 线速度 x = 1。
        self.assertAlmostEqual(float(single[0, 9 * 111 + 93]), 1.0, places=5)

    def test_joint_axes_from_names(self):
        axes = joint_axes_from_names(JOINT_NAMES)
        self.assertEqual(tuple(axes.shape), (12, 3))
        for name, row in zip(JOINT_NAMES, axes):
            if name.endswith('hip_joint'):
                self.assertEqual(float(row[0]), 1.0)
            else:
                self.assertEqual(float(row[1]), 1.0)

    def test_missing_key_bodies_rejected(self):
        with self.assertRaises(ValueError):
            ExpertDiscObservations([motion_clip()], keybody_names=['tail'], num_obs_steps=10,
                                   control_dt=0.02)


class TrainerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.config = amp_config(buffer_size=64, replay_samples=8, epochs=1)
        self.trainer = DiscriminatorTrainer(self.config, 8, device='cpu')

    def test_record_update_reward_and_state(self):
        policy = torch.randn(16, 8)
        demo = torch.randn(16, 8) + 1.0
        self.trainer.record(policy, demo_obs=demo)
        self.assertEqual(self.trainer.replay.sample_count, 16)
        before = self.trainer.disc.logits.weight.detach().clone()
        metrics = self.trainer.update(policy, demo, num_envs=2)
        self.assertGreater(metrics['disc_loss'], 0.0)
        for key in ('disc_agent_acc', 'disc_demo_acc', 'disc_grad_penalty', 'disc_logit_loss'):
            self.assertIn(key, metrics)
        self.assertFalse(torch.equal(before, self.trainer.disc.logits.weight.detach()))

        reward = self.trainer.reward(policy)
        self.assertEqual(tuple(reward.shape), (16,))
        self.assertTrue(torch.isfinite(reward).all())
        # 判别器越像 demo，reward 越大（正值域）。
        self.assertTrue(torch.all(reward > 0.0))

        state = self.trainer.state_dict()
        self.assertTrue(torch.equal(state['discriminator']['logits.weight'],
                                    self.trainer.disc.logits.weight.detach()))
        self.trainer.load_state_dict(state)

    def test_replay_sampling_is_used_after_record(self):
        policy = torch.randn(8, 8)
        self.trainer.record(policy)
        self.assertEqual(self.trainer.replay.sample_count, 8)
        metrics = self.trainer.update(policy, policy.clone(), num_envs=1)
        self.assertIn('disc_loss', metrics)

    def test_batch_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            self.trainer.update(torch.randn(4, 8), torch.randn(5, 8), num_envs=1)

    def test_reward_scale_is_configurable(self):
        scaled = DiscriminatorTrainer(amp_config(buffer_size=16, reward_scale=4.0), 8, device='cpu')
        base = DiscriminatorTrainer(amp_config(buffer_size=16, reward_scale=2.0), 8, device='cpu')
        scaled.load_state_dict(base.state_dict())
        obs = torch.randn(4, 8)
        self.assertTrue(torch.allclose(scaled.reward(obs), 2.0 * base.reward(obs), atol=1e-6))


if __name__ == '__main__':
    unittest.main()
