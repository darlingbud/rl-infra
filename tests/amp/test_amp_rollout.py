"""判别输入的在线采集（历史环形缓冲 / rollout 累计）与判别奖励混合。"""
import math
import unittest

import torch
from omegaconf import OmegaConf

from rl_infra.amp.expert import joint_axes_from_names
from rl_infra.amp.rollout import DiscObsHistory, RolloutDiscObservations
from rl_infra.learning.amp_ppo import mix_amp_rewards

JOINT_NAMES = [f'{leg}_{part}_joint' for leg in ('FR', 'FL', 'RR', 'RL')
               for part in ('hip', 'thigh', 'calf')]
KEYBODIES = 4


def frames(num_envs, value, *, joints=len(JOINT_NAMES)):
    return dict(root_pos=torch.full((num_envs, 3), value),
                root_quat=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(num_envs, 4).contiguous(),
                root_vel=torch.full((num_envs, 3), value),
                root_ang_vel=torch.zeros(num_envs, 3),
                joint_pos=torch.full((num_envs, joints), value),
                joint_vel=torch.zeros(num_envs, joints),
                key_pos=torch.full((num_envs, KEYBODIES, 3), value))


def history(num_envs=2, steps=3):
    return DiscObsHistory(num_envs, steps, num_joints=len(JOINT_NAMES), num_key_bodies=KEYBODIES,
                          joint_axes=joint_axes_from_names(JOINT_NAMES), device='cpu')


class HistoryTests(unittest.TestCase):
    def test_push_produces_oldest_to_newest_order(self):
        hist = history(num_envs=1, steps=3)
        for value in (1.0, 2.0, 3.0):
            hist.push(**frames(1, value))
        obs = hist.observations()
        self.assertEqual(tuple(obs.shape), (1, 3 * 111))
        # 位置段第一维 = 各帧 root 位置 x：旧→新应为 1、2、3（帧优先展平）。
        self.assertEqual([round(float(obs[0, k * 111]), 3) for k in range(3)], [1.0, 2.0, 3.0])
        # 环形覆盖后顺序仍然正确（再写一帧 4 → 1 被挤出）。
        hist.push(**frames(1, 4.0))
        obs = hist.observations()
        self.assertEqual([round(float(obs[0, k * 111]), 3) for k in range(3)], [2.0, 3.0, 4.0])

    def test_fill_from_reference_then_push(self):
        hist = history(num_envs=2, steps=3)
        # 只填环境 0 时，历史不完整 → observations 必须报错（防止 reset 填充漏接）。
        hist.fill(torch.tensor([0]), **{name: torch.stack([frames(2, float(t + 1))[name] for t in range(3)],
                                                         dim=0)[:, :1]
                                       for name in ('root_pos', 'root_quat', 'root_vel', 'root_ang_vel',
                                                    'joint_pos', 'joint_vel', 'key_pos')})
        hist.push(**frames(2, 9.0))
        with self.assertRaises(ValueError):
            hist.observations()
        # 再填环境 1（参考帧 11、12、13）；两环境的时间线互不影响。
        hist.fill(torch.tensor([1]), **{name: torch.stack([frames(2, float(t + 11))[name] for t in range(3)],
                                                         dim=0)[:, :1]
                                       for name in ('root_pos', 'root_quat', 'root_vel', 'root_ang_vel',
                                                    'joint_pos', 'joint_vel', 'key_pos')})
        obs = hist.observations()
        # 环境 0：参考帧 1、2、3 → push 9 后为 2、3、9。
        self.assertEqual([round(float(obs[0, k * 111]), 3) for k in range(3)], [2.0, 3.0, 9.0])
        # 环境 1：只用参考帧填充（fill 覆盖了 push 写入的槽位）→ 旧→新为 11、12、13。
        self.assertEqual([round(float(obs[1, k * 111]), 3) for k in range(3)], [11.0, 12.0, 13.0])

    def test_observations_require_filled_history(self):
        hist = history(num_envs=1, steps=2)
        hist.push(**frames(1, 1.0))
        with self.assertRaises(ValueError):
            hist.observations()

    def test_fill_shape_mismatch_rejected(self):
        hist = history(num_envs=2, steps=3)
        bad = frames(2, 1.0)
        bad = {name: torch.stack([value] * 2, dim=0) for name, value in bad.items()}   # (2,2,...) ≠ (3,2,...)
        with self.assertRaises(ValueError):
            hist.fill(torch.tensor([0, 1]), **bad)


class RolloutBufferTests(unittest.TestCase):
    def test_push_take_and_clear(self):
        rollout = RolloutDiscObservations()
        for step in range(4):
            rollout.push(torch.full((2, 3), float(step)))
        self.assertEqual(len(rollout), 4)
        stacked = rollout.take(expected_steps=4)
        self.assertEqual(tuple(stacked.shape), (4, 2, 3))
        self.assertEqual(float(stacked[3, 0, 0]), 3.0)
        self.assertEqual(len(rollout), 0)
        with self.assertRaises(ValueError):
            rollout.take()

    def test_step_mismatch_rejected(self):
        rollout = RolloutDiscObservations()
        rollout.push(torch.zeros(1, 2))
        with self.assertRaises(ValueError):
            rollout.take(expected_steps=2)


class RewardMixingTests(unittest.TestCase):
    def test_mix_matches_mimickit_weights(self):
        class _Trainer:
            def reward(self, obs):
                return torch.full((obs.shape[0],), 2.0)

        task = torch.ones(3, 2, 1)
        obs = torch.zeros(6, 4)
        mixed, disc = mix_amp_rewards(task, obs, _Trainer(), task_weight=0.0, disc_weight=1.0)
        self.assertTrue(torch.allclose(disc, torch.full((3, 2, 1), 2.0)))
        self.assertTrue(torch.allclose(mixed, disc))
        mixed, _ = mix_amp_rewards(task, obs, _Trainer(), task_weight=0.5, disc_weight=0.5)
        self.assertTrue(torch.allclose(mixed, torch.full((3, 2, 1), 1.5)))

    def test_disc_config_weights_are_used_by_ppo_path(self):
        from pathlib import Path
        config = OmegaConf.load(Path(__file__).resolve().parents[2] / 'configs/learning/amp/default.yaml')
        self.assertTrue(config.enabled)
        self.assertEqual(config.task_reward_weight, 0.0)
        self.assertEqual(config.reward_weight, 1.0)
        self.assertEqual(config.reward_scale, 2.0)


if __name__ == '__main__':
    unittest.main()
