"""判别奖励，对齐 MimicKit `mimickit/learning/amp_agent.py::_calc_disc_rewards` 与 `_compute_rewards`。

    prob = sigmoid(disc_logit)
    disc_r = -log(max(1 - prob, 1e-4)) * disc_reward_scale
    reward = task_reward_weight * task_reward + disc_reward_weight * disc_reward

MimicKit 的 AMP go2 配置是 `task_reward_weight = 0`、`disc_reward_weight = 1`、`disc_reward_scale = 2`。
"""
import torch


def discriminator_reward(disc_logits, *, scale=2.0, floor=1e-4):
    """判别 logit → 奖励（越像专家越大）。"""
    if not 0.0 < floor < 1.0:
        raise ValueError('reward floor must be in (0,1)')
    prob = torch.sigmoid(disc_logits)
    return -torch.log(torch.clamp(1.0 - prob, min=floor)) * scale


def combined_reward(task_reward, disc_reward, *, task_weight=0.0, disc_weight=1.0):
    """任务奖励与判别奖励的加权组合（MimicKit `_compute_rewards` 的等价形式）。"""
    return task_weight * task_reward + disc_weight * disc_reward
