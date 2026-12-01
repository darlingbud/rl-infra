"""判别器训练器，对齐 MimicKit `mimickit/learning/amp_agent.py`。

对应关系：
- `_build_optimizer`（`disc_optimizer`）→ `torch.optim.SGD(lr, momentum=0.9, weight_decay)`
- `_build_normalizers`（`Normalizer(shape, clip=10)`) → `RunningNormalizer`
- `_build_exp_buffer`（`disc_buffer_size`）+ `_store_disc_replay_data` → `ReplayBuffer.push`
- `_record_disc_demo_data` → 由调用方传入与策略样本**等量**的专家样本
- `_compute_rewards` / `_calc_disc_rewards` → `reward()`
- `_update_model` / `_update_disc` → `update()`：`batch = disc_batch_size × num_envs`，
  步数 = `ceil(样本数 / batch) × disc_epochs`
- `_compute_disc_loss` → `losses.discriminator_loss`

训练器只负责判别器自身的前向/损失/优化步；与 PPO rollout 的接线（每步记录判别输入、
用判别奖励替换/叠加任务奖励）由训练循环负责，见 `docs/` 与 `rl_infra/learning/algorithm/rsl.py`。
"""
import math

import torch

from rl_infra.learning.amp.discriminator import AMPDiscriminator
from rl_infra.learning.amp.losses import discriminator_loss
from rl_infra.learning.amp.normalizer import RunningNormalizer
from rl_infra.learning.amp.replay import ReplayBuffer
from rl_infra.learning.amp.reward import discriminator_reward

OPTIMIZERS = ('SGD', 'Adam')


class DiscriminatorTrainer:
    def __init__(self, config, obs_dim, *, device='cpu', dtype=torch.float32):
        amp = config
        self.device = torch.device(device)
        self.config = amp
        self.disc = AMPDiscriminator(obs_dim, hidden_dims=list(amp.hidden_dims),
                                     activation=str(amp.activation), hidden_bias=amp.discriminator_hidden_bias,
                                     logit_output=amp.discriminator_output, device=self.device, dtype=dtype)
        optimizer_type = str(amp.optimizer.type)
        if optimizer_type not in OPTIMIZERS:
            raise ValueError('unsupported discriminator optimizer: %r' % (optimizer_type,))
        params = self.disc.disc_params()
        if optimizer_type == 'SGD':
            # MimicKit 的 SGD 固定 momentum=0.9（mp_optimizer._build_optimizer）。
            self.optimizer = torch.optim.SGD(params, lr=float(amp.optimizer.learning_rate),
                                             momentum=float(amp.optimizer.momentum),
                                             weight_decay=float(amp.optimizer.weight_decay))
        else:
            self.optimizer = torch.optim.AdamW(params, lr=float(amp.optimizer.learning_rate),
                                               weight_decay=float(amp.optimizer.weight_decay))
        self.normalizer = RunningNormalizer(obs_dim, clip=float(amp.normalizer.clip),
                                            min_std=float(amp.normalizer.min_std), dtype=dtype)
        self.normalizer.to(self.device)
        self.replay = ReplayBuffer(int(amp.buffer_size), obs_dim, device=self.device, dtype=dtype)
        self.obs_dim = int(obs_dim)

    # ---- 记录 / 采样 -----------------------------------------------------
    def record(self, policy_obs, *, demo_obs=None, generator=None):
        """每轮记录策略样本：进 replay（MimicKit `_store_disc_replay_data` 的采样规则）+ 归一化统计。"""
        policy_obs = policy_obs.detach()
        n = policy_obs.shape[0]
        if n:
            if self.replay.is_full:
                take = min(n, int(self.config.replay_samples))
            else:
                take = n
            perm = torch.randperm(n, device=policy_obs.device, generator=generator)[:take]
            self.replay.push(policy_obs[perm])
            self.normalizer.record(policy_obs)
        if demo_obs is not None and demo_obs.shape[0]:
            self.normalizer.record(demo_obs.detach())
        self.normalizer.update()
        return self

    def reward(self, policy_obs):
        """判别奖励（MimicKit `_calc_disc_rewards`，无梯度）。"""
        with torch.no_grad():
            logits = self.disc(self.normalizer.normalize(policy_obs))
            return discriminator_reward(logits.squeeze(-1), scale=float(self.config.reward_scale))

    # ---- 判别器训练 ------------------------------------------------------
    def update(self, policy_obs, demo_obs, *, num_envs, generator=None):
        """一轮判别器训练，返回平均指标（MimicKit `_update_model` + `_update_disc`）。"""
        policy_obs = policy_obs.detach()
        demo_obs = demo_obs.detach()
        if policy_obs.shape[0] != demo_obs.shape[0]:
            raise ValueError('policy and demo batches must match (MimicKit records them 1:1)')
        n = policy_obs.shape[0]
        if n == 0:
            return {}

        batch_size = int(math.ceil(float(self.config.batch_size) * int(num_envs)))
        steps = int(math.ceil(float(n) / batch_size)) * int(self.config.epochs)
        device = policy_obs.device

        totals = {}
        for _ in range(max(steps, 1)):
            idx = torch.randperm(n, device=device, generator=generator)[:batch_size]
            agent_obs = policy_obs[idx]
            if self.replay.sample_count:
                take = min(batch_size, self.replay.sample_count)
                agent_obs = torch.cat((agent_obs, self.replay.sample(take)), dim=0)
            loss, metrics = discriminator_loss(
                self.disc, agent_obs=agent_obs, demo_obs=demo_obs[idx],
                grad_penalty=float(self.config.grad_penalty), logit_reg=float(self.config.logit_reg),
                normalize=self.normalizer.normalize)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value)
        return {key: value / max(steps, 1) for key, value in totals.items()}

    # ---- 状态 -------------------------------------------------------------
    def state_dict(self):
        return {'discriminator': self.disc.state_dict(), 'optimizer': self.optimizer.state_dict(),
                'normalizer': self.normalizer.state_dict(), 'replay': self.replay.state_dict()}

    def load_state_dict(self, state):
        self.disc.load_state_dict(state['discriminator'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.normalizer.load_state_dict(state['normalizer'])
        self.replay.load_state_dict(state['replay'])
        return self
