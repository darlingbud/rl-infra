"""RSL-RL 5 AMP-PPO port. Native RSL-RL 3 and its AMP trainer are unchanged.

Source logit regularization intentionally has no gradient; retained for reproduction."""

from __future__ import annotations
import math
from typing import Sequence
import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO
from rl_infra.learning.amp.discriminator import AMPDiscriminator


class RunningNormalizer:

    def __init__(self, shape: Sequence[int], clip: float = 10.0, device='cpu', eps: float = 1e-08):
        self.shape = tuple(shape)
        self.clip = float(clip)
        self.eps = float(eps)
        self.device = device
        self._mean = torch.zeros(self.shape, dtype=torch.float64, device=device)
        self._var = torch.ones(self.shape, dtype=torch.float64, device=device)
        self._count = 0.0

    @property
    def count(self) -> float:
        return self._count

    @torch.no_grad()
    def record(self, x: torch.Tensor) -> None:
        x = x.detach()
        if x.dim() == len(self.shape):
            x = x.unsqueeze(0)
        x = x.reshape(-1, *self.shape).to(device=self.device, dtype=torch.float64)
        n = x.shape[0]
        if n == 0:
            return
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        total = self._count + n
        delta = batch_mean - self._mean
        self._mean = self._mean + delta * (n / total)
        self._var = (
            self._count * self._var + n * batch_var + delta**2 * (self._count * n / total)
        ) / total
        self._count = total

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self._var.to(dtype=x.dtype) + self.eps)
        out = (x - self._mean.to(dtype=x.dtype)) / std
        return out.clamp(-self.clip, self.clip)

    def state_dict(self) -> dict:
        return {
            'mean': self._mean.detach().cpu(),
            'var': self._var.detach().cpu(),
            'count': self._count,
            'clip': self.clip,
        }

    def load_state_dict(self, state: dict) -> None:
        self._mean = state['mean'].to(device=self.device, dtype=torch.float64)
        self._var = state['var'].to(device=self.device, dtype=torch.float64)
        self._count = float(state['count'])
        self.clip = float(state.get('clip', self.clip))


class ReplayBuffer:

    def __init__(self, capacity: int, dim: int, device):
        self.capacity = int(capacity)
        self.data = torch.zeros(self.capacity, dim, device=device)
        self.size = 0
        self.ptr = 0

    def push(self, x: torch.Tensor) -> None:
        x = x.detach()
        n = x.shape[0]
        if n >= self.capacity:
            x, n = (x[-self.capacity :], self.capacity)
        end = self.ptr + n
        if end <= self.capacity:
            self.data[self.ptr : end] = x
        else:
            head = self.capacity - self.ptr
            self.data[self.ptr :] = x[:head]
            self.data[: end - self.capacity] = x[head:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, count: int) -> torch.Tensor:
        idx = torch.randint(0, self.size, (count,), device=self.data.device)
        return self.data[idx]


class AMPPPO(PPO):

    def __init__(
        self,
        actor,
        critic,
        storage,
        *,
        disc_hidden_dims: Sequence[int] = (512, 256),
        disc_activation: str = 'relu',
        disc_learning_rate: float = 0.0001,
        disc_weight_decay: float = 0.0001,
        disc_epochs: int = 1,
        disc_batch_size: int = 2048,
        disc_replay_capacity: int = 65536,
        disc_push_per_step: int = 128,
        disc_logit_reg: float = 0.05,
        disc_grad_penalty: float = 10.0,
        disc_reward_scale: float = 2.0,
        disc_reward_weight: float = 0.5,
        task_reward_weight: float = 1.0,
        disc_obs_normalizer_clip: float = 10.0,
        **kwargs,
    ):
        super().__init__(actor, critic, storage, **kwargs)
        self.disc_hidden_dims = list(disc_hidden_dims)
        self.disc_activation = disc_activation
        self.disc_learning_rate = disc_learning_rate
        self.disc_weight_decay = disc_weight_decay
        self.disc_epochs = int(disc_epochs)
        self.disc_batch_size = int(disc_batch_size)
        self.disc_replay_capacity = int(disc_replay_capacity)
        self.disc_push_per_step = int(disc_push_per_step)
        self.disc_logit_reg = float(disc_logit_reg)
        self.disc_grad_penalty = float(disc_grad_penalty)
        self.disc_reward_scale = float(disc_reward_scale)
        self.disc_reward_weight = float(disc_reward_weight)
        self.task_reward_weight = float(task_reward_weight)
        self.disc_obs_normalizer_clip = float(disc_obs_normalizer_clip)
        self.disc: AMPDiscriminator | None = None
        self.disc_optimizer: torch.optim.Optimizer | None = None
        self.disc_obs_norm: RunningNormalizer | None = None
        self.disc_replay: ReplayBuffer | None = None
        self._reset_style_stats()
        self._style_prob_mean = 0.0

    def _reset_style_stats(self) -> None:
        self._style_sum = 0.0
        self._style_sq_sum = 0.0
        self._style_count = 0
        self._style_max = 0.0

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        alg = PPO.construct_algorithm(obs, env, cfg, device)
        alg.setup_amp(env)
        return alg

    def setup_amp(self, env) -> None:
        unwrapped = env.unwrapped
        obs_dim = int(unwrapped.amp_disc_obs().shape[-1])
        self.disc = AMPDiscriminator(
            obs_dim, hidden_dims=self.disc_hidden_dims, activation=self.disc_activation
        ).to(self.device)
        self.disc_optimizer = torch.optim.Adam(
            self.disc.parameters(), lr=self.disc_learning_rate, weight_decay=self.disc_weight_decay
        )
        self.disc_obs_norm = RunningNormalizer(
            (obs_dim,), clip=self.disc_obs_normalizer_clip, device=self.device
        )
        self.disc_replay = ReplayBuffer(self.disc_replay_capacity, obs_dim, self.device)
        self._env_ref = unwrapped

    @torch.no_grad()
    def _style_reward(self, disc_obs: torch.Tensor) -> torch.Tensor:
        norm_obs = self.disc_obs_norm.normalize(disc_obs)
        prob = torch.sigmoid(self.disc(norm_obs).squeeze(-1))
        self._style_prob_mean = float(prob.mean().item())
        return -torch.log(torch.clamp(1.0 - prob, min=0.0001)) * self.disc_reward_scale

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        disc_obs = extras.get('disc_obs') if isinstance(extras, dict) else None
        if disc_obs is None or self.disc is None:
            super().process_env_step(obs, rewards, dones, extras)
            return
        disc_obs = disc_obs.to(self.device)
        self.disc_obs_norm.record(disc_obs)
        style_reward = self._style_reward(disc_obs)
        self._style_sum += float(style_reward.sum().item())
        self._style_sq_sum += float(torch.square(style_reward).sum().item())
        self._style_count += style_reward.numel()
        self._style_max = max(self._style_max, float(style_reward.max().item()))
        if self.disc_push_per_step > 0:
            n = disc_obs.shape[0]
            k = min(self.disc_push_per_step, n)
            idx = torch.randint(0, n, (k,), device=disc_obs.device)
            self.disc_replay.push(disc_obs[idx])
        combined = self.task_reward_weight * rewards + self.disc_reward_weight * style_reward
        super().process_env_step(obs, combined, dones, extras)

    def update(self) -> dict[str, float]:
        info = super().update()
        info.update(self._update_discriminator())
        if self._style_count > 0:
            mean = self._style_sum / self._style_count
            var = max(self._style_sq_sum / self._style_count - mean * mean, 0.0)
            info['style_reward_mean'] = mean
            info['style_reward_std'] = var**0.5
            info['style_reward_max'] = self._style_max
            info['disc_prob_mean'] = self._style_prob_mean
        self._reset_style_stats()
        return info

    def _update_discriminator(self) -> dict[str, float]:
        if self.disc is None or self.disc_replay.size == 0:
            return {}
        num_samples = self.storage.num_envs * self.storage.num_transitions_per_env
        num_batches = max(1, math.ceil(num_samples / self.disc_batch_size))
        num_steps = self.disc_epochs * num_batches
        batch_size = (
            min(self.disc_batch_size, self.disc_replay.size) if self.disc_replay.size else 1
        )
        totals = {
            'disc_loss': 0.0,
            'disc_grad_penalty': 0.0,
            'disc_agent_acc': 0.0,
            'disc_demo_acc': 0.0,
            'disc_agent_logit': 0.0,
            'disc_demo_logit': 0.0,
            'disc_logit_loss': 0.0,
        }
        for _ in range(num_steps):
            agent_obs = self.disc_replay.sample(batch_size)
            demo_obs = self._env_ref.amp_demo_disc_obs(batch_size).to(self.device)
            self.disc_obs_norm.record(demo_obs)
            losses = self._compute_disc_loss(agent_obs, demo_obs)
            self.disc_optimizer.zero_grad()
            losses['disc_loss'].backward()
            nn.utils.clip_grad_norm_(self.disc.parameters(), self.max_grad_norm)
            self.disc_optimizer.step()
            for key in totals:
                totals[key] += float(losses[key].detach().item())
        info = {key: value / num_steps for (key, value) in totals.items()}
        info['disc_replay_size'] = float(self.disc_replay.size)
        return info

    def _compute_disc_loss(
        self, agent_obs: torch.Tensor, demo_obs: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        norm_agent = self.disc_obs_norm.normalize(agent_obs).requires_grad_(True)
        norm_demo = self.disc_obs_norm.normalize(demo_obs).requires_grad_(True)
        agent_logit = self.disc(norm_agent).squeeze(-1)
        demo_logit = self.disc(norm_demo).squeeze(-1)
        bce = nn.BCEWithLogitsLoss()
        loss_agent = bce(agent_logit, torch.zeros_like(agent_logit))
        loss_demo = bce(demo_logit, torch.ones_like(demo_logit))
        disc_loss = 0.5 * (loss_agent + loss_demo)
        info = {'disc_loss': disc_loss}
        if self.disc_grad_penalty > 0.0:
            grad_demo = torch.autograd.grad(
                demo_logit.sum(), norm_demo, create_graph=True, retain_graph=True, only_inputs=True
            )[0]
            grad_agent = torch.autograd.grad(
                agent_logit.sum(),
                norm_agent,
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]
            penalty = 0.5 * (
                torch.mean(torch.square(grad_demo).sum(dim=-1))
                + torch.mean(torch.square(grad_agent).sum(dim=-1))
            )
            disc_loss = disc_loss + self.disc_grad_penalty * penalty
            info['disc_loss'] = disc_loss
            info['disc_grad_penalty'] = penalty
        if self.disc_logit_reg != 0.0:
            logit_loss = torch.sum(torch.square(self.disc.logits.weight.detach().flatten()))
            disc_loss = disc_loss + self.disc_logit_reg * logit_loss
            info['disc_loss'] = disc_loss
            info['disc_logit_loss'] = logit_loss
        with torch.no_grad():
            info['disc_agent_acc'] = torch.mean((agent_logit < 0).float())
            info['disc_demo_acc'] = torch.mean((demo_logit > 0).float())
            info['disc_agent_logit'] = agent_logit.mean()
            info['disc_demo_logit'] = demo_logit.mean()
        for key in ('disc_grad_penalty', 'disc_logit_loss'):
            info.setdefault(key, torch.zeros((), device=agent_obs.device))
        return info

    def train_mode(self) -> None:
        super().train_mode()
        if self.disc is not None:
            self.disc.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        if self.disc is not None:
            self.disc.eval()

    def save(self) -> dict:
        saved = super().save()
        if self.disc is not None:
            saved['disc_state_dict'] = self.disc.state_dict()
            saved['disc_optimizer_state_dict'] = self.disc_optimizer.state_dict()
            saved['disc_obs_norm_state_dict'] = self.disc_obs_norm.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if self.disc is not None and 'disc_state_dict' in loaded_dict:
            saved = loaded_dict['disc_state_dict']
            if _state_dict_matches(self.disc, saved):
                self.disc.load_state_dict(saved, strict=strict)
                if loaded_dict.get('disc_optimizer_state_dict') is not None:
                    self.disc_optimizer.load_state_dict(loaded_dict['disc_optimizer_state_dict'])
                if loaded_dict.get('disc_obs_norm_state_dict') is not None:
                    self.disc_obs_norm.load_state_dict(loaded_dict['disc_obs_norm_state_dict'])
            else:
                print(
                    '[INFO] Checkpoint discriminator does not match the current observation layout; keeping the freshly initialized discriminator.'
                )
        return load_iteration


def _state_dict_matches(module: nn.Module, state: dict) -> bool:
    own = module.state_dict()
    if set(own) != set(state):
        return False
    return all((own[key].shape == state[key].shape for key in own))
