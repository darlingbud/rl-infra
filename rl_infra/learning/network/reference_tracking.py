# Adapted from zita-ch/supermimic_vibed, commit a1508d42c9d1699a52e8233ab16d08c488441ab9.
# Copyright (c) 2026 ETH Zurich, Chong Zhang. MIT; see third_party/notices/supermimic/LICENSE.vibed.

"""World model, policy (motion encoder + shared decoder), and critic (paper Table A.4)."""

from __future__ import annotations

import torch
import torch.nn as nn

from rl_infra.environment.task.reference_tracking.mdp import (
    INV_DIM,
    NUM_J,
    XI_DIM,
    invariant_features,
)
from rl_infra.environment.task.reference_tracking.rotations import so3_exp, yaw_mat


def mlp(
    inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False
) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


from rl_infra.learning.normalization.reference import RunningNorm

WM_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J

# bf16 autocast for MLP matmuls only (state integration, FK, rewards stay fp32)

def run_mlp(net: nn.Module, x: torch.Tensor, amp_dtype=None) -> torch.Tensor:
    if amp_dtype is None:
        return net(x)
    with torch.autocast("cuda", dtype=amp_dtype):
        return net(x).float()


class WorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, a_t, xi) predicting frame-local state increments."""

    def __init__(self, hidden=(2048, 2048, 2048), *, norm_options=None, output_norm_options=None, amp_dtype=None, num_joints=29):
        super().__init__()
        self.amp_dtype = amp_dtype
        self.num_joints = num_joints
        self.in_dim = (13 + 2*num_joints) + num_joints + (num_joints + 4)
        self.net = mlp(
            self.in_dim, list(hidden), 12 + 2*num_joints, act=nn.SiLU, layer_norm=True
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim, **(norm_options or {}))
        self.out_norm = RunningNorm(12 + 2*num_joints, **({'eps': 1e-4} | (output_norm_options or {})))

    def inputs(self, S, a, xi_n):
        return torch.cat((invariant_features(S), a, xi_n), -1)

    @staticmethod
    def targets(S, S1):
        """Frame-local increments from S to S1 (the regression targets)."""
        from rl_infra.environment.task.reference_tracking.rotations import so3_log

        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (p1 - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ R1),
                (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1),
                q1 - q,
                qd1 - qd,
            ),
            -1,
        )

    def step(self, S, a, xi_n):
        p, R, v, w, q, qd = S
        y = run_mlp(self.net, self.in_norm(self.inputs(S, a, xi_n)), self.amp_dtype)
        d = y * self.out_norm.std() + self.out_norm.mean
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, self.num_joints, self.num_joints), -1)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        return (p1, R1, v1, w1, q + dq, qd + dqd)

    @staticmethod
    def state_error(S_hat, S):
        """Frame-local state error components (same layout as ``targets``)."""
        from rl_infra.environment.task.reference_tracking.rotations import so3_log

        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (ph - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ Rh),
                (Rt @ (vh - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (wh - w).unsqueeze(-1)).squeeze(-1),
                qh - q,
                qdh - qd,
            ),
            -1,
        )


class Policy(nn.Module):
    """a = dec(enc(g), o_{t-9:t}); deterministic, latent z in R^32 bounded by tanh."""

    def __init__(
        self, obs_dim: int, goal_dim: int, hist: int = 10, z_dim: int = 32,
        *, encoder_hidden=(2048, 1024, 512, 256), decoder_hidden=(2048, 1024, 512, 256),
        norm_options=None, amp_dtype=None, num_joints=29,
    ):
        super().__init__()
        self.amp_dtype = amp_dtype
        self.hist = hist
        self.enc = mlp(goal_dim, list(encoder_hidden), z_dim)
        self.dec = mlp(z_dim + obs_dim * hist, list(decoder_hidden), num_joints)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim, **(norm_options or {}))
        self.goal_norm = RunningNorm(goal_dim, **(norm_options or {}))

    def forward(
        self, obs_hist: torch.Tensor, goal: torch.Tensor
    ) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last."""
        z = torch.tanh(run_mlp(self.enc, self.goal_norm(goal), self.amp_dtype))
        o = self.obs_norm(obs_hist).flatten(-2)
        return run_mlp(self.dec, torch.cat((z, o), -1), self.amp_dtype)


class Critic(nn.Module):
    def __init__(self, in_dim: int, *, hidden=(256, 128), norm_options=None, amp_dtype=None):
        super().__init__()
        self.amp_dtype = amp_dtype
        self.net = mlp(in_dim, list(hidden), 1)
        self.norm = RunningNorm(in_dim, **(norm_options or {}))

    def forward(self, x):
        return run_mlp(self.net, self.norm(x), self.amp_dtype).squeeze(-1)
