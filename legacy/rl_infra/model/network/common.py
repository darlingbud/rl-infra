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


