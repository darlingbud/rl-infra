# Adapted from supermimic_vibed a1508d4; MIT, see third_party/notices/supermimic.
import torch
from torch import nn
from rl_infra.model.network.common import mlp, run_mlp, RunningNorm


class Critic(nn.Module):
    def __init__(self, in_dim: int, *, hidden=(256, 128), norm_options=None, amp_dtype=None):
        super().__init__()
        self.amp_dtype = amp_dtype
        self.net = mlp(in_dim, list(hidden), 1)
        self.norm = RunningNorm(in_dim, **(norm_options or {}))

    def forward(self, x):
        return run_mlp(self.net, self.norm(x), self.amp_dtype).squeeze(-1)
