# Adapted from supermimic_vibed a1508d4; MIT, see third_party/notices/supermimic.
import torch
from torch import nn
from rl_infra.model.network.common import mlp, run_mlp, RunningNorm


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


