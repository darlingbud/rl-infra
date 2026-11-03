# Copyright (c) 2026 ETH Zurich, Chong Zhang. MIT; see third_party/notices/supermimic/LICENSE.vibed.
"""Shared reference task kernel migrated from HoloMotion; see third_party/notices/supermimic."""
import torch
from rl_infra.environment.task.reference_tracking.rotations import mat_to_6d


def observe(task, S, a_prev, xi, f) -> torch.Tensor:
    """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
    p, R, v, w, q, qd = S
    Rt = R.transpose(-1, -2)
    dq0 = xi[..., 1:1+q.shape[-1]]
    g_b = -R[..., 2, :]  # R^T (0,0,-1)
    parts = (
        q - task.default_q - dq0,
        qd,
        (Rt @ w.unsqueeze(-1)).squeeze(-1),
        g_b,
        a_prev,
    )
    if task.reference_orientation:
        parts = (*parts, mat_to_6d(Rt @ task.motion.root_R[f]))
    return torch.cat(parts, -1)
