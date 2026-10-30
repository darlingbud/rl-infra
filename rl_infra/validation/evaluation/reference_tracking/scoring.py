"""Deterministic complete-clip scoring for the small reproduction benchmark."""


import torch

from rl_infra.environment.task.reference_tracking.mdp import MAX_STEP_REWARD


def full_clip_scores(returns, planned_transitions):
    if (
        returns.shape != planned_transitions.shape
        or (planned_transitions <= 0).any()
        or not torch.isfinite(returns).all()
    ):
        raise ValueError(
            "Complete-clip scores require finite returns and positive planned lengths"
        )
    return returns / (MAX_STEP_REWARD * planned_transitions)
