"""Source G1 execution mapping shared by both algorithms, not a safety clamp."""
import torch

from rl_infra.environment.task.reference_tracking.robot import (
    G1_JOINT_NAMES, action_scale, default_joint_pos_list,
)


def transform(raw_action, context, *, execution_clip=20.):
    if raw_action.shape[-1] != 29 or context.shape[:-1] != raw_action.shape[:-1] or context.shape[-1] != 33:
        raise ValueError('G1 reference action/context shape mismatch')
    executed = raw_action.clamp(-execution_clip, execution_clip)
    default = torch.tensor(default_joint_pos_list(), device=raw_action.device, dtype=raw_action.dtype)
    scale = torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], device=raw_action.device, dtype=raw_action.dtype)
    target = default + context[..., 1:30] + scale*executed
    return executed, target
