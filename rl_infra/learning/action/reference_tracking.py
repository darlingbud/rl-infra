"""Reference execution mapping shared by both algorithms, not a safety clamp."""
import torch


def transform(raw_action, context, *, execution_clip=20., robot_name="g1_29dof_reference", profile=None, reference_q=None):
    from rl_infra.environment.task.reference_tracking.robot import reference_robot
    profile = reference_robot(robot_name) if profile is None else profile
    n = len(profile['joint_names'])
    if raw_action.shape[-1] != n or context.shape[:-1] != raw_action.shape[:-1] or context.shape[-1] != n+4:
        raise ValueError('Reference action/context shape mismatch')
    executed = raw_action.clamp(-execution_clip, execution_clip)
    default = torch.tensor(profile["default_q"], device=raw_action.device, dtype=raw_action.dtype)
    if reference_q is not None and reference_q.shape != raw_action.shape:
        raise ValueError('Reference joint position/action shape mismatch')
    baseline = default if reference_q is None else reference_q
    scale = torch.tensor(profile["action_scale"], device=raw_action.device, dtype=raw_action.dtype)
    target = baseline + context[..., 1:1+n] + scale*executed
    return executed, target
