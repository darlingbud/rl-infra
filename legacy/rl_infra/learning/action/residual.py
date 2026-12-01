"""Shared residual execution and PD target construction, in standard joint order.

Baseline comes from the task's t+dt reference or robot standing pose. Calibration
is a separate additive joint offset. `executed` is after squash/residual clipping,
before target limit projection; this is the previous-action state when selected.
"""
import torch


def execute(raw, *, squash='none', clip=None):
    if squash not in ('none','tanh'):
        raise ValueError('Unknown residual squash: '+squash)
    value = torch.tanh(raw) if squash == 'tanh' else raw
    return value if clip is None else value.clamp(-clip,clip)


def construct(raw, baseline, scale, *, calibration=0., squash='none', clip=None,
              clip_target_to_limits=False, lower=None, upper=None):
    executed = execute(raw,squash=squash,clip=clip)
    target = baseline + calibration + scale*executed
    if clip_target_to_limits:
        if lower is None or upper is None:
            raise ValueError('Target clipping requires explicit joint limits')
        target = target.clamp(lower,upper)
    return executed,target


def standing_pose(robot, like):
    """Robot-defined standing pose in the same batch/device layout as state."""
    return torch.as_tensor(robot.standing_joint_pos,device=like.device,dtype=like.dtype).expand_as(like)


def history_value(raw, config):
    if config.previous_action == 'raw':
        return raw
    if config.previous_action == 'executed':
        return execute(raw,squash=config.squash,clip=config.clip)
    raise ValueError('Unknown previous action semantics: '+config.previous_action)
