"""Torch action postprocessing and the current policy contract."""
import torch


def action_target(raw, reference, config, lower, upper, *, scale=None):
    if not torch.isfinite(raw).all():
        raise ValueError('non-finite raw action')
    residual = torch.tanh(raw) if config.squash == 'tanh' else raw
    if config.clip is not None:
        residual = residual.clamp(-config.clip, config.clip)
    target = reference + (config.scale if scale is None else scale) * residual
    return target.clamp(lower, upper) if getattr(config, 'clip_target_to_limits', True) else target


from rl_infra.policy.contract import interface, validate_interface
