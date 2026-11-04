"""Torch action postprocessing and the current policy contract."""
import torch


def action_target(raw, reference, config, lower, upper, *, scale=None):
    if not torch.isfinite(raw).all():
        raise ValueError('non-finite raw action')
    from .residual import construct
    return construct(raw,reference,config.scale if scale is None else scale,
                     squash=config.squash,clip=config.clip,
                     clip_target_to_limits=getattr(config,'clip_target_to_limits',True),
                     lower=lower,upper=upper)[1]



from rl_infra.policy.contract import interface, validate_interface
