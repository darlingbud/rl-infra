"""NumPy action postprocessing for simulation playback, without Torch imports."""
import numpy as np


def action_target(raw, reference, config, lower, upper, *, scale=None):
    if not np.isfinite(raw).all():
        raise ValueError('non-finite raw action')
    residual = np.tanh(raw) if config.squash == 'tanh' else raw
    if config.clip is not None:
        residual = np.clip(residual, -config.clip, config.clip)
    target = reference + np.asarray(config.scale if scale is None else scale) * residual
    return np.clip(target, lower, upper) if getattr(config, 'clip_target_to_limits', True) else target
