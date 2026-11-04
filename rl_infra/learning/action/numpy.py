"""NumPy action postprocessing for simulation playback, without Torch imports."""
import numpy as np


def action_target(raw, reference, config, lower, upper, *, scale=None):
    if not np.isfinite(raw).all():
        raise ValueError('non-finite raw action')
    if config.squash not in ('none','tanh'):
        raise ValueError('Unknown residual squash: '+config.squash)
    residual = np.tanh(raw) if config.squash == 'tanh' else raw
    if config.clip is not None:
        residual = np.clip(residual, -config.clip, config.clip)
    target = reference + np.asarray(config.scale if scale is None else scale) * residual
    return np.clip(target, lower, upper) if getattr(config, 'clip_target_to_limits', True) else target


def history_value(raw, config):
    """Portable mirror of the exported previous-residual state contract."""
    if getattr(config,'previous_action','raw') == 'raw':
        return raw
    if config.previous_action != 'executed':
        raise ValueError('Unknown previous action semantics: '+config.previous_action)
    residual=np.tanh(raw) if config.squash == 'tanh' else np.asarray(raw)
    return residual if config.clip is None else np.clip(residual,-config.clip,config.clip)


def select_baseline(reference, config, *, robot_standing=None, initial_reference=None):
    """Portable baseline selection; residual processing is independent of source."""
    if config.kind == 'reference_residual':
        return reference
    if config.kind != 'default_pose_residual':
        raise ValueError('Unsupported portable residual mode: '+config.kind)
    source=getattr(config,'standing_pose_source','motion_first_frame')
    if source == 'robot_definition':
        result=robot_standing
    elif source == 'motion_first_frame':
        result=initial_reference
    else:
        raise ValueError('Unsupported standing pose source: '+source)
    if result is None or np.shape(result) != np.shape(reference):
        raise ValueError('Standing baseline must match the standard joint shape')
    return np.asarray(result)
