"""Nominal PD gains resolved by names, never by an assumed joint order."""
import numpy as np
from rl_infra.learning.action.scale import resolve_scale


def resolve_gain(value, names, *, allow_zero=False):
    try:
        return resolve_scale(value,names,allow_zero=allow_zero)
    except ValueError as exc:
        requirement = 'nonnegative' if allow_zero else 'positive'
        raise ValueError('Joint parameter requires '+requirement+' scalar or hip/thigh/calf mapping') from exc


def actuator_gain(value, names, *, allow_zero=False):
    resolved = resolve_gain(value,names,allow_zero=allow_zero)
    return dict(zip(names,resolved)) if isinstance(resolved,list) else resolved


def effort_limits(robot, asset, names):
    value = getattr(robot,'effort_limit',None)
    if value is None:
        return [float(asset['joints'][name]['effort']) for name in names]
    resolved = resolve_gain(value,names)
    return resolved if isinstance(resolved,list) else [resolved]*len(names)


def gain_vector(value, count=12):
    values = np.broadcast_to(np.asarray(value,dtype=np.float32),(count,)).copy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid runtime PD gains')
    return values
