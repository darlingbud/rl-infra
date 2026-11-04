"""Resolve residual scales once, in the policy's explicit joint order."""
import math
from numbers import Real


def resolve_scale(scale, joint_names, *, allow_zero=False):
    if isinstance(scale, Real) and not isinstance(scale, bool):
        if not math.isfinite(scale) or scale < 0 or (scale == 0 and not allow_zero):
            raise ValueError('action.scale must be finite and positive')
        return float(scale)
    if not isinstance(scale,(str,bytes)) and not hasattr(scale,'keys') and hasattr(scale,'__iter__'):
        values=list(scale)
        if len(values)!=len(joint_names) or not values:
            raise ValueError('action.scale array must match the standard joint count')
        if any(isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero) for v in values):
            raise ValueError('Per-joint action scales must be finite and positive')
        return [float(v) for v in values]
    expected = {'hip_joint', 'thigh_joint', 'calf_joint'}
    if not hasattr(scale, 'keys') or set(scale.keys()) != expected:
        raise ValueError('action.scale requires a scalar or hip_joint/thigh_joint/calf_joint mapping')
    for value in scale.values():
        if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                or value < 0 or (value == 0 and not allow_zero)):
            raise ValueError('Per-joint action scales must be finite and positive')
    result = []
    for name in joint_names:
        matches = [key for key in expected if name.endswith('_'+key)]
        if len(matches) != 1:
            raise ValueError('Cannot resolve action scale for joint: '+name)
        result.append(float(scale[matches[0]]))
    return result
