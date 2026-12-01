"""Uniform DR interpolation around a nominal parameter value."""


def sample(bounds, strength, shape, device, nominal=0., *, generator=None):
    import torch
    lo,hi = bounds
    draw = torch.rand(shape, device=device, generator=generator)
    return nominal+strength*(lo+(hi-lo)*draw-nominal)
