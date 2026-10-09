"""Uniform DR interpolation around a nominal parameter value."""


def sample(bounds, strength, shape, device, nominal=0.):
    import torch
    lo,hi = bounds
    return nominal+strength*(torch.empty(shape,device=device).uniform_(lo,hi)-nominal)
