"""Torch quaternion math shared by tasks, observations and rewards (wxyz)."""

import torch


def conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def multiply(a, b):
    w = a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdim=True)
    xyz = (
        a[..., :1] * b[..., 1:]
        + b[..., :1] * a[..., 1:]
        + torch.cross(a[..., 1:], b[..., 1:], dim=-1)
    )
    return torch.cat((w, xyz), dim=-1)


def rotate(q, v):
    xyz = q[..., 1:]
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + q[..., :1] * t + torch.cross(xyz, t, dim=-1)


def orientation_error(current, reference):
    # Input validity is checked at trajectory preflight / simulator boundaries.
    # Do not read CUDA scalars back to the CPU on every reward evaluation.
    norms = [
        torch.linalg.vector_norm(q, dim=-1, keepdim=True) for q in (current, reference)
    ]
    delta = multiply(current / norms[0], conjugate(reference / norms[1]))
    # Norm of the SO(3) log map: shortest angular distance in [0, pi].
    angle = 2 * torch.atan2(
        torch.linalg.vector_norm(delta[..., 1:], dim=-1), delta[..., 0].abs()
    )
    return angle


def orientation_error_squared(current, reference):
    return orientation_error(current, reference).square()
