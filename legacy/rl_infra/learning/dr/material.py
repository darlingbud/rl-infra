"""Shared material palette sampling and per-shape assignment semantics."""

import torch

from rl_infra.learning.dr.sampling import sample


MATERIAL_PALETTE_SIZE = 64
MUJOCO_DEFAULT_SLIDING_FRICTION = 1.0
MUJOCO_RANDOMIZED_ROBOT_PRIORITY = 1
MUJOCO_WORLD_PRIORITY = 0

_COMBINE_MODE_PRIORITY = {
    "average": 0,
    "min": 1,
    "multiply": 2,
    "max": 3,
}


def _value(config, name):
    if isinstance(config, dict):
        return config[name]
    return getattr(config, name)


def sample_material_palette(
    config, *, palette_size=MATERIAL_PALETTE_SIZE, device="cpu",
    dtype=torch.float32, generator=None,
):
    """Sample one bounded palette shared by every backend.

    Each palette row is ``(static friction, dynamic friction, restitution)``.
    Equal static/dynamic bounds intentionally share one draw, keeping the
    single-sliding-friction MuJoCo mapping exact at the parameter level.
    """
    if type(palette_size) is not int or palette_size <= 0:
        raise ValueError("Material palette size must be a positive integer")

    dynamics = _value(config, "dynamics")
    static_bounds = _value(dynamics, "static_friction")
    dynamic_bounds = _value(dynamics, "dynamic_friction")
    restitution_bounds = _value(dynamics, "restitution")
    static = sample(
        static_bounds, 1.0, (palette_size,), device, generator=generator)
    dynamic = (
        static.clone()
        if list(static_bounds) == list(dynamic_bounds)
        else sample(
            dynamic_bounds, 1.0, (palette_size,), device, generator=generator)
    )
    restitution = sample(
        restitution_bounds, 1.0, (palette_size,), device, generator=generator)
    return torch.stack((static, dynamic, restitution), dim=-1).to(dtype=dtype)


def sample_material_assignments(
    palette, *, count, shape_count, generator=None,
):
    """Assign palette entries independently, with replacement, per shape/reset."""
    if (not isinstance(palette, torch.Tensor) or palette.ndim != 2
            or palette.shape[0] == 0 or palette.shape[1] != 3):
        raise ValueError("Material palette must have shape [palette_size, 3]")
    if type(count) is not int or count < 0:
        raise ValueError("Material assignment count must be a nonnegative integer")
    if type(shape_count) is not int or shape_count < 0:
        raise ValueError("Material shape count must be a nonnegative integer")
    indices = torch.randint(
        palette.shape[0], (count, shape_count), device=palette.device,
        generator=generator,
    )
    return palette[indices]


def map_physx_friction_to_mujoco_sliding(
    friction, *, physx_ground_friction, robot_combine_mode,
    ground_combine_mode="average",
):
    """Map the PhysX effective pair coefficient to MuJoCo's sliding field.

    PhysX combines both material coefficients using the higher-priority mode.
    The randomized MuJoCo robot geoms are assigned priority 1, above the world
    floor, so MuJoCo uses their sliding coefficient directly for robot/floor
    contacts. The two engines' contact solvers remain different.
    """
    if robot_combine_mode not in _COMBINE_MODE_PRIORITY:
        raise ValueError(f"Unknown PhysX friction combine mode: {robot_combine_mode}")
    if ground_combine_mode not in _COMBINE_MODE_PRIORITY:
        raise ValueError(f"Unknown PhysX ground friction combine mode: {ground_combine_mode}")
    mode = max(
        (robot_combine_mode, ground_combine_mode),
        key=_COMBINE_MODE_PRIORITY.__getitem__,
    )
    ground = torch.as_tensor(
        physx_ground_friction, device=friction.device, dtype=friction.dtype)
    if mode == "average":
        return (friction + ground) * 0.5
    if mode == "min":
        return torch.minimum(friction, ground)
    if mode == "multiply":
        return friction * ground
    return torch.maximum(friction, ground)
