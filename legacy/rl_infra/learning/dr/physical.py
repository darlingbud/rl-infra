"""Shared reset-time samples for physical parameter randomization."""
from dataclasses import dataclass

import torch

from rl_infra.config.randomization import selected_randomization_items


def _value(config, key):
    if isinstance(config, dict):
        return config[key]
    return getattr(config, key)


@dataclass(frozen=True)
class PhysicalRandomizationSample:
    """Per-environment multipliers and base-local CoM offsets for one reset."""

    body_names: tuple[str, ...]
    mass_scale: torch.Tensor
    com_offset_m: torch.Tensor
    stiffness_scale: torch.Tensor
    damping_scale: torch.Tensor


def validate_physical_sample(sample, *, count, body_names, joint_count):
    body_names = tuple(body_names)
    if tuple(getattr(sample, "body_names", ())) != body_names:
        raise ValueError(
            "physical randomization sample body_names must match the canonical robot body order")
    expected = {
        "mass_scale": (count, len(body_names)),
        "com_offset_m": (count, 3),
        "stiffness_scale": (count, joint_count),
        "damping_scale": (count, joint_count),
    }
    for name, shape in expected.items():
        value = getattr(sample, name, None)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError(
                f"physical randomization sample {name} must have shape {shape}")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(
                f"physical randomization sample {name} must be finite")
        if name != "com_offset_m" and not bool((value > 0).all()):
            raise ValueError(
                f"physical randomization sample {name} must be positive")


def sample_physical_parameters(
    config, count, *, body_names, joint_count, device, dtype=torch.float32,
    generator=None,
):
    """Sample selected physical items once for the environments being reset.

    All multipliers are relative to the unchanged nominal model/actuator values.
    CoM values are local base-link offsets in metres. Disabled randomization
    returns before touching the random generator.
    """
    enabled = config.get("enabled", False) if isinstance(config, dict) else getattr(
        config, "enabled", False)
    if not bool(enabled):
        return None

    items = selected_randomization_items(config)
    body_names = tuple(body_names)
    if len(set(body_names)) != len(body_names):
        raise ValueError("physical randomization body_names must be unique")
    mass_scale = torch.ones((count, len(body_names)), device=device, dtype=dtype)
    com_offset = torch.zeros((count, 3), device=device, dtype=dtype)
    stiffness_scale = torch.ones((count, joint_count), device=device, dtype=dtype)
    damping_scale = torch.ones_like(stiffness_scale)
    if not items:
        return PhysicalRandomizationSample(
            body_names, mass_scale, com_offset, stiffness_scale, damping_scale)

    from rl_infra.learning.dr.sampling import sample

    if "mass_inertia" in items:
        mass_scale = sample(
            _value(_value(config, "dynamics"), "mass_scale"), 1.0,
            (count, len(body_names)), device,
            nominal=1.0, generator=generator,
        ).to(dtype=dtype)
    if "center_of_mass" in items:
        for index, axis in enumerate(("x", "y", "z")):
            bounds = _value(_value(config, "base_com_offset"), axis)
            if float(bounds[0]) != float(bounds[1]):
                com_offset[:, index] = sample(
                    bounds, 1.0, (count,), device, generator=generator,
                ).to(dtype=dtype)
            elif float(bounds[0]) != 0.0:
                com_offset[:, index] = float(bounds[0])
    if "pd_gains" in items:
        for key, destination in (
            ("stiffness_scale", stiffness_scale),
            ("damping_scale", damping_scale),
        ):
            bounds = _value(_value(config, "actuator"), key)
            destination.copy_(sample(
                bounds, 1.0, (count, joint_count), device, nominal=1.0,
                generator=generator,
            ).to(dtype=dtype))

    return PhysicalRandomizationSample(
        body_names, mass_scale, com_offset, stiffness_scale, damping_scale)
