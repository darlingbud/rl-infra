"""Finite-value diagnostics backported for the Isaac Lab compatible runner."""

from __future__ import annotations

from collections.abc import Mapping

import torch


def assert_finite(name: str, value, *, context: str = "") -> None:
    """Batch device checks; locate individual bad values only on failure."""
    if isinstance(value, Mapping) or hasattr(value, "items"):
        groups = {}
        def collect(prefix, item):
            if isinstance(item, torch.Tensor):
                groups.setdefault(item.device, []).append((prefix,item))
            elif isinstance(item, Mapping) or hasattr(item, 'items'):
                for key, child in item.items():
                    collect(f'{prefix}.{key}',child)
        collect(name,value)
        for tensors in groups.values():
            # One host synchronization per device, not per parameter/field.
            flags = torch.stack([torch.isfinite(t).all() for _,t in tensors])
            if not bool(flags.all()):
                for (path,tensor),finite in zip(tensors,flags.tolist()):
                    if not finite:
                        _assert_tensor(path,tensor,context=context)
        return
    if not isinstance(value, torch.Tensor):
        return
    _assert_tensor(name,value,context=context)


def _assert_tensor(name, value, *, context):
    finite = torch.isfinite(value)
    if bool(finite.all()):
        return
    bad = (~finite).nonzero(as_tuple=False)
    first = tuple(int(index) for index in bad[0].detach().cpu())
    bad_count = int((~finite).sum().item())
    finite_values = value[finite]
    value_range = "no finite values"
    if finite_values.numel():
        value_range = (
            f"finite_min={finite_values.min().item():.6g}, "
            f"finite_max={finite_values.max().item():.6g}"
        )
    where = f" ({context})" if context else ""
    raise FloatingPointError(
        f"Non-finite tensor '{name}'{where}: {bad_count}/{value.numel()} "
        f"invalid values, first_index={first}, first_value={value[first].item()}, "
        f"shape={tuple(value.shape)}, {value_range}."
    )
