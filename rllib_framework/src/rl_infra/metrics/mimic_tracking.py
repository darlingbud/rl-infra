"""Mimic tracking metrics, migrated from physical_tracking_v1.

Inputs follow TrackingState: standard joint/keypoint order, wxyz local-to-world
quaternions, metres/radians/seconds, world velocities at the base link origin.
Each output is one scalar per transition. Aggregate arithmetic means over valid
transitions; joint RMSE is computed per transition before averaging. Terminal
transitions are valid; padding after termination is not. Evaluation first reduces
transitions within each clip, then gives each clip equal weight. Historical RMS
and unversioned measurements cannot be converted to this protocol.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch

from rl_infra.metrics._quaternion import conjugate, orientation_error, rotate

SEMANTICS = "mimic_tracking"
TRACKING_ERROR_NAMES = (
    "mean_root_position_error_mm",
    "mean_root_orientation_error_deg",
    "joint_position_rmse_deg",
    "joint_position_mae_deg",
    "joint_velocity_rmse_rad_s",
    "mean_local_tracked_body_error_mm",
    "mean_global_tracked_body_error_mm",
    "root_linear_velocity_error_m_s",
    "root_angular_velocity_error_rad_s",
)


@dataclass(frozen=True)
class TrackingState:
    """Batched SI-unit state, policy joint order, world-frame base velocities.

    Quaternions are nonzero wxyz local-to-world rotations. Inputs must be finite.
    Leading batch dimensions agree; keybody positions end in (bodies, 3).
    Input validity is checked at simulator/reference boundaries.
    """

    base_pos_w: torch.Tensor
    base_quat_w: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor | None
    keybody_pos_w: torch.Tensor
    base_lin_vel_w: torch.Tensor | None
    base_ang_vel_w: torch.Tensor | None


def local_keypoints(state):
    q = state.base_quat_w / state.base_quat_w.norm(dim=-1, keepdim=True)
    inverse = conjugate(q)[..., None, :].expand(*state.keybody_pos_w.shape[:-1], 4)
    return rotate(inverse, state.keybody_pos_w - state.base_pos_w[..., None, :])


class MimicTracking:
    """Independent differentiable per-transition metrics, without reduction."""

    @staticmethod
    def mean_root_position_error_mm(
        current: TrackingState, reference: TrackingState
    ) -> torch.Tensor:
        """Compute mean root position error mm per transition."""
        return (current.base_pos_w - reference.base_pos_w).norm(dim=-1) * 1000

    @staticmethod
    def mean_root_orientation_error_deg(
        current: TrackingState, reference: TrackingState
    ) -> torch.Tensor:
        """Compute mean root orientation error deg per transition."""
        return orientation_error(current.base_quat_w, reference.base_quat_w) * (
            180 / math.pi
        )

    @staticmethod
    def joint_position_rmse_deg(
        current: TrackingState, reference: TrackingState
    ) -> torch.Tensor:
        """Compute joint position rmse deg per transition."""
        return (
            (current.joint_pos - reference.joint_pos).norm(dim=-1)
            / math.sqrt(current.joint_pos.shape[-1])
            * (180 / math.pi)
        )

    @staticmethod
    def joint_position_mae_deg(
        current: TrackingState, reference: TrackingState
    ) -> torch.Tensor:
        """Compute joint position mae deg per transition."""
        return (current.joint_pos - reference.joint_pos).abs().mean(-1) * (
            180 / math.pi
        )

    @staticmethod
    def joint_velocity_rmse_rad_s(
        current: TrackingState, reference: TrackingState
    ) -> torch.Tensor:
        """Compute joint velocity rmse rad s per transition."""
        return (current.joint_vel - reference.joint_vel).norm(dim=-1) / math.sqrt(
            current.joint_pos.shape[-1]
        )

    @staticmethod
    def mean_local_tracked_body_error_mm(
        current: TrackingState, reference: TrackingState
    ) -> torch.Tensor:
        """Compute mean local tracked body error mm per transition."""
        return (local_keypoints(current) - local_keypoints(reference)).norm(
            dim=-1
        ).mean(-1) * 1000

    @staticmethod
    def mean_global_tracked_body_error_mm(
        current: TrackingState, reference: TrackingState
    ) -> torch.Tensor:
        """Compute mean global tracked body error mm per transition."""
        return (current.keybody_pos_w - reference.keybody_pos_w).norm(dim=-1).mean(
            -1
        ) * 1000

    @staticmethod
    def root_linear_velocity_error_m_s(
        current: TrackingState, reference: TrackingState
    ) -> torch.Tensor:
        """Compute root linear velocity error m s per transition."""
        return (current.base_lin_vel_w - reference.base_lin_vel_w).norm(dim=-1)

    @staticmethod
    def root_angular_velocity_error_rad_s(
        current: TrackingState, reference: TrackingState
    ) -> torch.Tensor:
        """Compute root angular velocity error rad s per transition."""
        return (current.base_ang_vel_w - reference.base_ang_vel_w).norm(dim=-1)


def errors(
    current: TrackingState,
    reference: TrackingState,
    names: Iterable[str] | None = None,
    *,
    local_keypoints: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute selected existing tracking errors; masking belongs to reduction."""
    functions = {
        "mean_root_position_error_mm": MimicTracking.mean_root_position_error_mm,
        "mean_root_orientation_error_deg": MimicTracking.mean_root_orientation_error_deg,
        "joint_position_rmse_deg": MimicTracking.joint_position_rmse_deg,
        "joint_position_mae_deg": MimicTracking.joint_position_mae_deg,
        "joint_velocity_rmse_rad_s": MimicTracking.joint_velocity_rmse_rad_s,
        "mean_local_tracked_body_error_mm": MimicTracking.mean_local_tracked_body_error_mm,
        "mean_global_tracked_body_error_mm": MimicTracking.mean_global_tracked_body_error_mm,
        "root_linear_velocity_error_m_s": MimicTracking.root_linear_velocity_error_m_s,
        "root_angular_velocity_error_rad_s": MimicTracking.root_angular_velocity_error_rad_s,
    }
    selected = TRACKING_ERROR_NAMES if names is None else tuple(names)
    if set(selected) - set(functions):
        raise ValueError("requested unsupported Mimic tracking error")
    required_fields = {
        "joint_velocity_rmse_rad_s": (
            (current, "joint_vel"),
            (reference, "joint_vel"),
        ),
        "root_linear_velocity_error_m_s": (
            (current, "base_lin_vel_w"),
            (reference, "base_lin_vel_w"),
        ),
        "root_angular_velocity_error_rad_s": (
            (current, "base_ang_vel_w"),
            (reference, "base_ang_vel_w"),
        ),
    }
    for name in selected:
        for state, field_name in required_fields.get(name, ()):
            if getattr(state, field_name) is None:
                raise ValueError(
                    f"{name} requires {field_name} on current and reference states"
                )
    result = {}
    for name in selected:
        if name == "mean_local_tracked_body_error_mm" and local_keypoints is not None:
            current_local, reference_local = local_keypoints
            result[name] = (current_local - reference_local).norm(dim=-1).mean(
                -1
            ) * 1000
        else:
            result[name] = functions[name](current, reference)
    return result


def valid_transition_mask(terminated, present=None):
    """Keep the first end-of-episode sample and exclude its padded tail.

    Pass terminated-or-truncated flags, one episode/clip at a time (not across
    reset boundaries). `present` masks absent/padded transitions.
    """
    prior = terminated.to(torch.int64).cumsum(0) - terminated.to(torch.int64)
    valid = prior == 0
    return valid if present is None else valid & present.bool()


def reduce_transitions(values, valid=None):
    """Mean over all valid transitions; an empty window is explicitly invalid."""
    if valid is None:
        valid = torch.ones_like(values, dtype=torch.bool)
    if valid.shape != values.shape:
        raise ValueError("Tracking mask must match per-transition metric shape")
    selected = values.masked_select(valid)
    if selected.numel() == 0:
        raise ValueError("Cannot report tracking for an empty valid window")
    return selected.mean()
