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
from dataclasses import dataclass
import torch

from rl_infra.metrics._quaternion import conjugate, rotate, orientation_error

SEMANTICS = "mimic_tracking"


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
    joint_vel: torch.Tensor
    keybody_pos_w: torch.Tensor
    base_lin_vel_w: torch.Tensor
    base_ang_vel_w: torch.Tensor


def local_keypoints(state):
    q = state.base_quat_w / state.base_quat_w.norm(dim=-1, keepdim=True)
    inverse = conjugate(q)[..., None, :].expand(*state.keybody_pos_w.shape[:-1], 4)
    return rotate(inverse, state.keybody_pos_w - state.base_pos_w[..., None, :])


def errors(current, reference):
    """Differentiable per-transition errors; masking belongs to the reduction."""
    joint = current.joint_pos - reference.joint_pos
    keypoint = current.keybody_pos_w - reference.keybody_pos_w
    return dict(
        mean_root_position_error_mm=(current.base_pos_w - reference.base_pos_w).norm(dim=-1) * 1000,
        mean_root_orientation_error_deg=orientation_error(
            current.base_quat_w, reference.base_quat_w
        )
        * (180 / math.pi),
        joint_position_rmse_deg=joint.norm(dim=-1) / math.sqrt(joint.shape[-1]) * (180 / math.pi),
        joint_position_mae_deg=joint.abs().mean(-1) * (180 / math.pi),
        joint_velocity_rmse_rad_s=(current.joint_vel - reference.joint_vel).norm(dim=-1)
        / math.sqrt(joint.shape[-1]),
        mean_local_tracked_body_error_mm=(local_keypoints(current) - local_keypoints(reference))
        .norm(dim=-1)
        .mean(-1)
        * 1000,
        mean_global_tracked_body_error_mm=keypoint.norm(dim=-1).mean(-1) * 1000,
        root_linear_velocity_error_m_s=(current.base_lin_vel_w - reference.base_lin_vel_w).norm(
            dim=-1
        ),
        root_angular_velocity_error_rad_s=(current.base_ang_vel_w - reference.base_ang_vel_w).norm(
            dim=-1
        ),
    )


def valid_transition_mask(terminated, present=None):
    """Time-major mask including the first terminal sample, excluding its tail.

    Use per episode/clip, not across reset boundaries. `present` masks padding.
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
