"""Numerical checks for migrated metrics and valid-transition reduction."""

import math
from dataclasses import replace

import pytest
import torch

from rl_infra.metrics.mimic_tracking import (
    TrackingState,
    errors,
    reduce_transitions,
    valid_transition_mask,
)


def state():
    return TrackingState(
        torch.zeros(2, 3),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
        torch.zeros(2, 2),
        torch.zeros(2, 2),
        torch.tensor([[[1.0, 0.0, 0.0]]]).repeat(2, 1, 1),
        torch.zeros(2, 3),
        torch.zeros(2, 3),
    )


def test_identical_and_quaternion_sign():
    ref = state()
    values = errors(replace(ref, base_quat_w=-ref.base_quat_w), ref)
    assert len(values) == 9
    for value in values.values():
        torch.testing.assert_close(value, torch.zeros(2))


def test_units_and_local_translation_invariance():
    ref = state()
    current = replace(
        ref,
        base_pos_w=ref.base_pos_w + torch.tensor([1.0, 0.0, 0.0]),
        keybody_pos_w=ref.keybody_pos_w + torch.tensor([1.0, 0.0, 0.0]),
        joint_pos=torch.full((2, 2), math.pi / 2),
        joint_vel=torch.full((2, 2), 2.0),
        base_lin_vel_w=torch.tensor([[3.0, 4.0, 0.0]]).repeat(2, 1),
        base_ang_vel_w=torch.tensor([[0.0, 0.0, 2.0]]).repeat(2, 1),
    )
    expected = dict(
        mean_root_position_error_mm=1000.0,
        mean_global_tracked_body_error_mm=1000.0,
        mean_local_tracked_body_error_mm=0.0,
        joint_position_rmse_deg=90.0,
        joint_position_mae_deg=90.0,
        joint_velocity_rmse_rad_s=2.0,
        root_linear_velocity_error_m_s=5.0,
        root_angular_velocity_error_rad_s=2.0,
    )
    values = errors(current, ref)
    for key, value in expected.items():
        torch.testing.assert_close(values[key], torch.full((2,), value))


def test_rotation():
    ref = state()
    current = replace(
        ref,
        base_quat_w=torch.tensor([[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]]).repeat(
            2, 1
        ),
        keybody_pos_w=torch.tensor([[[0.0, 1.0, 0.0]]]).repeat(2, 1, 1),
    )
    values = errors(current, ref)
    torch.testing.assert_close(
        values["mean_root_orientation_error_deg"], torch.full((2,), 90.0)
    )
    torch.testing.assert_close(
        values["mean_local_tracked_body_error_mm"], torch.zeros(2), atol=1e-3, rtol=0
    )


def test_terminal_and_padding():
    terminated = torch.tensor([False, True, False, False])
    mask = valid_transition_mask(terminated)
    assert mask.tolist() == [True, True, False, False]
    assert reduce_transitions(torch.tensor([1.0, 3.0, 100.0, 100.0]), mask) == 2
    assert valid_transition_mask(
        terminated, torch.tensor([True, False, False, False])
    ).tolist() == [True, False, False, False]
    with pytest.raises(ValueError, match="empty"):
        reduce_transitions(torch.ones(2), torch.zeros(2, dtype=torch.bool))
