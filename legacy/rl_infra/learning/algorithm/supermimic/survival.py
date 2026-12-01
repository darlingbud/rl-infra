"""Shared differentiable failure continuation used during imagination."""

import torch


def soft_survival(state, current, reference, errors, task_config,
                  termination_config, temperature, *, termination_kind):
    """Return the existing Isaac soft survival weight for one predicted state."""
    q = state.root_orientation_wxyz
    v = state.root_linear_velocity_w

    if termination_kind == "height_tilt_v1":
        from rl_infra.environment.task.termination import root_errors, soft_failure

        height, tilt, _, _ = root_errors(current, reference)
        return 1 - soft_failure(
            height,
            tilt,
            termination_config.height_error_m,
            termination_config.tilt_error,
            temperature * termination_config.height_error_m,
            temperature * termination_config.tilt_error,
        )

    c = task_config
    qw, qx, qy, qz = q.unbind(-1)
    roll = torch.atan2(
        2 * (qw * qx + qy * qz),
        1 - 2 * (qx.square() + qy.square()),
    )
    pitch = torch.asin(
        (2 * (qw * qy - qz * qx)).clamp(-1 + 1e-6, 1 - 1e-6)
    )
    from rl_infra.environment.robot.quaternion import orientation_error_squared

    margins = torch.stack((
        1 - state.base_contact_force_w.norm(dim=-1) / c.base_contact_force_n,
        1 - errors["base_height_error_m"] / c.base_height_error_m,
        1 - errors["base_horizontal_error_m"] / c.base_horizontal_error_m,
        1 - roll.abs() / c.base_roll_pitch_rad,
        1 - pitch.abs() / c.base_roll_pitch_rad,
        1 - orientation_error_squared(q, reference.base_quat_w)
        / c.base_orientation_abort_rad**2,
        1 - errors["foot_position_max_m"] / c.foot_position_error_m,
        1 - v.norm(dim=-1) / c.base_speed_m_s,
    ), -1)
    return torch.sigmoid(margins / temperature).prod(-1)
