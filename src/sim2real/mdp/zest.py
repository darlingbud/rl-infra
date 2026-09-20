"""ZEST-adapted tracking kernels, four regularizers, two contact costs, survival.

All quaternions are wxyz, local-to-world. All base velocities are world-frame
velocities of the base link origin. Actual vertical contact forces gate slip.
"""
from dataclasses import dataclass
import math

import torch


from sim2real.config.reward import tracking_names, validate_config


def conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def multiply(a, b):
    w = a[..., :1]*b[..., :1] - (a[..., 1:]*b[..., 1:]).sum(-1, keepdim=True)
    xyz = a[..., :1]*b[..., 1:] + b[..., :1]*a[..., 1:] + torch.cross(a[..., 1:], b[..., 1:], dim=-1)
    return torch.cat((w, xyz), dim=-1)


def rotate(q, v):
    xyz = q[..., 1:]
    t = 2*torch.cross(xyz, v, dim=-1)
    return v + q[..., :1]*t + torch.cross(xyz, t, dim=-1)


def orientation_error_squared(current, reference):
    # Input validity is checked at trajectory preflight / simulator boundaries.
    # Do not read CUDA scalars back to the CPU on every reward evaluation.
    norms = [torch.linalg.vector_norm(q, dim=-1, keepdim=True) for q in (current,reference)]
    delta = multiply(current/norms[0], conjugate(reference/norms[1]))
    # Norm of the SO(3) log map: shortest angular distance in [0, pi].
    angle = 2*torch.atan2(torch.linalg.vector_norm(delta[..., 1:], dim=-1), delta[..., 0].abs())
    return angle.square()


def relative_keybodies(base_pos, base_quat, positions, orientations):
    inverse = conjugate(base_quat / torch.linalg.vector_norm(base_quat, dim=-1, keepdim=True))[:, None, :]
    inverse = inverse.expand(-1, positions.shape[1], -1)
    return rotate(inverse, positions-base_pos[:, None, :]), multiply(inverse, orientations)


@dataclass
class TrackingState:
    base_pos_w: torch.Tensor
    base_quat_w: torch.Tensor
    base_ang_vel_w: torch.Tensor
    base_lin_vel_w: torch.Tensor
    joint_pos: torch.Tensor
    keybody_pos_w: torch.Tensor
    keybody_quat_w: torch.Tensor
    joint_vel: torch.Tensor | None = None
    keybody_contact: torch.Tensor | None = None


def evaluate(current, reference, raw_action, previous_action, joint_acceleration,
             torque, lower, upper, torque_lower, torque_upper, terminated, config, dt,
             *, foot_velocity_w, contact_force_w, selected_tracking=None):
    """Return total, configured weighted terms, and config-selected raw kernels.

    This hot path performs tensor operations only: no scalar CPU synchronization
    per step. Slip does not depend on reference contact labels.
    """
    joints, bodies = current.joint_pos.shape[-1], current.keybody_pos_w.shape[1]
    if joints == 0 or bodies == 0:
        raise ValueError('ZEST requires joints and keybodies')
    if foot_velocity_w.shape != current.keybody_pos_w.shape or contact_force_w.shape != foot_velocity_w.shape:
        raise ValueError('Foot forces and velocities must match keybody positions')
    def local_positions(state):
        inverse = conjugate(state.base_quat_w / state.base_quat_w.norm(dim=-1, keepdim=True))
        return rotate(inverse[:, None, :].expand(-1, bodies, -1),
                      state.keybody_pos_w - state.base_pos_w[:, None, :])
    p, rp = local_positions(current), local_positions(reference)
    errors = {
        'base_position': (current.base_pos_w-reference.base_pos_w).square().sum(-1),
        'base_orientation': orientation_error_squared(current.base_quat_w, reference.base_quat_w),
        'base_angular_velocity': (current.base_ang_vel_w-reference.base_ang_vel_w).square().sum(-1),
        'base_linear_velocity': (current.base_lin_vel_w-reference.base_lin_vel_w).square().sum(-1),
        'joint_position': (current.joint_pos-reference.joint_pos).square().sum(-1)/joints,
        # E4^2 = sqrt(mean(d_i^4)); d_i is a per-foot 3D distance.
        'keybody_position': (p-rp).square().sum(-1).norm(dim=-1)/(bodies**0.5),
    }
    if 'joint_velocity' in config.terms:
        if current.joint_vel is None or reference.joint_vel is None:
            raise ValueError('Joint velocity tracking requires actual and reference joint velocities')
        errors['joint_velocity'] = (current.joint_vel-reference.joint_vel).square().mean(-1)
    values = {name: torch.exp(-config.zest.kappa*error/config.terms[name].parameters['sigma']**2)
              for name,error in errors.items() if name in config.terms}
    selected_tracking = tracking_names(config) if selected_tracking is None else selected_tracking
    tracking = torch.stack([values[name] for name in selected_tracking], dim=-1)
    torque_factor = (config.terms['joint_torque_limit'].parameters.get('soft_limit_factor',1.)
                     if 'joint_torque_limit' in config.terms else 1.)
    values.update(
        action_smoothness=(raw_action-previous_action).norm(dim=-1),
        joint_acceleration=joint_acceleration.norm(dim=-1),
        joint_torque_limit=((torque_lower*torque_factor-torque).clamp_min(0)
                           +(torque-torque_upper*torque_factor).clamp_min(0)).sum(-1),
        survival=(~terminated.bool()).to(current.joint_pos.dtype),
    )
    if 'feet_slip' in config.terms:
        params = config.terms['feet_slip'].parameters
        active = contact_force_w[..., 2].abs() > params['contact_force_threshold_n']
        speed = foot_velocity_w[..., :2].norm(dim=-1)/params['speed_scale']
        cost = torch.where(speed < 1, .5*speed.square(), speed-.5)
        values['feet_slip'] = (cost*active).sum(-1)/active.sum(-1).clamp_min(1)
    if 'raw_action_limits' in config.terms:
        threshold = config.terms['raw_action_limits'].parameters['threshold']
        values['raw_action_limits'] = (raw_action.abs()-threshold).clamp_min(0).square().mean(-1)
    if 'joint_position_limit' in config.terms:
        # Actual measured q, not reference, target, or raw action. Soft bounds
        # affect this cost; they do not project the unconstrained action target.
        values['joint_position_limit'] = ((lower-current.joint_pos).clamp_min(0)
                                         +(current.joint_pos-upper).clamp_min(0)).sum(-1)
    if 'feet_contact_force' in config.terms:
        values['feet_contact_force'] = (contact_force_w[..., 2].norm(dim=-1)-config.terms['feet_contact_force'].parameters['max_force_n']).clamp_min(0)
    weighted = {name: values[name]*term.weight*dt for name,term in config.terms.items()}
    return torch.stack(list(weighted.values())).sum(0), weighted, tracking
