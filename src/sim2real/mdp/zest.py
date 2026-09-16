"""ZEST seven tracking kernels, four regularizers, two contact costs, survival.

All quaternions are wxyz, local-to-world. All base velocities are world-frame
velocities of the base link origin. Reference contact labels gate slip only.
"""
from dataclasses import dataclass
import math

import torch


from sim2real.config.reward import TRACKING_TERMS, PENALTY_TERMS, validate_config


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
             *, foot_velocity_w, contact_force_w):
    """Return total, weighted terms, and seven unweighted tracking kernels.

    Input contact labels are validated once in motion preflight. This hot path
    performs tensor operations only: no scalar CPU synchronization per step.
    """
    joints, bodies = current.joint_pos.shape[-1], current.keybody_pos_w.shape[1]
    if joints == 0 or bodies == 0:
        raise ValueError('ZEST requires joints and keybodies')
    if reference.keybody_contact is None or reference.keybody_contact.shape != (current.joint_pos.shape[0], bodies):
        raise ValueError('Feet slip requires reference contact labels for every keybody')
    if foot_velocity_w.shape != current.keybody_pos_w.shape or contact_force_w.shape != foot_velocity_w.shape:
        raise ValueError('Foot forces and velocities must match keybody positions')
    p, q = relative_keybodies(current.base_pos_w, current.base_quat_w,
                             current.keybody_pos_w, current.keybody_quat_w)
    rp, rq = relative_keybodies(reference.base_pos_w, reference.base_quat_w,
                               reference.keybody_pos_w, reference.keybody_quat_w)
    errors = {
        'base_position': (current.base_pos_w-reference.base_pos_w).square().sum(-1),
        'base_orientation': orientation_error_squared(current.base_quat_w, reference.base_quat_w),
        'base_angular_velocity': (current.base_ang_vel_w-reference.base_ang_vel_w).square().sum(-1),
        'base_linear_velocity': (current.base_lin_vel_w-reference.base_lin_vel_w).square().sum(-1),
        'joint_position': (current.joint_pos-reference.joint_pos).square().sum(-1)/joints,
        'keybody_position': (p-rp).square().sum((-2,-1))/bodies,
        'keybody_orientation': orientation_error_squared(q, rq).sum(-1)/bodies,
    }
    values = {name: torch.exp(-config.zest.kappa*error/config.terms[name].parameters['sigma']**2)
              for name,error in errors.items()}
    tracking = torch.stack([values[name] for name in TRACKING_TERMS], dim=-1)
    values.update(
        action_smoothness=(raw_action-previous_action).norm(dim=-1),
        joint_acceleration=joint_acceleration.norm(dim=-1),
        joint_position_limit=((lower-current.joint_pos).clamp_min(0)+(current.joint_pos-upper).clamp_min(0)).sum(-1),
        joint_torque_limit=((torque_lower-torque).clamp_min(0)+(torque-torque_upper).clamp_min(0)).sum(-1),
        feet_slip=(foot_velocity_w[..., :2].norm(dim=-1).sqrt()*(reference.keybody_contact == 1)).sum(-1),
        feet_contact_force=(contact_force_w[..., 2].norm(dim=-1)-config.terms['feet_contact_force'].parameters['max_force_n']).clamp_min(0),
        survival=(~terminated.bool()).to(current.joint_pos.dtype),
    )
    weighted = {name: value*config.terms[name].weight*dt for name,value in values.items()}
    return torch.stack(list(weighted.values())).sum(0), weighted, tracking
