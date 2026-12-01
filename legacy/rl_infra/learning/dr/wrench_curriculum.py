"""World-frame ZEST assistive wrench math, with no simulator dependencies."""
import torch
from rl_infra.environment.robot.quaternion import conjugate, multiply, rotate


def assistance_scale(failure, eta, beta_max):
    return (1-(1-failure)/eta).clamp(0,beta_max)


def rotation_matrix(quat):
    eye = torch.eye(3,device=quat.device,dtype=quat.dtype).expand(*quat.shape[:-1],3,3)
    return rotate(quat[...,None,:].expand(*quat.shape[:-1],3,4),eye).transpose(-1,-2)


def rotation_error_world(current, reference):
    current = current/current.norm(dim=-1,keepdim=True)
    reference = reference/reference.norm(dim=-1,keepdim=True)
    delta = multiply(reference,conjugate(current))
    delta = torch.where(delta[...,:1] < 0,-delta,delta)
    length = delta[...,1:].norm(dim=-1,keepdim=True)
    factor = 2*torch.atan2(length,delta[...,:1])/length.clamp_min(1e-8)
    return delta[...,1:]*torch.where(length < 1e-8,torch.full_like(factor,2.),factor)


def reference_acceleration(velocity, dt, periodic):
    """Offline central differences; cyclic seam or one-sided clip endpoints."""
    if len(velocity) == 1:
        return torch.zeros_like(velocity)
    if periodic:
        return (velocity.roll(-1,0)-velocity.roll(1,0))/(2*dt)
    return torch.gradient(velocity,spacing=(dt,),dim=(0,),edge_order=1)[0]


def nominal_wrench(mass, inertia_b, gravity_w, position, quat, velocity, omega,
                   reference_position, reference_quat, reference_velocity,
                   reference_omega, reference_accel, reference_ang_accel, com_offset_w, config):
    rotation = rotation_matrix(quat)
    inertia = rotation @ inertia_b @ rotation.transpose(-1,-2)
    def inertia_times(value):
        return (inertia @ value[...,None]).squeeze(-1)
    force = mass*(reference_accel+config.kp_linear*(reference_position-position)
                  +config.kd_linear*(reference_velocity-velocity)-gravity_w)
    torque = (inertia_times(reference_ang_accel
              +config.kp_angular*rotation_error_world(quat,reference_quat)
              +config.kd_angular*(reference_omega-omega))
              +torch.cross(omega,inertia_times(omega),dim=-1)
              -torch.cross(com_offset_w,mass*gravity_w.expand_as(com_offset_w),dim=-1))
    return force,torque


def torque_at_com(force, torque_at_link, link_to_body_com_w):
    return torque_at_link-torch.cross(link_to_body_com_w,force,dim=-1)
