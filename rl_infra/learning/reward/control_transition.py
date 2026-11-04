"""Versioned Go2 reward inputs shared by physical PPO and real/imagined SuperMimic.

control_transition_v1: executed residuals, control-step velocity difference,
post-step nominal PD demand, fixed rated effort, reference-relative height/tilt
failure. Contact rewards require additional modeled state and are forbidden here.
"""
import torch
from rl_infra.learning.reward.tracking import evaluate


def failure_reasons(current, reference, settings):
    q = current.base_quat_w / current.base_quat_w.norm(dim=-1, keepdim=True)
    rq = reference.base_quat_w / reference.base_quat_w.norm(dim=-1, keepdim=True)
    up_z = 1-2*q[...,1:3].square().sum(-1)
    ref_up_z = 1-2*rq[...,1:3].square().sum(-1)
    return {
        'base_height': (current.base_pos_w[...,2]-reference.base_pos_w[...,2]).abs() > settings.transition_height_error_m,
        'base_orientation_tracking': (up_z-ref_up_z).abs() > settings.transition_tilt_error,
    }


def evaluate_transition(current, reference, action, previous_action, previous_joint_velocity,
                        pd_target, kp, kd, effort, lower, upper, config, dt, *, execution_clip=20.):
    """No simulator-specific torque, acceleration, force cache, or timeout input."""
    action = action.clamp(-execution_clip, execution_clip)
    previous_action = previous_action.clamp(-execution_clip, execution_clip)
    acceleration = (current.joint_vel-previous_joint_velocity)/dt
    torque = kp*(pd_target-current.joint_pos)-kd*current.joint_vel
    reasons = failure_reasons(current,reference,config.zest)
    terminated = torch.stack(list(reasons.values())).any(0)
    zeros = torch.zeros_like(current.keybody_pos_w)
    return evaluate(current,reference,action,previous_action,acceleration,torque,
                    lower,upper,-effort,effort,terminated,config,dt,
                    foot_velocity_w=zeros,contact_force_w=zeros)
