"""Commanded-yaw task reward kernels; no simulator dependencies."""
import torch

from rl_infra.environment.task.yaw_turn import command_state

def evaluate_reward(root_pos, root_quat, root_ang_vel_b, root_lin_vel_b, gravity_b,
                    anchor_xy, target_yaw, raw_action, previous_action, torque,
                    foot_velocity_w, contact_force_w, config, command):
    error, desired_rate = command_state(root_quat,target_yaw,command.turn_rate_max_rad_s,
                                        command.yaw_rate_gain)
    values = {
        'yaw_rate_tracking': torch.exp(-((root_ang_vel_b[:,2]-desired_rate)
                                         /config.terms['yaw_rate_tracking'].parameters['sigma_rad_s']).square()),
        'yaw_accuracy': torch.exp(-(error/config.terms['yaw_accuracy'].parameters['sigma_rad']).square()),
        'anchor_position': torch.exp(-((root_pos[:,:2]-anchor_xy).norm(dim=-1)
                                       /config.terms['anchor_position'].parameters['sigma_m']).square()),
        'planar_velocity': torch.exp(-(root_lin_vel_b[:,:2].norm(dim=-1)
                                      /config.terms['planar_velocity'].parameters['sigma_m_s']).square()),
        'upright': (-gravity_b[:,2]).clamp(0,1),
        'action_rate': (raw_action-previous_action).square().mean(-1),
        'joint_torque': torque.square().mean(-1),
    }
    active = contact_force_w[...,2].abs() > 5.
    slip = foot_velocity_w[...,:2].norm(dim=-1)
    values['foot_slip'] = (slip*active).sum(-1)/active.sum(-1).clamp_min(1)
    weighted = {name:value*config.terms[name].weight for name,value in values.items()}
    return torch.stack(list(weighted.values())).sum(0), weighted, error, desired_rate
