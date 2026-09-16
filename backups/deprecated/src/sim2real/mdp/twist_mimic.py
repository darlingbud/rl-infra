# Archived historical reward/observation contract; not part of active runtime.
"""Go2 adaptation of the public TWIST G1 mimic reward.

The four feet replace G1's nine key bodies.  G1-only arm and ankle
regularizers are intentionally absent.  Components include weight and control
dt exactly once, matching the repository's other reward implementations.
"""
import math

import torch

from sim2real.mdp.zest import conjugate, orientation_error_squared, rotate


PARAMETERS = {
    'keybody_tracking': {'scale'},
    'joint_position_tracking': {'scale'},
    'joint_velocity_tracking': {'scale'},
    'root_pose_tracking': {'scale', 'orientation_scale'},
    'root_velocity_tracking': {'scale', 'angular_scale'},
    'feet_slip': {'contact_force_threshold_n'},
    'feet_contact_force': {'max_force_n'},
    'feet_stumble': {'horizontal_vertical_ratio'},
    'joint_position_limit': {'soft_limit_factor'},
    'joint_torque_limit': {'safety_factor', 'soft_limit_factor'},
    'joint_velocity': set(),
    'joint_acceleration': set(),
    'action_rate': set(),
    'feet_air_time': {'target_s', 'moving_speed_m_s', 'contact_force_threshold_n'},
    'root_angular_velocity_xy': set(),
}
PENALTIES = set(PARAMETERS) - {
    'keybody_tracking', 'joint_position_tracking', 'joint_velocity_tracking',
    'root_pose_tracking', 'root_velocity_tracking', 'feet_air_time',
}


def validate_config(config, robot_keybody_names):
    if not config.scale_by_dt or config.zest is not None or config.twist_mimic is None:
        raise ValueError('twist_mimic requires dt scaling, twist settings and no ZEST settings')
    if set(config.terms) != set(PARAMETERS):
        raise ValueError('twist_mimic requires its exact fifteen-term reward contract')
    names = list(config.twist_mimic.keybody_names)
    if names != list(robot_keybody_names) or len(names) != 4 or len(set(names)) != 4:
        raise ValueError('twist_mimic Go2 keybodies must be the four configured robot feet in order')
    joint_weights = dict(config.twist_mimic.joint_weights)
    if len(joint_weights) != 12 or any(not n.strip() for n in joint_weights):
        raise ValueError('twist_mimic Go2 requires weights for exactly twelve named joints')
    if any(not math.isfinite(v) or v <= 0 for v in joint_weights.values()):
        raise ValueError('twist_mimic joint weights must be finite and positive')
    for name, term in config.terms.items():
        if set(term.parameters) != PARAMETERS[name]:
            raise ValueError(f'twist_mimic invalid parameters: {name}')
        expected_nonnegative = name not in PENALTIES
        if not math.isfinite(term.weight) or (term.weight < 0 if expected_nonnegative else term.weight > 0):
            raise ValueError(f'twist_mimic invalid weight: {name}')
        for key, value in term.parameters.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'twist_mimic invalid parameter: {name}.{key}')
    for term in ('joint_position_limit', 'joint_torque_limit'):
        if config.terms[term].parameters['soft_limit_factor'] > 1:
            raise ValueError(f'twist_mimic {term} soft_limit_factor must be at most one')
    if config.terms.joint_torque_limit.parameters['safety_factor'] > 1:
        raise ValueError('twist_mimic torque safety_factor must be at most one')


def joint_weight_tensor(settings, joint_names, *, device=None, dtype=torch.float32):
    weights = dict(settings.joint_weights)
    missing, extra = set(joint_names)-set(weights), set(weights)-set(joint_names)
    if missing or extra:
        raise ValueError(f'twist_mimic joint weight names mismatch: missing={sorted(missing)}, extra={sorted(extra)}')
    return torch.tensor([weights[n] for n in joint_names], device=device, dtype=dtype)


def _yaw_inverse_rotate(quaternion, vectors):
    q = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y.square()+z.square()))
    cosine, sine = yaw.cos()[:, None], yaw.sin()[:, None]
    vx, vy, vz = vectors.unbind(-1)
    return torch.stack((cosine*vx+sine*vy, -sine*vx+cosine*vy, vz), dim=-1)


def yaw_relative_keybodies(state):
    relative = state.keybody_pos_w-state.base_pos_w[:, None, :]
    return _yaw_inverse_rotate(state.base_quat_w, relative)


class FeetAirTime:
    def __init__(self, num_envs, num_feet, device):
        self.time = torch.zeros(num_envs, num_feet, device=device)
        self.last_contact = torch.zeros(num_envs, num_feet, device=device, dtype=torch.bool)

    def reset(self, env_ids):
        self.time[env_ids] = 0
        self.last_contact[env_ids] = False

    def update(self, contact, moving, dt, target_s):
        filtered = contact | self.last_contact
        first_contact = (self.time > 0) & filtered
        self.time += dt
        value = ((self.time-target_s)*first_contact).clamp(max=0).sum(-1) * moving
        self.time *= ~contact
        self.last_contact.copy_(contact)
        return value


def evaluate(current, reference, raw_action, previous_action, joint_acceleration,
             torque, hard_lower, hard_upper, effort, config, dt, *, joint_weights,
             current_base_lin_vel_b, current_base_ang_vel_b, foot_velocity_w,
             contact_force, feet_air_time):
    p = lambda name: config.terms[name].parameters
    current_keybody = yaw_relative_keybodies(current)
    reference_keybody = yaw_relative_keybodies(reference)
    reference_lin_b = rotate(conjugate(reference.base_quat_w), reference.base_lin_vel_w)
    reference_ang_b = rotate(conjugate(reference.base_quat_w), reference.base_ang_vel_w)
    values = {
        'keybody_tracking': torch.exp(-p('keybody_tracking')['scale'] *
                                      (current_keybody-reference_keybody).square().sum((-2, -1))),
        'joint_position_tracking': torch.exp(-p('joint_position_tracking')['scale'] *
                                             (joint_weights*(current.joint_pos-reference.joint_pos).square()).sum(-1)),
        'joint_velocity_tracking': torch.exp(-p('joint_velocity_tracking')['scale'] *
                                             (joint_weights*(current.joint_vel-reference.joint_vel).square()).sum(-1)),
        'root_pose_tracking': torch.exp(-p('root_pose_tracking')['scale'] *
            ((current.base_pos_w[:, 2]-reference.base_pos_w[:, 2]).square() +
             p('root_pose_tracking')['orientation_scale'] *
             orientation_error_squared(current.base_quat_w, reference.base_quat_w))),
        'root_velocity_tracking': torch.exp(-p('root_velocity_tracking')['scale'] *
            ((current_base_lin_vel_b-reference_lin_b).square().sum(-1) +
             p('root_velocity_tracking')['angular_scale'] *
             (current_base_ang_vel_b-reference_ang_b).square().sum(-1))),
    }
    normal_force = contact_force[..., 2]
    horizontal_force = contact_force[..., :2].norm(dim=-1)
    contact = normal_force > p('feet_slip')['contact_force_threshold_n']
    values.update(
        feet_slip=(foot_velocity_w[..., :2].norm(dim=-1).sqrt()*contact).sum(-1),
        feet_contact_force=(normal_force.norm(dim=-1)-p('feet_contact_force')['max_force_n']).clamp_min(0),
        feet_stumble=(horizontal_force > p('feet_stumble')['horizontal_vertical_ratio']*normal_force.abs()).any(-1).to(torque.dtype),
        joint_velocity=current.joint_vel.square().sum(-1),
        joint_acceleration=joint_acceleration.square().sum(-1),
        action_rate=torch.linalg.vector_norm(raw_action-previous_action, dim=-1),
        root_angular_velocity_xy=current_base_ang_vel_b[:, :2].square().sum(-1),
    )
    position_factor = p('joint_position_limit')['soft_limit_factor']
    center, half = (hard_lower+hard_upper)/2, (hard_upper-hard_lower)/2*position_factor
    soft_lower, soft_upper = center-half, center+half
    values['joint_position_limit'] = ((soft_lower-current.joint_pos).clamp_min(0) +
                                      (current.joint_pos-soft_upper).clamp_min(0)).sum(-1)
    torque_params = p('joint_torque_limit')
    safe_effort = effort*torque_params['safety_factor']
    values['joint_torque_limit'] = (torque.abs()/safe_effort-torque_params['soft_limit_factor']).clamp_min(0).sum(-1)
    moving = reference_lin_b[:, :2].norm(dim=-1) > p('feet_air_time')['moving_speed_m_s']
    air_contact = normal_force > p('feet_air_time')['contact_force_threshold_n']
    values['feet_air_time'] = feet_air_time.update(
        air_contact, moving.to(torque.dtype), dt, p('feet_air_time')['target_s'])
    weighted = {name: value*config.terms[name].weight*dt for name, value in values.items()}
    total = torch.stack(list(weighted.values())).sum(0)
    if not torch.isfinite(total).all():
        raise ValueError('Non-finite twist_mimic reward')
    return total, weighted
