"""Backend-independent finite relative-yaw task math (all quaternions wxyz)."""
import math
import torch

from rl_infra.environment.motion.transform import quat_mul, rotate_xy, yaw_of_quat, yaw_quat


def wrap_angle(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def sample_yaw_delta(count, config, device, generator=None):
    lo, hi = (math.radians(float(v)) for v in config.yaw_delta_deg)
    delta = lo + (hi-lo)*torch.rand(count,device=device,generator=generator)
    minimum = math.radians(float(config.minimum_nonzero_deg))
    if minimum > 0:
        sign = torch.where(delta >= 0, 1., -1.)
        delta = torch.where(delta.abs() < minimum, sign*minimum, delta)
    zero = torch.rand(count,device=device,generator=generator) < float(config.zero_probability)
    return torch.where(zero, torch.zeros_like(delta), delta)


def command_state(root_quat, target_yaw, turn_rate_max, yaw_rate_gain):
    error = wrap_angle(target_yaw-yaw_of_quat(root_quat))
    desired_rate = (float(yaw_rate_gain)*error).clamp(-float(turn_rate_max),float(turn_rate_max))
    return error, desired_rate


def normalize_motion_reset(root_state, env_origins, *, normalize_xy, normalize_yaw):
    """Normalize an expert motion state without changing its local pose or velocities.

    ``root_state`` is Isaac's ``[p(3), q_wxyz(4), v_w(3), omega_w(3)]`` layout.
    Heading normalization rotates orientation and both world-frame velocities together;
    this keeps AMP reset states physically equivalent while removing clip-global pose.
    """
    result = root_state.clone()
    if normalize_yaw:
        heading = -yaw_of_quat(result[:, 3:7])
        result[:, 3:7] = quat_mul(yaw_quat(heading), result[:, 3:7])
        result[:, 7:10] = rotate_xy(result[:, 7:10], heading)
        result[:, 10:13] = rotate_xy(result[:, 10:13], heading)
    if normalize_xy:
        result[:, :2] = env_origins[:, :2]
    return result


def evaluate_termination(root_pos, root_quat, base_force, base_velocity, anchor_xy, config):
    q = root_quat/root_quat.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    w,x,y,z = q.unbind(-1)
    roll = torch.atan2(2*(w*x+y*z),1-2*(x.square()+y.square()))
    pitch = torch.asin((2*(w*y-z*x)).clamp(-1,1))
    height = root_pos[:,2]
    reasons = {
        'base_contact':base_force.norm(dim=-1).amax(dim=-1)>config.base_contact_force_n,
        'base_height':(height < .5*config.base_height_error_m)|(height > 2*config.base_height_error_m),
        'base_orientation':(roll.abs()>config.base_roll_pitch_rad)|(pitch.abs()>config.base_roll_pitch_rad),
        'anchor_distance':(root_pos[:,:2]-anchor_xy).norm(dim=-1)>config.anchor_distance_m,
        'base_speed':base_velocity.norm(dim=-1)>config.base_speed_m_s,
    }
    finite = torch.ones(root_pos.shape[0],dtype=torch.bool,device=root_pos.device)
    for value in (root_pos,q,base_force,base_velocity):
        finite &= torch.isfinite(value).flatten(1).all(-1)
    reasons['nonfinite'] = ~finite
    return reasons
