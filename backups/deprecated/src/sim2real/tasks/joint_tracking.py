"""Archived pre-contract joint-tracking reward and termination math."""
import torch


def reward(joint_pos, reference, raw_action, previous_action, terms):
    values = {'joint_tracking': lambda p: torch.exp(-torch.mean((joint_pos-reference)**2, dim=-1) / p['std']**2),
              'action_rate': lambda p: torch.sum((raw_action-previous_action)**2, dim=-1)}
    result = torch.zeros(joint_pos.shape[0], device=joint_pos.device)
    for name, term in terms.items():
        result += term.weight * values[name](term.parameters)
    return result


def foot_error_vector(base_pos, reference_base_pos, base_quat, reference_base_quat,
                      foot_pos, reference_foot_pos, frame='world'):
    """One explicit coordinate convention for foot diagnostics/termination."""
    if frame == 'world':
        return foot_pos-reference_foot_pos
    actual, reference = foot_pos-base_pos[:,None,:], reference_foot_pos-reference_base_pos[:,None,:]
    if frame == 'heading':
        from sim2real.mdp.twist_mimic import _yaw_inverse_rotate
        return _yaw_inverse_rotate(base_quat,actual)-_yaw_inverse_rotate(reference_base_quat,reference)
    if frame == 'base':
        from sim2real.mdp.zest import conjugate, rotate
        def local(q,p):
            q = q/q.norm(dim=-1,keepdim=True)
            return rotate(conjugate(q)[:,None,:].expand(-1,p.shape[1],-1),p)
        return local(base_quat,actual)-local(reference_base_quat,reference)
    raise ValueError('unknown foot coordinate frame: '+frame)


def termination_reasons(base_pos, reference_base_pos, base_quat, reference_base_quat,
               foot_pos, reference_foot_pos, base_force_history, config, base_lin_vel=None):
    """Original Go2 failures; force history is [env, history, base body, xyz].

    Legacy tasks use world errors; TWIST can select full root-local errors.
    Reference positions already include each environment origin.
    """
    from sim2real.mdp.zest import conjugate, rotate
    gravity = torch.zeros_like(base_pos)
    gravity[:, 2] = -1
    current_z = rotate(conjugate(base_quat), gravity)[:, 2]
    reference_z = rotate(conjugate(reference_base_quat), gravity)[:, 2]
    forces = base_force_history if getattr(config,'base_contact_use_history',True) else base_force_history[:,:1]
    # Isaac Lab contact history stores the newest force at index zero.
    contact = forces.norm(dim=-1).amax(dim=(1, 2)) > config.base_contact_force_n
    height = (base_pos[:, 2]-reference_base_pos[:, 2]).abs() > config.base_height_error_m
    orientation = (current_z-reference_z).abs() > config.base_gravity_z_error
    position_key = 'base_height'
    if getattr(config, 'base_position_error_m', None) is not None:
        height = (base_pos-reference_base_pos).norm(dim=-1) > config.base_position_error_m
        position_key = 'base_position'
    if getattr(config, 'base_orientation_error_rad', None) is not None:
        from sim2real.mdp.zest import orientation_error_squared
        orientation = orientation_error_squared(base_quat, reference_base_quat) > config.base_orientation_error_rad**2
    if getattr(config, 'base_roll_pitch_rad', None) is not None:
        q = base_quat / torch.linalg.vector_norm(base_quat, dim=-1, keepdim=True)
        w, x, y, z = q.unbind(-1)
        roll = torch.atan2(2*(w*x+y*z), 1-2*(x.square()+y.square()))
        pitch = torch.asin((2*(w*y-z*x)).clamp(-1, 1))
        orientation = (roll.abs() > config.base_roll_pitch_rad) | (pitch.abs() > config.base_roll_pitch_rad)
    if getattr(config, 'foot_height_error_m', None) is not None:
        feet = (foot_pos[...,2]-reference_foot_pos[...,2]).abs().amax(dim=-1) > config.foot_height_error_m
        reasons = {'base_contact':contact,position_key:height,'base_orientation':orientation,'foot_height':feet}
        if getattr(config, 'base_speed_m_s', None) is not None:
            if base_lin_vel is None:
                raise ValueError('base_speed_m_s termination requires base_lin_vel')
            reasons['base_speed'] = base_lin_vel.norm(dim=-1) > config.base_speed_m_s
        return reasons
    error = foot_error_vector(base_pos,reference_base_pos,base_quat,reference_base_quat,
                              foot_pos,reference_foot_pos,getattr(config,'foot_error_frame','world'))
    feet = error.norm(dim=-1).amax(dim=-1) > config.foot_position_error_m
    reasons = {'base_contact':contact,position_key:height,'base_orientation':orientation,'foot_position':feet}
    if getattr(config, 'base_speed_m_s', None) is not None:
        if base_lin_vel is None:
            raise ValueError('base_speed_m_s termination requires base_lin_vel')
        reasons['base_speed'] = base_lin_vel.norm(dim=-1) > config.base_speed_m_s
    return reasons


def terminated(*args, **kwargs):
    return torch.stack(list(termination_reasons(*args,**kwargs).values())).any(dim=0)
