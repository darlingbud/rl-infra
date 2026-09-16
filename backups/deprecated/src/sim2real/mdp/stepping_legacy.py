# Archived historical reward/observation contract; not part of active runtime.
"""Go2SteppingRewardsCfg port. No imports from the old project or Isaac Lab.

Keep legacy names and reductions. Foot tracking and touchdown placement use the
reference world trajectory, without following the robot's current base pose.
All returned components include their weights and control dt exactly once.
"""
import torch

from sim2real.mdp.zest import orientation_error_squared


PARAMETERS = {
    'foot_velocity': {'std'},
    'base_linear_acceleration': set(), 'base_angular_acceleration': set(),
    **{k: {'std', 'kappa'} for k in ('base_position', 'base_orientation',
       'base_linear_velocity', 'base_angular_velocity', 'joint_position', 'foot_position')},
    'joint_velocity': {'std'}, 'stance_velocity': {'std', 'contact_force_threshold_n'},
    'swing_force': {'std'},
    'foot_impact': {'force_threshold_n', 'force_scale_n', 'touchdown_window_steps', 'grace_steps'},
    'foot_swing_height': {'min_height', 'kappa'},
    'foot_slip': {'speed_scale', 'contact_force_threshold_n', 'grace_steps'},
    'foothold_position': {'position_scale', 'contact_force_threshold_n', 'touchdown_window_steps', 'grace_steps'},
    'action_rate': {'clip_max'}, 'joint_acceleration': set(),
    'joint_limits': {'clip_max'}, 'torque_limits': {'clip_max'}, 'survival': set(),
}
OPTIONAL_PARAMETERS = {'raw_action_limits': {'threshold'}}
OPTIONAL_LEGACY_TERMS = {'stance_velocity', 'foot_impact', 'foot_swing_height', 'foothold_position', 'joint_limits',
    'base_position','base_orientation','base_linear_velocity','base_angular_velocity',
    'joint_position','joint_velocity','foot_velocity','base_linear_acceleration','base_angular_acceleration'}
PENALTIES = {'raw_action_limits', 'foot_impact', 'foot_slip', 'foothold_position', 'action_rate',
             'joint_acceleration', 'joint_limits', 'torque_limits', 'base_linear_acceleration', 'base_angular_acceleration'}
DUAL_TERMS = {'base_position', 'base_orientation', 'foot_position'}


def tracking_kernel(error_squared, parameters):
    tight = torch.exp(-parameters.get('kappa', 1.) * error_squared / parameters['std']**2)
    if 'std_wide' not in parameters:
        return tight
    wide = torch.exp(-parameters.get('kappa', 1.) * error_squared / parameters['std_wide']**2)
    mix = parameters['wide_mix']
    return (1. - mix) * tight + mix * wide


def validate_config(config):
    import math
    names = set(config.terms)
    allowed = {**PARAMETERS, **OPTIONAL_PARAMETERS}
    required = set(PARAMETERS) - OPTIONAL_LEGACY_TERMS
    if not config.scale_by_dt or config.zest is not None or not required <= names or not names <= set(allowed):
        raise ValueError('stepping_legacy requires its core terms, supported optional terms, dt scaling and no ZEST settings')
    for name, term in config.terms.items():
        extra = set(term.parameters) - allowed[name]
        dual = name in DUAL_TERMS and extra == {'std_wide', 'wide_mix'}
        if set(term.parameters) != allowed[name] and not (dual and allowed[name] <= set(term.parameters)):
            raise ValueError(f'stepping_legacy invalid parameters: {name}')
        if dual and (term.parameters.std_wide <= term.parameters.std or not 0 <= term.parameters.wide_mix <= 1):
            raise ValueError(f'stepping_legacy invalid dual kernel: {name}')
        if not math.isfinite(term.weight) or (term.weight > 0 if name in PENALTIES else term.weight < 0):
            raise ValueError(f'stepping_legacy invalid weight: {name}')
        for key, value in term.parameters.items():
            if not math.isfinite(value) or (value < 0 if key == 'wide_mix' else value <= 0):
                raise ValueError(f'stepping_legacy invalid parameter: {name}.{key}')
            if key in ('grace_steps', 'touchdown_window_steps') and int(value) != value:
                raise ValueError(f'stepping_legacy requires integer steps: {name}.{key}')


def reference_touchdown_mask(contacts, frames, window_steps):
    touchdown = torch.zeros_like(contacts[frames], dtype=torch.bool)
    for offset in range(int(window_steps)):
        frame = (frames-offset) % len(contacts)
        touchdown |= (contacts[frame] > .5) & (contacts[(frame-1) % len(contacts)] <= .5)
    return touchdown


def masked_scaled_huber(values, mask, scale):
    active = mask.to(values.dtype)
    scaled = (values/scale).abs()
    penalty = torch.where(scaled < 1, .5*scaled.square(), scaled-.5)
    return (penalty*active).sum(-1)/active.sum(-1).clamp_min(1)


def evaluate(current, reference, raw_action, previous_action, acceleration,
             torque, lower, upper, effort, terminated, config, dt, *,
             foot_velocity, contact_force, contact_history, contact_schedule,
             frames, episode_steps, reference_foot_velocity=None,
             base_linear_acceleration=None, base_angular_acceleration=None):
    params = lambda name: config.terms[name].parameters
    errors = {
        'base_position': (current.base_pos_w-reference.base_pos_w).square().sum(-1),
        'base_orientation': orientation_error_squared(current.base_quat_w,reference.base_quat_w),
        'base_linear_velocity': (current.base_lin_vel_w-reference.base_lin_vel_w).square().sum(-1),
        'base_angular_velocity': (current.base_ang_vel_w-reference.base_ang_vel_w).square().sum(-1),
        'joint_position': (current.joint_pos-reference.joint_pos).square().sum(-1),
        'joint_velocity': (current.joint_vel-reference.joint_vel).square().mean(-1),
        'foot_position': (reference.keybody_pos_w-current.keybody_pos_w).square().sum((-2,-1)),
    }
    values = {name: tracking_kernel(error, params(name))
              for name,error in errors.items() if name in config.terms}
    if 'foot_velocity' in config.terms:
        if reference_foot_velocity is None:
            raise ValueError('foot_velocity reward requires reference world velocity')
        error = (foot_velocity-reference_foot_velocity).square().sum(-1).mean(-1)
        values['foot_velocity'] = tracking_kernel(error,params('foot_velocity'))
    for name,acc in [('base_linear_acceleration',base_linear_acceleration),
                     ('base_angular_acceleration',base_angular_acceleration)]:
        if name in config.terms:
            if acc is None:
                raise ValueError(name+' requires control-step acceleration')
            values[name] = torch.where(episode_steps > 1,acc.norm(dim=-1),torch.zeros_like(episode_steps,dtype=acc.dtype))
    stance = contact_schedule[frames] > .5
    swing = (~stance).to(current.joint_pos.dtype)
    normal_force = contact_force[...,2].abs()
    speed = foot_velocity[...,:2].norm(dim=-1)
    if 'stance_velocity' in config.terms:
        p = params('stance_velocity')
        valid = stance & (normal_force > p['contact_force_threshold_n'])
        values['stance_velocity'] = (torch.exp(-(speed/p['std']).square())*valid).sum(-1)/stance.sum(-1).clamp_min(1)
    values['swing_force'] = (torch.exp(-(contact_force.norm(dim=-1)/params('swing_force')['std']).square())*swing).sum(-1)/swing.sum(-1).clamp_min(1)
    if 'foot_swing_height' in config.terms:
        p = params('foot_swing_height')
        deficit = (p['min_height']-current.keybody_pos_w[...,2]).clamp_min(0)
        values['foot_swing_height'] = (torch.exp(-p['kappa']*deficit.square())*swing).mean(-1)
    if 'foot_impact' in config.terms:
        p = params('foot_impact')
        peak = normal_force if contact_history is None else contact_history[...,2].abs().amax(1)
        values['foot_impact'] = masked_scaled_huber((peak-p['force_threshold_n']).clamp_min(0),
            reference_touchdown_mask(contact_schedule,frames,p['touchdown_window_steps']),p['force_scale_n'])
    p = params('foot_slip')
    values['foot_slip'] = masked_scaled_huber(speed,stance & (normal_force > p['contact_force_threshold_n']),p['speed_scale'])
    if 'foothold_position' in config.terms:
        p = params('foothold_position')
        error = (current.keybody_pos_w[...,:2]-reference.keybody_pos_w[...,:2]).norm(dim=-1)
        values['foothold_position'] = masked_scaled_huber(error,
            reference_touchdown_mask(contact_schedule,frames,p['touchdown_window_steps']) &
            (normal_force > p['contact_force_threshold_n']),p['position_scale'])
    for name in ('foot_impact','foot_slip','foothold_position'):
        if name in values:
            values[name] *= episode_steps >= params(name)['grace_steps']
    values.update(
        action_rate=(raw_action-previous_action).abs().sum(-1).clamp(max=params('action_rate')['clip_max']),
        joint_acceleration=acceleration.norm(dim=-1),
        torque_limits=(torque.abs()-effort).clamp_min(0).sum(-1).clamp(max=params('torque_limits')['clip_max']),
        survival=(~terminated.bool()).to(current.joint_pos.dtype))
    if 'joint_limits' in config.terms:
        values['joint_limits'] = ((lower-current.joint_pos).clamp_min(0)+(current.joint_pos-upper).clamp_min(0)).sum(-1).clamp(max=params('joint_limits')['clip_max'])
    if 'raw_action_limits' in config.terms:
        values['raw_action_limits'] = (raw_action.abs()-params('raw_action_limits')['threshold']).clamp_min(0).square().mean(-1)
    weighted = {name: value*config.terms[name].weight*dt for name,value in values.items()}
    total = torch.stack(list(weighted.values())).sum(0)
    if not torch.isfinite(total).all():
        raise ValueError('Non-finite stepping_legacy reward')
    return total, weighted
