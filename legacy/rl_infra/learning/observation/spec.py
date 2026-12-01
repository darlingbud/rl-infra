"""Backend-free observation names, validation and exact layout."""

PROPRIOCEPTION = ('torso_ang_vel_b', 'torso_gravity_b', 'joint_pos', 'joint_vel', 'last_action')
REFERENCE = ('reference_base_height', 'reference_base_lin_vel_b', 'reference_base_ang_vel_b',
             'reference_gravity_b', 'reference_joint_pos')
TRACKING_OFFSET = ('reference_yaw_error_sincos', 'reference_base_position_error_xy')
COMMAND = ('command_yaw_error_sin', 'command_yaw_error_cos', 'command_turn_rate_limit')


def widths(joints, keybodies, links, shapes, preview_count, tracking_count, future_terms):
    if any(type(v) is not int or v < 0 for v in (joints,keybodies,links,shapes,preview_count,tracking_count)):
        raise ValueError('Observation dimensions require nonnegative integer sizes')
    if joints == 0 or keybodies == 0:
        raise ValueError('Observation requires joints and keybodies')
    result = {
        'torso_ang_vel_b':3, 'torso_gravity_b':3, 'joint_pos':joints, 'joint_vel':joints,
        'last_action':joints, 'reference_base_height':1, 'reference_base_lin_vel_b':3,
        'reference_base_ang_vel_b':3, 'reference_gravity_b':3, 'reference_joint_pos':joints,
        'future_reference':0, 'base_lin_vel':3, 'base_height':1,
        'reference_rotation_error_6d':6,
        'reference_yaw_error_sincos':2, 'reference_base_position_error_xy':2,
        'command_yaw_error_sin':1, 'command_yaw_error_cos':1, 'command_turn_rate_limit':1,
        'command_yaw_error_sin_gt':1, 'command_yaw_error_cos_gt':1,
        'command_anchor_displacement_b':2,
        'base_contact_force_b':3, 'keybody_contact_forces_b':3*keybodies,
        'keybody_positions_b':3*keybodies, 'keybody_linear_velocities_b':3*keybodies,
        'tracking_rewards':tracking_count, 'task_phase':1, 'dr_link_masses':links,
        'dr_shape_materials':3*shapes, 'dr_base_com_offset_b':3, 'dr_joint_stiffness':joints,
        'dr_joint_damping':joints, 'dr_applied_base_delta_v_xy_w':2,
        'dr_applied_foot_forces_w':3*keybodies, 'dr_observation_noise_std':4,
        'dr_strength':1,
        'assistive_force':3, 'assistive_torque':3, 'assistive_wrench_scale':1,
    }
    future_terms = list(future_terms)
    if len(set(future_terms)) != len(future_terms) or set(future_terms)-set(REFERENCE):
        raise ValueError('Future reference terms must be unique fields from the reference contract')
    if preview_count and not future_terms:
        raise ValueError('Future reference windows require explicit future reference terms')
    result['future_reference'] = preview_count*sum(result[name] for name in future_terms)
    return result


def validate_observation(config):
    allowed = set(widths(12,4,1,1,len(config.future_reference_offsets),0,
                         config.future_reference_terms))
    actor_allowed = set(PROPRIOCEPTION+REFERENCE+COMMAND+TRACKING_OFFSET) | {'future_reference'}
    for group in ('actor','critic'):
        terms = list(getattr(config,group+'_terms'))
        history = list(getattr(config,group+'_history_terms'))
        if not terms or len(set(terms)) != len(terms) or set(terms)-allowed:
            raise ValueError('Invalid/duplicate '+group+' observation terms')
        if group == 'actor' and set(terms)-actor_allowed:
            raise ValueError('Actor must not receive privileged observations')
        if len(set(history)) != len(history) or set(history)-set(terms) or set(history)-set(PROPRIOCEPTION):
            raise ValueError('Only selected proprioception terms may use history')
    offsets = list(config.history_offsets)
    if (not offsets or offsets[-1] != 0 or len(offsets) != config.history_length
            or offsets != sorted(set(offsets)) or any(type(v) is not int or v > 0 for v in offsets)):
        raise ValueError('History offsets must be unique increasing integer steps ending in zero')
    if config.history_order != 'oldest_first' or config.history_layout != 'term_major' or config.reset_fill != 'repeat_first':
        raise ValueError('History contract requires oldest_first, term_major, repeat_first')
    future = list(config.future_reference_offsets)
    if future != sorted(set(future)) or any(type(v) is not int or v <= 0 for v in future):
        raise ValueError('Future offsets must be unique increasing positive control steps')
    if config.future_reference_steps != len(future):
        raise ValueError('Future step count and explicit offsets differ')
    uses_future = any('future_reference' in getattr(config,g+'_terms') for g in ('actor','critic'))
    future_terms = list(config.future_reference_terms)
    if uses_future != bool(future) or bool(future) != bool(future_terms):
        raise ValueError('Future reference offsets and observation term must be enabled together')
    if config.future_reference_boundary not in ('clamp','episode_clamp'):
        raise ValueError('Reference boundary must clamp to episode horizon')
    if type(config.reference_time_offset_steps) is not int or config.reference_time_offset_steps < 0:
        raise ValueError('Single reference offset must be a nonnegative control step')
    if config.normalization not in ('running','none'):
        raise ValueError('Unsupported observation normalization')


def layout(config, group, sizes):
    """Exact concatenation: current terms, then term-major sparse histories."""
    terms = list(getattr(config,group+'_terms'))
    history = list(getattr(config,group+'_history_terms'))
    current = [n for n in terms if n not in history]
    offset, result = 0, []
    for name in current+history:
        if name not in sizes or sizes[name] <= 0:
            raise ValueError('Unknown or unresolved observation dimension: '+name)
        steps = list(config.history_offsets) if name in history else [0]
        size = sizes[name]*len(steps)
        result.append({'name':name,'offset':offset,'width_per_frame':sizes[name],
                       'length':size,'history_offsets':steps if name in history else None})
        offset += size
    return {'terms':result,'dimension':offset}
