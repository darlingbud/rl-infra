"""Validation of the current, ungrouped DR contract."""
import math
from omegaconf import OmegaConf


def validate_randomization(c, actor_terms, task):
    def pair(values, name, minimum=None, maximum=None, positive=False):
        if (len(values) != 2 or any(not math.isfinite(v) for v in values) or values[0] > values[1]
                or (minimum is not None and values[0] < minimum)
                or (maximum is not None and values[1] > maximum) or (positive and values[0] <= 0)):
            raise ValueError('Invalid DR range: '+name)
    for name in ('static_friction','dynamic_friction'):
        pair(c.dynamics[name],name,minimum=0)
    pair(c.dynamics.restitution,'restitution',minimum=0,maximum=1)
    pair(c.dynamics.mass_scale,'mass_scale',positive=True)
    for name in ('x','y','z'):
        pair(c.base_com_offset[name],'base_com_offset.'+name)
    if list(c.base_com_offset.y) != [0.,0.] or list(c.base_com_offset.z) != [0.,0.]:
        raise ValueError('Only fore/aft base CoM randomization is supported')
    for name in ('stiffness_scale','damping_scale'):
        pair(c.actuator[name],name,positive=True)
    impulse = c.external_disturbance
    if (impulse.kind,impulse.direction,impulse.operation) != ('base_impulsive_push','uniform_angle','add_velocity'):
        raise ValueError('Base disturbance must add a uniformly directed planar velocity impulse')
    pair(impulse.interval_s,'push interval',minimum=0)
    if impulse.interval_s[1] <= 0 or not math.isfinite(impulse.vxy_m_s) or impulse.vxy_m_s < 0:
        raise ValueError('Invalid base impulse interval or magnitude')
    foot = c.foot_force
    pair(foot.magnitude_n,'foot force magnitude',minimum=0)
    pair(foot.interval_s,'foot force interval',positive=True)
    if not math.isfinite(foot.duration_s) or foot.duration_s <= 0:
        raise ValueError('Foot force duration must be positive')
    noise = c.observation_noise
    if noise.distribution != 'gaussian' or not noise.actor_only:
        raise ValueError('Observation noise must be actor-only Gaussian')
    if set(noise.std) != {'torso_ang_vel_b','torso_gravity_b','joint_pos','joint_vel'}:
        raise ValueError('Observation noise requires exactly the four proprioceptive terms')
    if set(noise.std)-set(actor_terms) or any(not math.isfinite(v) or v < 0 for v in noise.std.values()):
        raise ValueError('Noise terms must exist in actor and have nonnegative finite standard deviations')
    from sim2real.curricula.unified import UnifiedCurriculum
    course = OmegaConf.to_container(c.capability,resolve=True)
    UnifiedCurriculum(course)
    passing = course['passing']
    ratio = passing['termination_ratio']
    if not math.isfinite(ratio) or not 0 < ratio < 1:
        raise ValueError('Curriculum termination_ratio must be between 0 and 1')
    foot_gate = ('foot_position_rms_m' if 'foot_position_rms_m' in passing['error_gates']
                 else 'foot_position_max_m')
    sources = {foot_gate:'foot_position_error_m',
               'base_position_error_m':'base_position_error_m',
               'base_orientation_error_rad':'base_orientation_error_rad'}
    if set(passing['error_gates']) != set(sources):
        raise ValueError('Course requires foot, base-position and reference-orientation gates')
    for name, source in sources.items():
        if not math.isclose(passing['error_gates'][name]['threshold'],getattr(task,source)*ratio,rel_tol=1e-12,abs_tol=0):
            raise ValueError('Course thresholds must equal termination_ratio times termination: '+name)
