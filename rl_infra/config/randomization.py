"""Validation and capability selection for the domain-randomization contract."""
import math


def _value(config, name, default=None):
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _varies(bounds):
    return bounds is not None and len(bounds) == 2 and float(bounds[0]) != float(bounds[1])


def _non_nominal(bounds, nominal):
    return bounds is not None and len(bounds) == 2 and any(
        float(value) != nominal for value in bounds
    )


def selected_randomization_items(config):
    """Return the DR items whose configured reset/step behavior is nontrivial."""
    if not _value(config, "enabled", False):
        return frozenset()

    selected = set()
    dynamics = _value(config, "dynamics")
    if _non_nominal(_value(dynamics, "mass_scale"), 1.0):
        selected.add("mass_inertia")
    if any(_varies(_value(dynamics, name)) for name in (
        "static_friction", "dynamic_friction", "restitution",
    )):
        selected.add("material")

    com = _value(config, "base_com_offset")
    if any(_non_nominal(_value(com, axis), 0.0) for axis in ("x", "y", "z")):
        selected.add("center_of_mass")
    actuator = _value(config, "actuator")
    if any(_non_nominal(_value(actuator, name), 1.0) for name in (
        "stiffness_scale", "damping_scale",
    )):
        selected.add("pd_gains")

    disturbance = _value(config, "external_disturbance")
    if float(_value(disturbance, "vxy_m_s", 0.0) or 0.0) > 0:
        selected.add("planar_velocity_impulse")
    foot = _value(config, "foot_force")
    if (_value(foot, "enabled", False)
            and max(_value(foot, "magnitude_n", [0.0, 0.0])) > 0):
        selected.add("foot_force")
    torque = _value(config, "base_torque")
    if (_value(torque, "enabled", False)
            and max(_value(torque, "magnitude_nm", [0.0, 0.0])) > 0):
        selected.add("base_torque")
    noise = _value(config, "observation_noise")
    if (_value(noise, "enabled", False)
            and any(float(value) > 0 for value in (_value(noise, "std", {}) or {}).values())):
        selected.add("observation_noise")
    return frozenset(selected)


def validate_randomization(c, actor_terms):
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
    torque = getattr(c, 'base_torque', None)
    if torque is not None:
        pair(torque.magnitude_nm, 'base torque magnitude', minimum=0)
        pair(torque.interval_s, 'base torque interval', positive=True)
        if not math.isfinite(torque.duration_s) or torque.duration_s <= 0:
            raise ValueError('Base torque duration must be positive')
    if noise.distribution != 'gaussian' or not noise.actor_only:
        raise ValueError('Observation noise must be actor-only Gaussian')
    if set(noise.std) != {'torso_ang_vel_b','torso_gravity_b','joint_pos','joint_vel'}:
        raise ValueError('Observation noise requires exactly the four proprioceptive terms')
    if set(noise.std)-set(actor_terms) or any(not math.isfinite(v) or v < 0 for v in noise.std.values()):
        raise ValueError('Noise terms must exist in actor and have nonnegative finite standard deviations')
    # DR 只有开/关：启用即满强度，没有课程门槛需要校验。
