"""Backend-free validation of the current reward contract."""
import math

TRACKING_TERMS = (
    'base_position', 'base_orientation', 'base_angular_velocity', 'base_linear_velocity',
    'joint_position', 'joint_velocity', 'keybody_position',
)
PENALTY_TERMS = ('action_smoothness', 'joint_acceleration', 'raw_action_limits', 'joint_position_limit', 'joint_torque_limit')


def tracking_names(config):
    """Configuration order; active normalized kernels shared by RSI and Critic."""
    return tuple(name for name, term in config.terms.items() if term.tracking and term.weight > 0)


def validate_config(config):
    """Validate the single supported reward contract before launching physics."""
    if config.kind == 'yaw_turn':
        if config.scale_by_dt or config.zest is not None:
            raise ValueError('Yaw-turn reward is per control step and must not contain ZEST settings')
        required = {'yaw_rate_tracking','yaw_accuracy','anchor_position','planar_velocity','upright',
                    'action_rate','joint_torque','foot_slip'}
        if set(config.terms) != required:
            raise ValueError('Yaw-turn reward terms differ: '+str(sorted(set(config.terms)^required)))
        positive = {'yaw_rate_tracking','yaw_accuracy','anchor_position','planar_velocity','upright'}
        parameter = {'yaw_rate_tracking':'sigma_rad_s','yaw_accuracy':'sigma_rad',
                     'anchor_position':'sigma_m','planar_velocity':'sigma_m_s'}
        for name,term in config.terms.items():
            if not math.isfinite(term.weight) or (name in positive and term.weight < 0) or (name not in positive and term.weight > 0):
                raise ValueError('Yaw-turn positive rewards must be nonnegative and penalties nonpositive')
            expected = {parameter[name]} if name in parameter else set()
            if set(term.parameters) != expected:
                raise ValueError('Unexpected yaw-turn parameters for '+name)
            if expected and (not math.isfinite(next(iter(term.parameters.values()))) or next(iter(term.parameters.values())) <= 0):
                raise ValueError('Yaw-turn reward scales must be positive')
        return
    if config.kind != 'zest' or not config.scale_by_dt:
        raise ValueError('Expected ZEST reward with control-dt scaling')
    if config.zest.keybody_frame != 'base':
        raise ValueError('Keybody tracking requires full base-local coordinates')
    if not math.isfinite(config.zest.kappa) or config.zest.kappa <= 0:
        raise ValueError('Reward kappa must be positive')
    if config.zest.torque_source not in ('computed', 'applied'):
        raise ValueError('Torque source must be computed or applied')
    if config.zest.input_semantics not in ('backend_native','control_transition_v1'):
        raise ValueError('Unknown reward input semantics')
    if config.zest.input_semantics == 'control_transition_v1':
        if config.zest.torque_source != 'computed':
            raise ValueError('Transition rewards require nominal computed PD demand')
        for name in ('transition_height_error_m','transition_tilt_error'):
            value = getattr(config.zest,name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Transition failure thresholds must be positive and finite')
        if any(config.terms[name].weight != 0 for name in ('feet_slip','feet_contact_force')):
            raise ValueError('contact rewards require measured/predicted forces; unavailable in transition state')
    names = list(config.zest.keybody_names)
    if not names or len(set(names)) != len(names):
        raise ValueError('Reward keybody names must be nonempty and unique')
    required = set(TRACKING_TERMS) | set(PENALTY_TERMS) | {'feet_slip', 'feet_contact_force', 'survival'}
    if set(config.terms) - required:
        raise ValueError('Unknown reward terms: '+str(sorted(set(config.terms)-required)))
    for name,term in config.terms.items():
        if not math.isfinite(term.weight):
            raise ValueError('Reward weights must be finite')
        if type(term.tracking) is not bool:
            raise ValueError('Reward tracking must be boolean')
        if term.tracking and name not in TRACKING_TERMS:
            raise ValueError('Only normalized tracking kernels may be tagged tracking')
        positive = name in TRACKING_TERMS or name == 'survival'
        if (positive and term.weight < 0) or (not positive and term.weight > 0):
            raise ValueError('Tracking/survival weights nonnegative; penalties nonpositive')
        params = term.parameters
        if name in TRACKING_TERMS:
            expected = {'sigma', 'aggregation'} if name == 'keybody_position' else {'sigma'}
            if set(params) != expected or not math.isfinite(params['sigma']) or params['sigma'] <= 0:
                raise ValueError('Each tracking kernel requires a positive sigma')
            if name == 'keybody_position' and params['aggregation'] != 'power_mean_4':
                raise ValueError('Keybody position requires power_mean_4 aggregation')
        elif name == 'joint_torque_limit' and params:
            if (set(params) != {'limit_source','soft_limit_factor'}
                    or params['limit_source'] != 'actuator'
                    or not isinstance(params['soft_limit_factor'], (int,float))
                    or not math.isfinite(params['soft_limit_factor'])
                    or not 0 < params['soft_limit_factor'] <= 1):
                raise ValueError('Torque penalty requires actuator limit and soft_limit_factor in (0,1]')
        elif name == 'raw_action_limits':
            if set(params) != {'threshold'} or not math.isfinite(params['threshold']) or params['threshold'] <= 0:
                raise ValueError('Raw action penalty requires a positive threshold')
        elif name == 'feet_slip':
            if set(params) != {'speed_scale', 'contact_force_threshold_n'} or any(
                not math.isfinite(v) or v <= 0 for v in params.values()
            ):
                raise ValueError('Feet slip requires positive speed scale and force threshold')
        elif name == 'feet_contact_force':
            if set(params) != {'max_force_n'} or not math.isfinite(params['max_force_n']) or params['max_force_n'] <= 0:
                raise ValueError('Contact penalty requires a positive force threshold')
        elif params:
            raise ValueError('Unexpected parameters for reward '+name)
    if not any(t.tracking and t.weight > 0 for t in config.terms.values()):
        raise ValueError('At least one positive tracking term is required for RSI')
