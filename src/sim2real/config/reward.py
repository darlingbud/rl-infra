"""Backend-free validation of the current reward contract."""
import math

TRACKING_TERMS = (
    'base_position', 'base_orientation', 'base_angular_velocity', 'base_linear_velocity',
    'joint_position', 'keybody_position', 'keybody_orientation',
)
PENALTY_TERMS = ('action_smoothness', 'joint_acceleration', 'joint_position_limit', 'joint_torque_limit')


def validate_config(config):
    """Validate the single supported reward contract before launching physics."""
    if config.kind != 'zest' or not config.scale_by_dt:
        raise ValueError('Expected ZEST reward with control-dt scaling')
    if config.zest.keybody_frame != 'base':
        raise ValueError('Keybody tracking requires full base-local coordinates')
    if not math.isfinite(config.zest.kappa) or config.zest.kappa <= 0:
        raise ValueError('Reward kappa must be positive')
    if config.zest.torque_source not in ('computed', 'applied'):
        raise ValueError('Torque source must be computed or applied')
    names = list(config.zest.keybody_names)
    if not names or len(set(names)) != len(names):
        raise ValueError('Reward keybody names must be nonempty and unique')
    required = set(TRACKING_TERMS) | set(PENALTY_TERMS) | {'feet_slip', 'feet_contact_force', 'survival'}
    if set(config.terms) != required:
        raise ValueError('Reward requires exactly the configured 14 ZEST/contact terms')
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
            if set(params) != {'sigma'} or not math.isfinite(params['sigma']) or params['sigma'] <= 0:
                raise ValueError('Each tracking kernel requires a positive sigma')
        elif name == 'feet_slip':
            if dict(params) != {'contact_source': 'reference_contact_state'}:
                raise ValueError('Feet slip must use reference contact_state')
        elif name == 'feet_contact_force':
            if set(params) != {'max_force_n'} or not math.isfinite(params['max_force_n']) or params['max_force_n'] <= 0:
                raise ValueError('Contact penalty requires a positive force threshold')
        elif params:
            raise ValueError('Unexpected parameters for reward '+name)
    if not any(t.tracking and t.weight > 0 for t in config.terms.values()):
        raise ValueError('At least one positive tracking term is required for RSI')
