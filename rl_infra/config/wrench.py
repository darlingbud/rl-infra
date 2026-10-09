"""Validation independent of the simulator."""
import math


def validate_wrench(config, rsi):
    for name in ('eta','beta_max','kp_linear','kd_linear','kp_angular','kd_angular'):
        value = getattr(config,name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'assistive_wrench.{name} must be finite and nonnegative')
    if not 0 < config.eta <= 1 or not 0 <= config.beta_max < 1:
        raise ValueError('assistive_wrench requires eta in (0,1] and beta_max in [0,1)')
    if config.enabled and rsi.start_mode != 'adaptive':
        raise ValueError('assistive_wrench requires adaptive RSI')
