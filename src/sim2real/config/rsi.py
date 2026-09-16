"""Backend-free RSI configuration validation."""
import math

def validate_rsi(config):
    if config.start_mode not in ('first', 'random', 'adaptive'):
        raise ValueError('invalid RSI start_mode')
    if not math.isfinite(config.alpha) or not 0 < config.alpha <= 1:
        raise ValueError('RSI alpha must be in (0, 1]')
    if not math.isfinite(config.base_temperature) or config.base_temperature <= 0:
        raise ValueError('RSI base_temperature must be positive and finite')
    if not math.isfinite(config.uniform_floor_weight) or not 0 <= config.uniform_floor_weight <= 1:
        raise ValueError('RSI uniform_floor_weight must be in [0, 1]')
