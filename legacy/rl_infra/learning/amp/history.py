"""AMP history sampling expressed in physical time."""
import math


def history_stride_steps(num_frames, control_dt, duration_time):
    """Return the smallest integer stride whose sampled history covers ``duration_time``.

    The current frame is included, so ``num_frames`` contains ``num_frames - 1``
    time intervals.  A stride of at least one preserves the historical behavior
    when ``duration_time`` is shorter than the dense history span.
    """
    num_frames = int(num_frames)
    control_dt = float(control_dt)
    duration_time = float(duration_time)
    if num_frames <= 0:
        raise ValueError('num_frames must be positive')
    if not math.isfinite(control_dt) or control_dt <= 0:
        raise ValueError('control_dt must be a positive finite number')
    if not math.isfinite(duration_time) or duration_time < 0:
        raise ValueError('duration_time must be a nonnegative finite number')
    if num_frames == 1:
        if duration_time > 0:
            raise ValueError('one history frame cannot cover a positive duration_time')
        return 1
    intervals = num_frames - 1
    # Subtract a scale-aware tolerance so exact ratios such as 0.3/(9/30)
    # do not spuriously round up because of floating-point representation.
    ratio = duration_time / (intervals * control_dt)
    return max(1, math.ceil(ratio - 1e-12 * max(1.0, abs(ratio))))


def history_buffer_steps(num_frames, stride_steps):
    """Number of dense control frames needed for a strided history."""
    return (int(num_frames) - 1) * int(stride_steps) + 1
