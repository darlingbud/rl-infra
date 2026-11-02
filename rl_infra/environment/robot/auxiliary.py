"""Episode-local validity of measurements produced by a physics step."""
import torch


def episode_measurement(value, steps):
    """Use zero before the first physics step, without changing simulator caches.

    Teleporting an articulation does not produce a new effort/contact measurement.
    Isaac Lab may expose initialization contacts or the previous episode's effort.
    The first completed control step makes these measurements valid again.
    """
    valid = (steps > 0).reshape(*steps.shape, *((1,) * (value.ndim - steps.ndim)))
    return torch.where(valid, value, 0.)
