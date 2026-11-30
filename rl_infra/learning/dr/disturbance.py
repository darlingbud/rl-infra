"""Shared sampling and episode-scoped schedules for physical disturbances."""
from dataclasses import dataclass
import math

import torch

from rl_infra.config.randomization import selected_randomization_items
from rl_infra.learning.dr.sampling import sample


@dataclass(frozen=True)
class DisturbanceSample:
    """Disturbances sampled for one control step, in SI units and world axes."""

    velocity_delta_xy_w: torch.Tensor
    foot_force_w: torch.Tensor
    base_torque_w: torch.Tensor


class DisturbanceSchedule:
    """Sample velocity impulses and duration-bounded wrench pulses per environment.

    The velocity impulse is an additive world-frame XY velocity in m/s. Foot
    forces and base torques are world-frame vectors in N and N·m respectively.
    Reset clears active pulses and starts fresh independent interval schedules.
    """

    def __init__(self, config, *, count, device, dt, generator=None):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Disturbance control period must be positive and finite")
        self.config = config
        self.device = torch.device(device)
        self.count = int(count)
        self.dt = float(dt)
        self.generator = generator
        self.items = selected_randomization_items(config)
        self.velocity_wait = torch.zeros(count, device=device)
        self.foot_wait = torch.zeros(count, device=device)
        self.torque_wait = torch.zeros(count, device=device)
        self.foot_steps = torch.zeros(count, dtype=torch.long, device=device)
        self.torque_steps = torch.zeros(count, dtype=torch.long, device=device)
        self.velocity_delta_xy_w = torch.zeros(count, 2, device=device)
        self.force = torch.zeros(count, 4, 3, device=device)
        self.torque = torch.zeros(count, 3, device=device)

    def state_dict(self):
        """Save schedule identity/RNG, not live episode pulses or countdowns.

        Full training recovery intentionally starts new episodes. Episode-local
        waits and active forces are therefore discarded; the lifecycle restores
        the global RNG (or this explicitly supplied generator) before reset
        samples a fresh schedule.
        """
        return {
            "format": "disturbance-schedule-v1",
            "resume_policy": "fresh_episode_reset",
            "selected_items": sorted(self.items),
            "count": self.count,
            "dt": self.dt,
            "generator_state": (
                None if self.generator is None else self.generator.get_state().clone()
            ),
        }

    def load_state_dict(self, state):
        """Validate compatible schedule identity and restore only its RNG."""
        if (
            state.get("format") != "disturbance-schedule-v1"
            or state.get("resume_policy") != "fresh_episode_reset"
            or state.get("selected_items") != sorted(self.items)
            or state.get("count") != self.count
            or state.get("dt") != self.dt
        ):
            raise ValueError("Disturbance schedule checkpoint is incompatible")
        saved_generator = state.get("generator_state")
        if (saved_generator is None) != (self.generator is None):
            raise ValueError("Disturbance schedule RNG checkpoint is incompatible")
        if self.generator is not None:
            self.generator.set_state(saved_generator.cpu())

    def _interval_sample(self, bounds, count):
        return sample(
            bounds, 1.0, (count,), self.device, generator=self.generator,
        )

    def reset(self, ids):
        """Clear selected environments and restart only their schedules."""
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        self.velocity_delta_xy_w[ids] = 0
        self.force[ids] = 0
        self.torque[ids] = 0
        self.foot_steps[ids] = 0
        self.torque_steps[ids] = 0
        if "planar_velocity_impulse" in self.items:
            self.velocity_wait[ids] = self._interval_sample(
                self.config.external_disturbance.interval_s, len(ids))
        if "foot_force" in self.items:
            self.foot_wait[ids] = self._interval_sample(
                self.config.foot_force.interval_s, len(ids))
        if "base_torque" in self.items:
            self.torque_wait[ids] = self._interval_sample(
                self.config.base_torque.interval_s, len(ids))

    def _event_ids(self, wait, interval):
        wait.sub_(self.dt)
        ids = (wait <= max(1e-9, self.dt * 1e-6)).nonzero().flatten()
        if ids.numel():
            wait[ids] = self._interval_sample(interval, len(ids))
        return ids

    @staticmethod
    def _direction(count, device, generator):
        direction = torch.randn(
            count, 3, device=device, generator=generator)
        return direction / direction.norm(dim=-1, keepdim=True).clamp(min=1e-9)

    def step(self, strength=1.0):
        """Advance schedules once and return impulses/pulses for this control step."""
        self.velocity_delta_xy_w.zero_()
        if strength <= 0 or not self.config.enabled:
            self.force.zero_()
            self.torque.zero_()
            self.foot_steps.zero_()
            self.torque_steps.zero_()
            return DisturbanceSample(
                self.velocity_delta_xy_w, self.force, self.torque)

        self.foot_steps.sub_(1).clamp_(min=0)
        self.torque_steps.sub_(1).clamp_(min=0)
        self.force[self.foot_steps == 0] = 0
        self.torque[self.torque_steps == 0] = 0

        if "planar_velocity_impulse" in self.items:
            impulse = self.config.external_disturbance
            ids = self._event_ids(self.velocity_wait, impulse.interval_s)
            if ids.numel():
                angle = torch.rand(
                    len(ids), device=self.device, generator=self.generator
                ) * (2 * math.pi)
                self.velocity_delta_xy_w[ids] = torch.stack(
                    (angle.cos(), angle.sin()), dim=-1) * impulse.vxy_m_s * strength

        if "foot_force" in self.items:
            config = self.config.foot_force
            ids = self._event_ids(self.foot_wait, config.interval_s)
            if ids.numel():
                direction = self._direction(
                    len(ids), self.device, self.generator)
                magnitude = sample(
                    config.magnitude_n, strength, (len(ids),), self.device,
                    generator=self.generator,
                )
                foot = torch.randint(
                    4, (len(ids),), device=self.device, generator=self.generator)
                self.force[ids] = 0
                self.force[ids, foot] = direction * magnitude[:, None]
                self.foot_steps[ids] = math.ceil(config.duration_s / self.dt)

        if "base_torque" in self.items:
            config = self.config.base_torque
            ids = self._event_ids(self.torque_wait, config.interval_s)
            if ids.numel():
                direction = self._direction(
                    len(ids), self.device, self.generator)
                magnitude = sample(
                    config.magnitude_nm, strength, (len(ids),), self.device,
                    generator=self.generator,
                )
                self.torque[ids] = direction * magnitude[:, None]
                self.torque_steps[ids] = math.ceil(config.duration_s / self.dt)

        return DisturbanceSample(
            self.velocity_delta_xy_w, self.force, self.torque)
