"""Accumulated-yaw command and reset-count curriculum, ported from OhMyAMP."""

from __future__ import annotations
import math
from collections.abc import Sequence
from dataclasses import MISSING
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import wrap_to_pi
from rl_infra.learning.amp.multi_turn import yaw_from_quat

DEG = math.pi / 180.0


class TurnCommand(CommandTerm):
    cfg: TurnCommandCfg

    def __init__(self, cfg: TurnCommandCfg, env):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.target_yaw = torch.zeros(self.num_envs, device=self.device)
        self.turn_rate = torch.zeros(self.num_envs, device=self.device)
        self.accumulated_yaw = torch.zeros(self.num_envs, device=self.device)
        self.yaw_rate = torch.zeros(self.num_envs, device=self.device)
        self._prev_yaw = torch.zeros(self.num_envs, device=self.device)
        self._elapsed = torch.zeros(self.num_envs, device=self.device)
        self._settled_steps = torch.zeros(self.num_envs, device=self.device)
        self._completed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._hold_steps = torch.zeros(self.num_envs, device=self.device)
        self._still_window = max(1, int(cfg.success_hold_steps))
        self._still_hist = torch.zeros(
            self.num_envs, self._still_window, dtype=torch.bool, device=self.device
        )
        self._still_frac = torch.zeros(self.num_envs, device=self.device)
        self._reset_counter = 0
        for name in (
            'yaw_error',
            'abs_yaw_error',
            'yaw_rate',
            'yaw_rate_error',
            'reached',
            'settled',
            'completed',
            'success',
        ):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    @property
    def yaw(self) -> torch.Tensor:
        return yaw_from_quat(self.robot.data.root_quat_w)

    @property
    def yaw_error(self) -> torch.Tensor:
        return self.target_yaw - self.accumulated_yaw

    @property
    def reference_yaw(self) -> torch.Tensor:
        sign = torch.sign(self.target_yaw)
        ramp = self.turn_rate.abs() * self._elapsed
        return sign * torch.minimum(ramp, self.target_yaw.abs())

    @property
    def progress(self) -> torch.Tensor:
        return self.accumulated_yaw * torch.sign(self.target_yaw)

    @property
    def reference_rate(self) -> torch.Tensor:
        not_reached = self.progress < self.target_yaw.abs() - 1e-06
        return torch.where(not_reached, self.turn_rate, torch.zeros_like(self.turn_rate))

    @property
    def reached(self) -> torch.Tensor:
        return self.yaw_error.abs() <= self.cfg.reach_tolerance

    @property
    def settled(self) -> torch.Tensor:
        return self._settled_steps >= float(self.cfg.settle_steps)

    @property
    def completed(self) -> torch.Tensor:
        return self._completed

    @property
    def hold_time(self) -> torch.Tensor:
        return torch.where(self._completed, self._elapsed, torch.zeros_like(self._elapsed))

    @property
    def still(self) -> torch.Tensor:
        joint_vel_norm = self.robot.data.joint_vel.norm(dim=-1)
        return (self.yaw_rate.abs() <= self.cfg.reach_rate_tolerance) & (
            joint_vel_norm <= self.cfg.hold_joint_vel_tol
        )

    @property
    def success(self) -> torch.Tensor:
        return (self._hold_steps >= float(self.cfg.success_hold_steps)) & (
            self._still_frac >= float(self.cfg.success_still_frac)
        )

    @property
    def command(self) -> torch.Tensor:
        return torch.stack([self.yaw_error, self.reference_rate], dim=-1)

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        sign = torch.sign(torch.rand(n, device=self.device) - 0.5)
        self._reset_counter += n
        if self.cfg.curriculum:
            progress = min(1.0, self._reset_counter / max(1, self.cfg.curriculum_resets))
            frac = (
                self.cfg.curriculum_start_frac + (1.0 - self.cfg.curriculum_start_frac) * progress
            )
        else:
            frac = 1.0
        rate_lo, rate_hi = self.cfg.rate_range_deg_s
        rate_mag = torch.empty(n, device=self.device).uniform_(rate_lo, rate_hi)
        angle_limit = max(abs(self.cfg.angle_range_deg[0]), abs(self.cfg.angle_range_deg[1]))
        angle_cap = (
            torch.minimum(
                rate_mag * self.cfg.turn_time_budget_s,
                torch.full_like(rate_mag, float(angle_limit)),
            )
            * frac
        )
        angle_lo = torch.full_like(rate_mag, float(self.cfg.min_angle_deg) * frac)
        angle_cap = torch.maximum(angle_cap, angle_lo + 0.001)
        angle_mag = angle_lo + (angle_cap - angle_lo) * torch.rand(n, device=self.device)
        self.target_yaw[env_ids] = sign * angle_mag * DEG
        self.turn_rate[env_ids] = sign * rate_mag * DEG
        self.accumulated_yaw[env_ids] = 0.0
        self._elapsed[env_ids] = 0.0
        self.yaw_rate[env_ids] = 0.0
        self._settled_steps[env_ids] = 0.0
        self._completed[env_ids] = False
        self._hold_steps[env_ids] = 0.0
        self._still_hist[env_ids] = False
        self._still_frac[env_ids] = 0.0
        self._prev_yaw[env_ids] = self.yaw[env_ids]

    def _update_command(self):
        yaw = self.yaw
        delta = wrap_to_pi(yaw - self._prev_yaw)
        self.accumulated_yaw += delta
        self.yaw_rate = delta / self._env.step_dt
        self._prev_yaw = yaw
        self._elapsed = self._env.episode_length_buf.to(self.device).float() * self._env.step_dt
        settled_now = self.reached & (self.yaw_rate.abs() <= self.cfg.reach_rate_tolerance)
        self._settled_steps = torch.where(
            settled_now, self._settled_steps + 1.0, torch.zeros_like(self._settled_steps)
        )
        self._completed = self._completed | self.settled
        still_now = self._completed & self.still
        self._still_hist = torch.roll(self._still_hist, shifts=-1, dims=1)
        self._still_hist[:, -1] = still_now
        self._still_frac = self._still_hist.float().mean(dim=-1)
        self._hold_steps = torch.where(
            self._completed, self._hold_steps + 1.0, torch.zeros_like(self._hold_steps)
        )

    def _update_metrics(self):
        self.metrics['yaw_error'] = self.yaw_error
        self.metrics['abs_yaw_error'] = self.yaw_error.abs()
        self.metrics['yaw_rate'] = self.yaw_rate
        self.metrics['yaw_rate_error'] = self.yaw_rate - self.reference_rate
        self.metrics['reached'] = self.reached.float()
        self.metrics['settled'] = self.settled.float()
        self.metrics['completed'] = self._completed.float()
        self.metrics['success'] = self.success.float()


@configclass
class TurnCommandCfg(CommandTermCfg):
    class_type: type = TurnCommand
    asset_name: str = MISSING
    angle_range_deg: tuple[float, float] = MISSING
    rate_range_deg_s: tuple[float, float] = MISSING
    min_angle_deg: float = MISSING
    turn_time_budget_s: float = MISSING
    reach_tolerance: float = MISSING
    reach_rate_tolerance: float = MISSING
    settle_steps: int = MISSING
    success_hold_steps: int = MISSING
    hold_joint_vel_tol: float = MISSING
    success_still_frac: float = MISSING
    curriculum: bool = MISSING
    curriculum_start_frac: float = MISSING
    curriculum_resets: int = MISSING
    resampling_time_range: tuple[float, float] = MISSING
