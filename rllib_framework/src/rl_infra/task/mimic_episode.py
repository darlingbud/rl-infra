"""Mimic reference episode lifecycle and RSI feedback."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from rl_infra.motion.adaptive_rsi import AdaptiveRSISampler
from rl_infra.motion.reference import ReferenceMotion, ReferenceStateBatch
from rl_infra.motion.trajectory import MotionLibrary


@dataclass(frozen=True)
class RobotInitialization:
    """Reference-derived generalized state supplied as a backend reset contract."""

    root_pos_w: torch.Tensor
    root_quat_w: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    root_lin_vel_w: torch.Tensor
    root_ang_vel_w: torch.Tensor


@dataclass(frozen=True)
class ResetPerturbation:
    """Explicit reference-reset perturbation bounds; no implicit defaults applied."""

    enabled: bool = False
    root_position_half_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    root_rotation_half_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    root_linear_velocity_half_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    root_angular_velocity_half_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    joint_position_half_rad: float = 0.0

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        for field in (
            "root_position_half_m",
            "root_rotation_half_rad",
            "root_linear_velocity_half_m_s",
            "root_angular_velocity_half_rad_s",
        ):
            values = getattr(self, field)
            if len(values) != 3 or any(
                not math.isfinite(value) or value < 0 for value in values
            ):
                raise ValueError(
                    f"{field} must contain three finite nonnegative values"
                )
        if (
            not math.isfinite(self.joint_position_half_rad)
            or self.joint_position_half_rad < 0
        ):
            raise ValueError("joint_position_half_rad must be finite and nonnegative")


@dataclass(frozen=True)
class EpisodeReset:
    """Reference episode reset data and initial observation-independent state."""

    trajectory_index: torch.Tensor
    start_frame: torch.Tensor
    bucket_index: torch.Tensor
    reference: ReferenceStateBatch
    future_reference: ReferenceStateBatch
    initial_robot_state: RobotInitialization


@dataclass(frozen=True)
class EpisodeOutcome:
    """One-step status and pre-reset final-state contract for selected slots."""

    trajectory_index: torch.Tensor
    start_frame: torch.Tensor
    frame_index: torch.Tensor
    reference: ReferenceStateBatch
    future_reference: ReferenceStateBatch
    terminated: torch.Tensor
    truncated: torch.Tensor
    completed: torch.Tensor
    failure_reasons: dict[str, torch.Tensor]
    final_reference: ReferenceStateBatch
    final_robot_observations: tuple[object | None, ...]

    @property
    def done(self) -> torch.Tensor:
        """Whether each selected episode needs a reset."""
        return self.terminated | self.truncated

    @property
    def should_bootstrap(self) -> torch.Tensor:
        """Only timeout truncations without any termination bootstrap."""
        return self.truncated & ~self.terminated


@dataclass(frozen=True)
class EpisodeMemory:
    """Per-slot action, reward and episode statistics owned by the task."""

    previous_action: torch.Tensor
    previous_reward: torch.Tensor
    reward_sum: torch.Tensor
    steps: torch.Tensor


class MimicEpisode:
    """Own Mimic episode lifecycle while querying reference motion by index."""

    def __init__(
        self,
        motions: MotionLibrary,
        *,
        mode: str = "adaptive",
        bin_frames: int = 5,
        ema_alpha: float = 0.005,
        base_temperature: float = 1.0,
        uniform_mix: float = 0.15,
        future_frames: int = 0,
        max_episode_seconds: float = 10.0,
        control_hz: float = 50.0,
        num_slots: int = 1,
        seed: int | None = None,
        device: str | torch.device = "cpu",
        reset_perturbation: ResetPerturbation = ResetPerturbation(),
    ):
        if (
            isinstance(bin_frames, bool)
            or not isinstance(bin_frames, int)
            or bin_frames < 1
        ):
            raise ValueError("bin_frames must be a positive integer")
        if (
            isinstance(future_frames, bool)
            or not isinstance(future_frames, int)
            or future_frames < 0
        ):
            raise ValueError("future_frames must be a nonnegative integer")
        if control_hz != 50.0:
            raise ValueError("reference episode control_hz must equal 50.0")
        if (
            isinstance(max_episode_seconds, bool)
            or not math.isfinite(max_episode_seconds)
            or max_episode_seconds <= 0
        ):
            raise ValueError("max_episode_seconds must be positive and finite")
        if (
            isinstance(num_slots, bool)
            or not isinstance(num_slots, int)
            or num_slots < 1
        ):
            raise ValueError("num_slots must be a positive integer")

        self.bin_frames = bin_frames
        self.future_frames = future_frames
        self.max_episode_steps = int(max_episode_seconds * 50.0 + 1e-9)
        if self.max_episode_steps < 1:
            raise ValueError("max_episode_seconds must allow at least one 50 Hz step")
        self.num_slots = num_slots
        self.device = torch.device(device)
        self.reset_perturbation = reset_perturbation
        self._generator = torch.Generator(device=self.device)
        if seed is not None:
            self._generator.manual_seed(seed)
        self.sampler = AdaptiveRSISampler(
            motions,
            mode=mode,
            bin_frames=bin_frames,
            ema_alpha=ema_alpha,
            base_temperature=base_temperature,
            uniform_mix=uniform_mix,
            seed=seed,
            device=self.device,
        )
        self.reference_motion = ReferenceMotion(motions, device=self.device)
        self._frame_counts = torch.tensor(
            [motion.frame_count for motion in motions],
            dtype=torch.long,
            device=self.device,
        )
        self._trajectory = torch.full(
            (num_slots,), -1, dtype=torch.long, device=self.device
        )
        self._start = torch.full_like(self._trajectory, -1)
        self._frame = torch.full_like(self._trajectory, -1)
        self._bucket = torch.full_like(self._trajectory, -1)
        self._active = torch.zeros(num_slots, dtype=torch.bool, device=self.device)
        joints = motions[0].joint_pos.shape[1]
        self._previous_action = torch.zeros(
            (num_slots, joints), dtype=torch.float32, device=self.device
        )
        self._previous_reward = torch.zeros(
            num_slots, dtype=torch.float32, device=self.device
        )
        self._reward_sum = torch.zeros_like(self._previous_reward)
        self._steps = torch.zeros(num_slots, dtype=torch.long, device=self.device)
        self._tracking_similarity_sum = torch.zeros(
            num_slots, dtype=torch.float64, device=self.device
        )
        self._tracking_similarity_steps = torch.zeros(
            num_slots, dtype=torch.long, device=self.device
        )

    @property
    def memory(self) -> EpisodeMemory:
        """Read the current slot histories and episode statistics."""
        return EpisodeMemory(
            self._previous_action.clone(),
            self._previous_reward.clone(),
            self._reward_sum.clone(),
            self._steps.clone(),
        )

    def reset(self, slot_ids: Sequence[int] | torch.Tensor) -> EpisodeReset:
        """Reset selected slots to independently sampled reference states."""
        slots = self._slots(slot_ids)
        samples = self.sampler.sample_starts(len(slots))
        self._trajectory[slots] = samples.trajectory_index
        self._start[slots] = samples.frame_index
        self._frame[slots] = samples.frame_index
        self._bucket[slots] = samples.bucket_index
        self._active[slots] = True
        self._previous_action[slots] = 0.0
        self._previous_reward[slots] = 0.0
        self._reward_sum[slots] = 0.0
        self._steps[slots] = 0
        self._tracking_similarity_sum[slots] = 0.0
        self._tracking_similarity_steps[slots] = 0
        reference = self.reference_motion.read(
            self._trajectory[slots], self._frame[slots]
        )
        future = self._read_future(self._trajectory[slots], self._frame[slots])
        initial = self._initial_robot_state(reference)
        return EpisodeReset(
            self._trajectory[slots].clone(),
            self._start[slots].clone(),
            self._bucket[slots].clone(),
            reference,
            future,
            initial,
        )

    def advance(
        self,
        slot_ids: Sequence[int] | torch.Tensor,
        *,
        actions: torch.Tensor | None = None,
        rewards: torch.Tensor | None = None,
        tracking_similarities: torch.Tensor | None = None,
        failure_reasons: Mapping[str, torch.Tensor] | None = None,
        robot_observations: Sequence[object | None] | None = None,
    ) -> EpisodeOutcome:
        """Advance selected active episodes by exactly one reference frame."""
        slots = self._slots(slot_ids)
        if not self._active[slots].all():
            raise ValueError("all selected slots must have active episodes")
        count = len(slots)
        if actions is not None:
            actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
            if (
                actions.shape != self._previous_action[slots].shape
                or not torch.isfinite(actions).all()
            ):
                raise ValueError(
                    "actions must be finite with shape (selected_slots, joint_count)"
                )
        if rewards is not None:
            rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
            if rewards.shape != (count,) or not torch.isfinite(rewards).all():
                raise ValueError("rewards must be finite with shape (selected_slots,)")
        if tracking_similarities is not None:
            tracking_similarities = torch.as_tensor(
                tracking_similarities, dtype=torch.float64, device=self.device
            )
            if (
                tracking_similarities.shape != (count,)
                or not torch.isfinite(tracking_similarities).all()
                or (tracking_similarities < 0).any()
                or (tracking_similarities > 1).any()
            ):
                raise ValueError(
                    "tracking_similarities must be finite values in [0, 1] "
                    "with shape (selected_slots,)"
                )
        if robot_observations is not None and len(robot_observations) != count:
            raise ValueError(
                "robot_observations must contain one value per selected slot"
            )
        failure_masks = {}
        if failure_reasons is not None:
            for name, mask in failure_reasons.items():
                if not name or name in failure_masks:
                    raise ValueError("failure reason names must be nonempty and unique")
                mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
                if mask.shape != (count,):
                    raise ValueError(
                        "each failure reason must have shape (selected_slots,)"
                    )
                failure_masks[name] = mask

        if actions is not None:
            self._previous_action[slots] = actions
        if rewards is not None:
            self._previous_reward[slots] = rewards
            self._reward_sum[slots] += rewards
        if tracking_similarities is not None:
            self._tracking_similarity_sum[slots] += tracking_similarities
            self._tracking_similarity_steps[slots] += 1

        self._steps[slots] += 1
        last_frames = self._frame_counts[self._trajectory[slots]] - 1
        self._frame[slots] = torch.minimum(self._frame[slots] + 1, last_frames)
        completed = self._frame[slots] == last_frames
        failed = (
            torch.stack(list(failure_masks.values()), dim=0).any(dim=0)
            if failure_masks
            else torch.zeros(count, dtype=torch.bool, device=self.device)
        )
        terminated = failed | completed
        truncated = self._steps[slots] >= self.max_episode_steps
        done = terminated | truncated
        complete_similarity = (
            self._tracking_similarity_steps[slots] == self._steps[slots]
        ) & (self._steps[slots] > 0)
        scored = done & complete_similarity
        if scored.any():
            scored_trajectories = self._trajectory[slots][scored]
            available_steps = torch.minimum(
                self._frame_counts[scored_trajectories]
                - 1
                - self._start[slots][scored],
                torch.full_like(self._steps[slots][scored], self.max_episode_steps),
            )
            episode_scores = (
                self._tracking_similarity_sum[slots][scored] / available_steps
            )
            self.sampler.update_scores(self._bucket[slots][scored], episode_scores)
        reference = self.reference_motion.read(
            self._trajectory[slots], self._frame[slots]
        )
        future = self._read_future(self._trajectory[slots], self._frame[slots])
        if robot_observations is None:
            final_observations = (None,) * count
        else:
            final_observations = tuple(
                observation if is_done else None
                for observation, is_done in zip(
                    robot_observations, done.tolist(), strict=True
                )
            )
        self._active[slots[done]] = False
        return EpisodeOutcome(
            self._trajectory[slots].clone(),
            self._start[slots].clone(),
            self._frame[slots].clone(),
            reference,
            future,
            terminated,
            truncated,
            completed,
            failure_masks,
            reference,
            final_observations,
        )

    def _slots(self, slot_ids: Sequence[int] | torch.Tensor) -> torch.Tensor:
        slots = torch.as_tensor(slot_ids, dtype=torch.long, device=self.device)
        if slots.ndim != 1 or slots.numel() == 0:
            raise ValueError("slot_ids must be a non-empty one-dimensional sequence")
        if (slots < 0).any() or (slots >= self.num_slots).any():
            raise IndexError("slot_id is outside the configured slot range")
        if torch.unique(slots).numel() != slots.numel():
            raise ValueError("slot_ids must be unique")
        return slots

    def _initial_robot_state(
        self, reference: ReferenceStateBatch
    ) -> RobotInitialization:
        """Create a reset command separately from the immutable reference target."""
        root_indices = reference.root_body_index
        rows = torch.arange(len(reference.frame_index), device=self.device)
        state = RobotInitialization(
            reference.body_pos_w[rows, root_indices].clone(),
            reference.body_quat_w[rows, root_indices].clone(),
            reference.joint_pos.clone(),
            reference.joint_vel.clone(),
            reference.body_lin_vel_w[rows, root_indices].clone(),
            reference.body_ang_vel_w[rows, root_indices].clone(),
        )
        perturbation = self.reset_perturbation
        if not perturbation.enabled:
            return state
        for row in range(len(reference.frame_index)):
            state.root_pos_w[row] += self._uniform(perturbation.root_position_half_m)
            rotation_vector = self._uniform(perturbation.root_rotation_half_rad)
            state.root_quat_w[row] = _multiply_quaternions(
                _rotation_vector_quaternion(rotation_vector), state.root_quat_w[row]
            )
            state.root_lin_vel_w[row] += self._uniform(
                perturbation.root_linear_velocity_half_m_s
            )
            state.root_ang_vel_w[row] += self._uniform(
                perturbation.root_angular_velocity_half_rad_s
            )
            if perturbation.joint_position_half_rad:
                state.joint_pos[row] += self._uniform(
                    (perturbation.joint_position_half_rad,) * state.joint_pos.shape[-1]
                )
        return state

    def _uniform(self, half_widths: Sequence[float]) -> torch.Tensor:
        half = torch.tensor(half_widths, dtype=torch.float32, device=self.device)
        return (
            2.0 * torch.rand(half.shape, generator=self._generator, device=self.device)
            - 1.0
        ) * half

    def _read_future(
        self, trajectory_indices: torch.Tensor, frame_indices: torch.Tensor
    ) -> ReferenceStateBatch:
        return self.reference_motion.read_future(
            trajectory_indices,
            frame_indices,
            frame_count=self.future_frames,
        )


def _rotation_vector_quaternion(rotation_vector: torch.Tensor) -> torch.Tensor:
    """Convert an axis-angle vector to an `wxyz` quaternion."""
    angle = torch.linalg.vector_norm(rotation_vector)
    scale = torch.where(
        angle > 1e-8,
        torch.sin(angle / 2.0) / angle,
        torch.tensor(0.5, dtype=rotation_vector.dtype, device=rotation_vector.device),
    )
    return torch.cat((torch.cos(angle / 2.0).reshape(1), rotation_vector * scale))


def _multiply_quaternions(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Multiply `wxyz` quaternions in world-frame left-multiplication order."""
    lw, lx, ly, lz = left.unbind()
    rw, rx, ry, rz = right.unbind()
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        )
    )
