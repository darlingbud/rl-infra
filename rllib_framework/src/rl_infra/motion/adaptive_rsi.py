"""Independent adaptive reference-start sampling and course persistence."""

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch

from rl_infra.motion.trajectory import MotionLibrary


@dataclass(frozen=True)
class StartSamples:
    """Trajectory, frame and unified-bucket indices sampled for each episode."""

    trajectory_index: torch.Tensor
    frame_index: torch.Tensor
    bucket_index: torch.Tensor


class AdaptiveRSISampler:
    """Sample valid trajectory starts and update their shared bucket difficulty."""

    def __init__(
        self,
        motions: MotionLibrary,
        *,
        mode: str = "adaptive",
        bin_frames: int = 5,
        ema_alpha: float = 0.005,
        base_temperature: float = 1.0,
        uniform_mix: float = 0.15,
        seed: int | None = None,
        device: str | torch.device = "cpu",
    ):
        if mode not in {"adaptive", "uniform"}:
            raise ValueError("mode must be 'adaptive' or 'uniform'")
        if (
            isinstance(bin_frames, bool)
            or not isinstance(bin_frames, int)
            or bin_frames < 1
        ):
            raise ValueError("bin_frames must be a positive integer")
        if (
            not math.isfinite(ema_alpha)
            or isinstance(ema_alpha, bool)
            or not 0 < ema_alpha <= 1
        ):
            raise ValueError("ema_alpha must be in (0, 1]")
        if (
            not math.isfinite(base_temperature)
            or isinstance(base_temperature, bool)
            or base_temperature <= 0
        ):
            raise ValueError("base_temperature must be positive and finite")
        if (
            not math.isfinite(uniform_mix)
            or isinstance(uniform_mix, bool)
            or not 0 <= uniform_mix <= 1
        ):
            raise ValueError("uniform_mix must be in [0, 1]")

        self.mode = mode
        self.bin_frames = bin_frames
        self.ema_alpha = float(ema_alpha)
        self.base_temperature = float(base_temperature)
        self.uniform_mix = float(uniform_mix)
        self.device = torch.device(device)
        self._buckets: list[tuple[int, torch.Tensor]] = []
        for trajectory_index, trajectory in enumerate(motions):
            valid_frame_count = trajectory.frame_count - 1
            for start in range(0, valid_frame_count, bin_frames):
                frames = torch.arange(
                    start,
                    min(start + bin_frames, valid_frame_count),
                    dtype=torch.long,
                    device=self.device,
                )
                self._buckets.append((trajectory_index, frames))
        if not self._buckets:
            raise ValueError("motion library must provide at least one valid start")
        self._bucket_trajectories = torch.tensor(
            [index for index, _ in self._buckets], dtype=torch.long, device=self.device
        )
        self._bucket_starts = torch.stack([frames[0] for _, frames in self._buckets])
        self._bucket_sizes = torch.tensor(
            [len(frames) for _, frames in self._buckets],
            dtype=torch.long,
            device=self.device,
        )
        self._trajectory_fingerprint = _motion_fingerprint(motions)
        self._difficulties = torch.zeros(
            len(self._buckets), dtype=torch.float64, device=self.device
        )
        self._generator = torch.Generator(device=self.device)
        if seed is not None:
            self._generator.manual_seed(seed)

    @property
    def bucket_count(self) -> int:
        """Number of non-empty, trajectory-local start buckets."""
        return len(self._buckets)

    @property
    def difficulties(self) -> torch.Tensor:
        """Return a copy of the current per-bucket difficulty estimates."""
        return self._difficulties.clone()

    @property
    def temperature(self) -> float:
        """Return the legacy-converted softmax temperature."""
        return self.base_temperature / math.log1p(self.bucket_count)

    def bucket_probabilities(self) -> torch.Tensor:
        """Return the current categorical probability for every unified bucket."""
        if self.mode == "uniform":
            adaptive = torch.full_like(self._difficulties, 1.0 / self.bucket_count)
        else:
            adaptive = torch.softmax(self._difficulties / self.temperature, dim=0)
        return (
            1.0 - self.uniform_mix
        ) * adaptive + self.uniform_mix / self.bucket_count

    def sample_starts(self, count: int) -> StartSamples:
        """Draw buckets by their configured probabilities, then valid frames."""
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")
        bucket_indices = torch.multinomial(
            self.bucket_probabilities(),
            count,
            replacement=True,
            generator=self._generator,
        )
        trajectory_indices = self._bucket_trajectories[bucket_indices]
        offsets = (
            torch.rand(count, generator=self._generator, device=self.device)
            * self._bucket_sizes[bucket_indices]
        ).long()
        frame_indices = self._bucket_starts[bucket_indices] + offsets
        return StartSamples(trajectory_indices, frame_indices, bucket_indices)

    def update_scores(
        self, bucket_indices: torch.Tensor, episode_scores: torch.Tensor
    ) -> None:
        """Apply one score batch, averaging same-bucket episodes before EMA."""
        buckets = torch.as_tensor(bucket_indices, dtype=torch.long, device=self.device)
        scores = torch.as_tensor(
            episode_scores, dtype=torch.float64, device=self.device
        )
        if buckets.ndim != 1 or scores.shape != buckets.shape or buckets.numel() == 0:
            raise ValueError("bucket_indices and episode_scores must be non-empty 1-D")
        if (buckets < 0).any() or (buckets >= self.bucket_count).any():
            raise ValueError("bucket_indices contain an unknown bucket")
        if not torch.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
            raise ValueError("episode_scores must be finite values in [0, 1]")
        self._scatter_update_scores(
            buckets, scores, torch.ones_like(scores, dtype=torch.bool)
        )

    def update_scores_masked_trusted(
        self,
        bucket_indices: torch.Tensor,
        episode_scores: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        """Update fixed-shape batch scores using trusted device-side metadata.

        Internal batch interface: all three tensors must be matching, non-empty
        1-D tensors on `self.device`; bucket indices must be `torch.long` and in
        `[0, bucket_count)`, scores floating-point with finite values in `[0, 1]`
        wherever `mask` is true, and `mask` must be boolean. Masked-out scores
        may contain non-finite padding. No checks are performed; callers uphold
        these invariants.
        """
        self._scatter_update_scores(
            bucket_indices, episode_scores.to(dtype=torch.float64), mask
        )

    def _scatter_update_scores(
        self,
        buckets: torch.Tensor,
        scores: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        active_scores = torch.where(mask, scores, torch.zeros_like(scores))
        weights = mask.to(dtype=torch.float64)
        sums = torch.zeros_like(self._difficulties).scatter_add_(
            0, buckets, active_scores
        )
        visits = torch.zeros_like(self._difficulties).scatter_add_(0, buckets, weights)
        updated = (1 - self.ema_alpha) * self._difficulties + self.ema_alpha * (
            1 - sums / visits.clamp_min(1)
        )
        self._difficulties.copy_(torch.where(visits > 0, updated, self._difficulties))

    def state_dict(self) -> dict[str, object]:
        """Return independent course and random state with compatibility metadata."""
        return {
            "version": 1,
            "trajectory_fingerprint": self._trajectory_fingerprint,
            "bin_frames": self.bin_frames,
            "difficulties": self._difficulties.clone(),
            "rng_state": self._generator.get_state().clone(),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore course state only for the same ordered motions and binning."""
        if not isinstance(state, Mapping):
            raise TypeError("sampler state must be a mapping")
        if state.get("version") != 1:
            raise ValueError("unsupported RSI state version")
        if state.get("trajectory_fingerprint") != self._trajectory_fingerprint:
            raise ValueError("RSI state trajectories or their order do not match")
        if state.get("bin_frames") != self.bin_frames:
            raise ValueError("RSI state bin_frames does not match")
        rng_state = state.get("rng_state")
        try:
            difficulties = torch.as_tensor(
                state.get("difficulties"), dtype=torch.float64, device=self.device
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("RSI state difficulties are malformed") from exc
        if (
            difficulties.shape != self._difficulties.shape
            or not torch.isfinite(difficulties).all()
            or (difficulties < 0).any()
            or (difficulties > 1).any()
        ):
            raise ValueError("RSI state difficulties are malformed")
        if not isinstance(rng_state, torch.Tensor) or rng_state.ndim != 1:
            raise ValueError("RSI state random generator state is malformed")
        generator = torch.Generator(device=self.device)
        try:
            generator.set_state(rng_state.detach().cpu())
        except RuntimeError as exc:
            raise ValueError(
                "RSI state random generator state is incompatible"
            ) from exc
        self._difficulties.copy_(difficulties)
        self._generator = generator


def _motion_fingerprint(motions: MotionLibrary) -> str:
    """Hash ordered trajectory data, including optional trajectory content."""
    digest = hashlib.sha256()
    fields = (
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
        "timestamps",
        "contact_state",
    )
    for trajectory in motions:
        for name, value in (
            ("joint_names", trajectory.joint_names),
            ("body_names", trajectory.body_names),
            ("root_body_name", trajectory.root_body_name),
            ("contact_names", trajectory.contact_names),
        ):
            digest.update(name.encode("utf-8") + b"\0")
            digest.update(repr(value).encode("utf-8") + b"\0")
        for name in fields:
            digest.update(name.encode("utf-8") + b"\0")
            value = getattr(trajectory, name)
            if value is None:
                digest.update(b"none\0")
                continue
            array = np.ascontiguousarray(value)
            digest.update(array.dtype.str.encode("ascii") + b"\0")
            digest.update(repr(array.shape).encode("ascii") + b"\0")
            digest.update(array.tobytes())
    return digest.hexdigest()
