"""Device-resident batched queries over immutable reference trajectories."""

from dataclasses import dataclass

import torch

from rl_infra.motion.trajectory import MotionLibrary


@dataclass(frozen=True)
class ReferenceStateBatch:
    """Reference motion data for a batch of trajectory/frame indices."""

    root_body_index: torch.Tensor
    frame_index: torch.Tensor
    timestamp: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    body_pos_w: torch.Tensor
    body_quat_w: torch.Tensor
    body_lin_vel_w: torch.Tensor
    body_ang_vel_w: torch.Tensor


class ReferenceMotion:
    """Read reference frames and padded future windows without episode state."""

    def __init__(
        self, motions: MotionLibrary, *, device: str | torch.device = "cpu"
    ) -> None:
        self.device = torch.device(device)
        self._states = [
            {
                name: torch.tensor(
                    getattr(trajectory, name), dtype=torch.float32, device=self.device
                )
                for name in (
                    "joint_pos",
                    "joint_vel",
                    "body_pos_w",
                    "body_quat_w",
                    "body_lin_vel_w",
                    "body_ang_vel_w",
                )
            }
            | {
                "timestamps": torch.tensor(
                    trajectory.timestamps, dtype=torch.float64, device=self.device
                )
            }
            for trajectory in motions
        ]
        self._frame_counts = torch.tensor(
            [motion.frame_count for motion in motions],
            dtype=torch.long,
            device=self.device,
        )
        self._root_indices = torch.tensor(
            [motion.root_body_index for motion in motions],
            dtype=torch.long,
            device=self.device,
        )

    def read(
        self, trajectory_indices: torch.Tensor, frame_indices: torch.Tensor
    ) -> ReferenceStateBatch:
        """Gather arbitrary valid frames; order and repetition are preserved."""
        trajectories, frames = self._indices(trajectory_indices, frame_indices)
        self._validate_indices(trajectories, frames)
        return self.read_trusted(trajectories, frames)

    def read_trusted(
        self, trajectories: torch.Tensor, frames: torch.Tensor
    ) -> ReferenceStateBatch:
        """Gather a batch whose shape, device, dtype and index range are trusted.

        Internal batch interface: `trajectories` and `frames` must be matching,
        non-empty 1-D `torch.long` tensors on `self.device`; every trajectory
        index must address this library and every frame must address its selected
        trajectory. No checks are performed, so callers must uphold these
        invariants before calling.
        """
        count = len(trajectories)
        result: dict[str, torch.Tensor] = {}
        for field in (
            "joint_pos",
            "joint_vel",
            "body_pos_w",
            "body_quat_w",
            "body_lin_vel_w",
            "body_ang_vel_w",
        ):
            result[field] = torch.empty(
                (count,) + tuple(self._states[0][field].shape[1:]),
                dtype=torch.float32,
                device=self.device,
            )
        timestamp = torch.empty(count, dtype=torch.float64, device=self.device)
        if len(self._states) == 1:
            state = self._states[0]
            for field in result:
                result[field] = state[field][frames]
            timestamp = state["timestamps"][frames]
        else:
            result = {field: torch.zeros_like(value) for field, value in result.items()}
            timestamp = torch.zeros_like(timestamp)
            for trajectory_index, state in enumerate(self._states):
                selected = trajectories == trajectory_index
                for field, value in result.items():
                    candidate = state[field][
                        frames.clamp_max(state[field].shape[0] - 1)
                    ]
                    mask = selected.reshape((count,) + (1,) * (candidate.ndim - 1))
                    result[field] = torch.where(mask, candidate, value)
                candidate_timestamp = state["timestamps"][
                    frames.clamp_max(state["timestamps"].shape[0] - 1)
                ]
                timestamp = torch.where(selected, candidate_timestamp, timestamp)
        return ReferenceStateBatch(
            self._root_indices[trajectories].clone(),
            frames.clone(),
            timestamp,
            result["joint_pos"],
            result["joint_vel"],
            result["body_pos_w"],
            result["body_quat_w"],
            result["body_lin_vel_w"],
            result["body_ang_vel_w"],
        )

    def read_future(
        self,
        trajectory_indices: torch.Tensor,
        frame_indices: torch.Tensor,
        *,
        frame_count: int,
    ) -> ReferenceStateBatch:
        """Gather a fixed forward window, repeating each trajectory's last frame."""
        trajectories, frames = self._indices(trajectory_indices, frame_indices)
        if isinstance(frame_count, bool) or not isinstance(frame_count, int):
            raise ValueError("frame_count must be a nonnegative integer")
        if frame_count < 0:
            raise ValueError("frame_count must be a nonnegative integer")
        self._validate_indices(trajectories, frames)
        return self.read_future_trusted(trajectories, frames, frame_count=frame_count)

    def read_future_trusted(
        self,
        trajectories: torch.Tensor,
        frames: torch.Tensor,
        *,
        frame_count: int,
    ) -> ReferenceStateBatch:
        """Gather futures for trusted device indices without value validation.

        Internal batch interface: indices must satisfy `read_trusted`'s matching
        1-D long/device/range requirements and `frame_count` must be a nonnegative
        integer. Callers must preserve these invariants.
        """
        if frame_count == 0:
            empty_fields = {}
            for field in (
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            ):
                shape = self._states[0][field].shape[1:]
                empty_fields[field] = torch.empty(
                    (len(trajectories), 0, *shape),
                    dtype=torch.float32,
                    device=self.device,
                )
            return ReferenceStateBatch(
                self._root_indices[trajectories].clone(),
                torch.empty(
                    (len(trajectories), 0), dtype=torch.long, device=self.device
                ),
                torch.empty(
                    (len(trajectories), 0), dtype=torch.float64, device=self.device
                ),
                empty_fields["joint_pos"],
                empty_fields["joint_vel"],
                empty_fields["body_pos_w"],
                empty_fields["body_quat_w"],
                empty_fields["body_lin_vel_w"],
                empty_fields["body_ang_vel_w"],
            )

        offsets = torch.arange(1, frame_count + 1, device=self.device)
        window_frames = torch.minimum(
            frames[:, None] + offsets[None, :],
            self._frame_counts[trajectories, None] - 1,
        )
        window_trajectories = trajectories[:, None].expand_as(window_frames)
        flattened = self.read_trusted(
            window_trajectories.reshape(-1), window_frames.reshape(-1)
        )
        count = len(trajectories)

        def reshape(field: str) -> torch.Tensor:
            value = getattr(flattened, field)
            return value.reshape(count, frame_count, *value.shape[1:])

        return ReferenceStateBatch(
            self._root_indices[trajectories].clone(),
            window_frames,
            reshape("timestamp"),
            reshape("joint_pos"),
            reshape("joint_vel"),
            reshape("body_pos_w"),
            reshape("body_quat_w"),
            reshape("body_lin_vel_w"),
            reshape("body_ang_vel_w"),
        )

    def _validate_indices(
        self, trajectories: torch.Tensor, frames: torch.Tensor
    ) -> None:
        """Reject invalid public query indices before indexing trajectory storage."""
        if (trajectories < 0).any() or (trajectories >= len(self._states)).any():
            raise IndexError("trajectory index is outside the motion library")
        if (frames < 0).any() or (frames >= self._frame_counts[trajectories]).any():
            raise IndexError("frame index is outside the selected trajectory")

    def _indices(
        self, trajectory_indices: torch.Tensor, frame_indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        integer_dtypes = {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }
        trajectories = torch.as_tensor(trajectory_indices, device=self.device)
        frames = torch.as_tensor(frame_indices, device=self.device)
        if (
            trajectories.dtype not in integer_dtypes
            or frames.dtype not in integer_dtypes
        ):
            raise TypeError("trajectory and frame indices must be integers")
        trajectories = trajectories.to(torch.long)
        frames = frames.to(torch.long)
        if (
            trajectories.ndim != 1
            or frames.shape != trajectories.shape
            or trajectories.numel() == 0
        ):
            raise ValueError(
                "trajectory_indices and frame_indices must be matching non-empty 1-D"
            )
        return trajectories, frames
