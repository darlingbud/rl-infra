"""Backend-independent, named robot state used by task and learning code."""
from dataclasses import dataclass, fields

import torch


@dataclass(frozen=True)
class RobotState:
    """Go2 reference-tracking state in environment-local world coordinates.

    Quaternions are scalar-first (w, x, y, z), positions are metres, angles are
    radians, and joint values use the configured policy joint order.
    ``joint_torque`` carries the reward torque semantic selected by the input
    contract (nominal PD demand or applied actuator torque). Contact forces are
    world-frame Newtons. The flattened representation is retained for
    world-model/checkpoint compatibility; task code should use these names.
    """

    root_position_w: torch.Tensor
    root_orientation_wxyz: torch.Tensor
    root_linear_velocity_w: torch.Tensor
    root_angular_velocity_w: torch.Tensor
    joint_position: torch.Tensor
    joint_velocity: torch.Tensor
    joint_acceleration: torch.Tensor
    joint_torque: torch.Tensor
    base_contact_force_w: torch.Tensor
    foot_contact_force_w: torch.Tensor

    @classmethod
    def from_tensor(cls, value: torch.Tensor, joint_count: int) -> "RobotState":
        if type(joint_count) is not int or joint_count <= 0:
            raise ValueError("Robot state requires a positive joint count")
        if value.ndim < 1:
            raise ValueError("Robot state tensor must have a feature dimension")
        widths = (3, 4, 3, 3, joint_count, joint_count, joint_count,
                  joint_count, 3, 12)
        expected = sum(widths)
        if value.shape[-1] != expected:
            raise ValueError(
                f"Robot state has {value.shape[-1]} features; expected {expected}"
            )
        return cls(*value.split(widths, dim=-1))

    def to_tensor(self) -> torch.Tensor:
        values = tuple(getattr(self, field.name) for field in fields(self))
        if not values or any(value.ndim < 1 for value in values):
            raise ValueError("Named robot-state fields must have a feature dimension")
        if any(value.shape[:-1] != values[0].shape[:-1] for value in values):
            raise ValueError("Named robot-state fields must have matching batch dimensions")
        if any(value.device != values[0].device or value.dtype != values[0].dtype
               for value in values):
            raise ValueError("Named robot-state fields must share device and dtype")
        return torch.cat(values, dim=-1)

    @property
    def joint_count(self) -> int:
        return self.joint_position.shape[-1]

    @classmethod
    def field_widths(cls, joint_count: int) -> dict[str, int]:
        if type(joint_count) is not int or joint_count <= 0:
            raise ValueError("Robot state requires a positive joint count")
        return {
            "root_position_w": 3,
            "root_orientation_wxyz": 4,
            "root_linear_velocity_w": 3,
            "root_angular_velocity_w": 3,
            "joint_position": joint_count,
            "joint_velocity": joint_count,
            "joint_acceleration": joint_count,
            "joint_torque": joint_count,
            "base_contact_force_w": 3,
            "foot_contact_force_w": 12,
        }
