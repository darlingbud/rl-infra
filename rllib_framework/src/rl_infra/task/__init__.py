"""Backend-independent task computation."""

from rl_infra.task.mimic import (
    MimicTask,
    MimicTaskConfig,
    MimicTaskInputs,
    ReferenceState,
    RobotState,
    TaskResult,
)

__all__ = [
    "MimicTask",
    "MimicTaskConfig",
    "MimicTaskInputs",
    "ReferenceState",
    "RobotState",
    "TaskResult",
]
