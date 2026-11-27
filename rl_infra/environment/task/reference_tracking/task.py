"""Shared reference-tracking calculations over named robot states."""
from dataclasses import dataclass
from typing import Mapping

from rl_infra.environment.robot.state import RobotState
from rl_infra.learning.reward.tracking import TrackingState


@dataclass(frozen=True)
class TaskEvaluation:
    current: TrackingState
    reference: TrackingState
    failure_reasons: Mapping[str, object]
    errors: Mapping[str, object]
    foot_error: object

    @property
    def failed(self):
        import torch
        return torch.stack(list(self.failure_reasons.values())).any(0)


class ReferenceTrackingTask:
    """Engine-independent tracking state, reward-input and termination seam.

    Backend adapters provide named state, sampled reference fields and
    keybody kinematics. Both physical collection and model prediction call this
    same evaluator before their reward/termination calculations.
    """

    def __init__(self, task_config, termination_config, *, termination_kind,
                 base_index, keybody_indices, contact_indices):
        self.task_config = task_config
        self.termination_config = termination_config
        self.termination_kind = termination_kind
        self.base_index = base_index
        self.keybody_indices = tuple(keybody_indices)
        self.contact_indices = tuple(contact_indices)

    def evaluate(self, state: RobotState, reference, keybody_position_w,
                 keybody_orientation_wxyz, base_contact_force_w):
        required = (
            "body_pos_w", "body_quat_w", "body_ang_vel_w", "body_lin_vel_w",
            "joint_pos", "joint_vel", "contact_state",
        )
        missing = [name for name in required if name not in reference]
        if missing:
            raise ValueError(f"Reference state is missing fields: {', '.join(missing)}")

        base, keybodies, contacts = self.base_index, self.keybody_indices, self.contact_indices
        current = TrackingState(
            state.root_position_w,
            state.root_orientation_wxyz,
            state.root_angular_velocity_w,
            state.root_linear_velocity_w,
            state.joint_position,
            keybody_position_w,
            keybody_orientation_wxyz,
            state.joint_velocity,
        )
        target = TrackingState(
            reference["body_pos_w"][:, base],
            reference["body_quat_w"][:, base],
            reference["body_ang_vel_w"][:, base],
            reference["body_lin_vel_w"][:, base],
            reference["joint_pos"],
            reference["body_pos_w"][:, keybodies],
            reference["body_quat_w"][:, keybodies],
            reference["joint_vel"],
            reference["contact_state"][:, contacts],
        )
        reasons, errors, foot_error = self.termination(
            current, target, base_contact_force_w)
        return TaskEvaluation(current, target, reasons, errors, foot_error)

    def observations(self, state: RobotState, reference, last_action,
                     keybody_position_w, keybody_linear_velocity_w,
                     base_contact_force_w, keybody_contact_force_w,
                     tracking_rewards, task_phase, context):
        """Build named policy/critic fields for physical and predicted states."""
        import torch
        from rl_infra.environment.robot.quaternion import conjugate, rotate
        from rl_infra.learning.observation.assembler import (
            relative_rotation_6d, tracking_offsets,
        )

        position = state.root_position_w
        orientation = state.root_orientation_wxyz
        inverse = conjugate(orientation)
        body_inverse = inverse[:, None].expand(-1, keybody_position_w.shape[1], -1)
        gravity = torch.zeros_like(position)
        gravity[:, 2] = -1
        reference_position = reference['reference_base_pos_w']
        reference_orientation = reference['reference_base_quat_w']
        fields = {
            'torso_ang_vel_b': rotate(inverse, state.root_angular_velocity_w),
            'torso_gravity_b': rotate(inverse, gravity),
            'joint_pos': state.joint_position,
            'joint_vel': state.joint_velocity,
            'last_action': last_action,
            'base_lin_vel': rotate(inverse, state.root_linear_velocity_w),
            'base_height': position[:, 2:3],
            'base_contact_force_b': rotate(inverse, base_contact_force_w),
            'keybody_contact_forces_b': rotate(
                body_inverse, keybody_contact_force_w).flatten(1),
            'keybody_positions_b': rotate(
                body_inverse, keybody_position_w-position[:, None]).flatten(1),
            # This is absolute world velocity expressed in the base frame.
            'keybody_linear_velocities_b': rotate(
                body_inverse, keybody_linear_velocity_w).flatten(1),
            'tracking_rewards': tracking_rewards,
            'task_phase': task_phase,
        }
        fields.update(reference)
        fields.update(tracking_offsets(
            position, orientation, reference_position, reference_orientation))
        fields['reference_rotation_error_6d'] = relative_rotation_6d(
            orientation, reference_orientation)
        fields.update(context)
        return fields

    def termination(self, current, reference, base_contact_force_w):
        """Evaluate configured failure guards for any named-state producer."""
        if self.termination_kind == "height_tilt_v1":
            from rl_infra.environment.task.motion_tracking import tracking_geometry
            from rl_infra.environment.task.termination import failure_reasons
            errors, foot_error = tracking_geometry(
                current.base_pos_w, reference.base_pos_w,
                current.base_quat_w, reference.base_quat_w,
                current.keybody_pos_w, reference.keybody_pos_w,
            )
            return (failure_reasons(current, reference, self.termination_config),
                    errors, foot_error)

        from rl_infra.environment.task.motion_tracking import evaluate_termination
        return evaluate_termination(
            current.base_pos_w, reference.base_pos_w,
            current.base_quat_w, reference.base_quat_w,
            current.keybody_pos_w, reference.keybody_pos_w,
            base_contact_force_w[:, None], current.base_lin_vel_w,
            self.task_config,
        )
