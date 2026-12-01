"""Shared reference-tracking calculations over named robot states."""
from dataclasses import dataclass
from typing import Mapping

from rl_infra.environment.robot.state import RobotState
from rl_infra.learning.reward.tracking import TrackingState


OBSERVATION_NOISE_UNITS = {
    "torso_ang_vel_b": "rad/s",
    "torso_gravity_b": "unit-g",
    "joint_pos": "rad",
    "joint_vel": "rad/s",
}
OBSERVATION_NOISE_ORDER = tuple(OBSERVATION_NOISE_UNITS)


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
                 base_index, keybody_indices, contact_indices,
                 randomization_config=None):
        self.task_config = task_config
        self.termination_config = termination_config
        self.termination_kind = termination_kind
        self.base_index = base_index
        self.keybody_indices = tuple(keybody_indices)
        self.contact_indices = tuple(contact_indices)
        self.randomization_config = randomization_config

    def actor_observations(self, fields, *, strength=1.0, samples=None):
        """Apply the shared zero-mean Gaussian policy-input noise contract.

        Standard deviations use the physical units of their named field:
        angular velocity in rad/s, gravity direction in unit-g, joint position
        in rad, and joint velocity in rad/s. ``samples`` are explicit standard
        normal variates keyed by field, which makes backend parity observable.
        """
        config = self.randomization_config
        if config is None or not getattr(config, "enabled", False):
            return fields
        noise = getattr(config, "observation_noise", None)
        if noise is None or not getattr(noise, "enabled", False):
            return fields
        if getattr(noise, "distribution", None) != "gaussian" or not getattr(
            noise, "actor_only", False
        ):
            raise ValueError("Observation noise must be actor-only Gaussian")
        import torch

        standard_deviations = dict(noise.std)
        if set(standard_deviations) != set(OBSERVATION_NOISE_UNITS):
            raise ValueError(
                "Observation noise requires exactly the declared proprioceptive fields"
            )
        if samples is not None:
            unexpected = set(samples) - set(standard_deviations)
            missing = {
                name for name, std in standard_deviations.items()
                if std > 0 and name not in samples
            }
            if unexpected or missing:
                raise ValueError(
                    "Explicit observation-noise samples differ from configured fields: "
                    f"missing={sorted(missing)!r}, unexpected={sorted(unexpected)!r}"
                )

        result = None
        for name, std in standard_deviations.items():
            if std == 0:
                continue
            if name not in fields:
                raise ValueError(f"Actor observation noise field is missing: {name}")
            value = fields[name]
            epsilon = torch.randn_like(value) if samples is None else samples[name]
            if epsilon.shape != value.shape:
                raise ValueError(f"Actor observation-noise sample shape mismatch: {name}")
            scale = torch.as_tensor(strength, device=value.device, dtype=value.dtype)
            while scale.ndim < value.ndim:
                scale = scale.unsqueeze(-1)
            if result is None:
                result = dict(fields)
            result[name] = value + epsilon.to(device=value.device, dtype=value.dtype) * (
                std * scale
            )
        return fields if result is None else result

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
