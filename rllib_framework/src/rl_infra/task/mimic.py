"""Shared Mimic reference-tracking reward and termination computation."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

from rl_infra.metrics._quaternion import orientation_error_squared
from rl_infra.metrics.mimic_tracking import (
    TRACKING_ERROR_NAMES,
    TrackingState,
    errors as compute_tracking_errors,
)

DIAGNOSTIC_COLLECTIONS = frozenset(
    {
        "tracking_completion",
        "contributions",
        "penalty_raw",
        "soft_limit_fraction",
        "failure_free",
        "tracking_errors",
    }
)
DEFAULT_DIAGNOSTIC_COLLECTION = (
    "tracking_completion",
    "contributions",
    "penalty_raw",
    "soft_limit_fraction",
    "failure_free",
    "tracking_errors",
)
DEFAULT_TRACKING_ERROR_NAMES = TRACKING_ERROR_NAMES
TRACKING_ERROR_SCALES = {
    "base_position": "error_scale_m",
    "base_orientation": "error_scale_rad",
    "base_angular_velocity": "error_scale_rad_s",
    "base_linear_velocity": "error_scale_m_s",
    "joint_position": "error_scale_rad",
    "joint_velocity": "error_scale_rad_s",
    "keybody_position": "error_scale_m",
}
PENALTY_PARAMETERS = {
    "action_smoothness": set(),
    "joint_acceleration": set(),
    "raw_action_limits": {"threshold"},
    "joint_torque_limit": {"source", "soft_limit_factor"},
    "joint_position_limit": {"source"},
    "feet_slip": {"speed_scale", "contact_force_threshold_n"},
    "feet_contact_force": {"max_force_n"},
}


@dataclass(frozen=True)
class RobotState:
    """Physical robot state; reference data must not be passed in its place."""

    base_pos_w: torch.Tensor
    base_quat_w: torch.Tensor
    base_lin_vel_w: torch.Tensor
    joint_pos: torch.Tensor
    keybody_pos_w: torch.Tensor
    base_contact_force_w: torch.Tensor
    base_ang_vel_w: torch.Tensor | None = None
    joint_vel: torch.Tensor | None = None
    keybody_lin_vel_w: torch.Tensor | None = None
    foot_contact_force_w: torch.Tensor | None = None


@dataclass(frozen=True)
class ReferenceState:
    """Target state sampled from the active reference trajectory."""

    base_pos_w: torch.Tensor
    base_quat_w: torch.Tensor
    joint_pos: torch.Tensor
    keybody_pos_w: torch.Tensor
    base_lin_vel_w: torch.Tensor | None = None
    base_ang_vel_w: torch.Tensor | None = None
    joint_vel: torch.Tensor | None = None


@dataclass(frozen=True)
class MimicTaskInputs:
    """Control and physical quantities needed by enabled Mimic rewards."""

    raw_action: torch.Tensor | None = None
    previous_raw_action: torch.Tensor | None = None
    joint_acceleration: torch.Tensor | None = None
    nominal_pd_demand: torch.Tensor | None = None
    rated_effort: torch.Tensor | None = None
    joint_position_lower: torch.Tensor | None = None
    joint_position_upper: torch.Tensor | None = None


@dataclass(frozen=True)
class MimicTaskConfig:
    """Resolved reward and failure settings for the shared task evaluator."""

    control_dt_s: float
    tracking_weights: dict[str, float] = field(default_factory=dict)
    tracking_scales: dict[str, float] = field(default_factory=dict)
    penalty_weights: dict[str, float] = field(default_factory=dict)
    survival_weight: float = 1.0
    term_parameters: dict[str, dict[str, float]] = field(default_factory=dict)
    failure_thresholds: dict[str, float] = field(default_factory=dict)
    torque_soft_limit_factor: float = 0.9
    diagnostic_collection: tuple[str, ...] = DEFAULT_DIAGNOSTIC_COLLECTION
    tracking_error_names: tuple[str, ...] = DEFAULT_TRACKING_ERROR_NAMES

    @classmethod
    def baseline(cls) -> "MimicTaskConfig":
        """Return the version-pinned enabled subset of the old Mimic recipe."""
        return cls(
            control_dt_s=0.02,
            tracking_weights={
                "base_position": 3.0,
                "base_orientation": 3.0,
                "joint_position": 1.5,
                "keybody_position": 3.0,
            },
            tracking_scales={
                "base_position": 0.10,
                "base_orientation": 0.20,
                "joint_position": 0.20,
                "keybody_position": 0.02,
            },
            penalty_weights={
                "action_smoothness": 0.3,
                "joint_acceleration": 0.00001,
                "joint_torque_limit": 0.1,
                "joint_position_limit": 1.0,
            },
            survival_weight=1.0,
            term_parameters={},
            failure_thresholds={
                "base_contact": 1.0,
                "base_height": 0.25,
                "base_horizontal": 0.5,
                "base_orientation": 1.0,
                "base_orientation_tracking": 0.8,
                "foot_position": 0.08,
                "base_speed": 5.0,
            },
            torque_soft_limit_factor=0.9,
            diagnostic_collection=DEFAULT_DIAGNOSTIC_COLLECTION,
            tracking_error_names=DEFAULT_TRACKING_ERROR_NAMES,
        )

    @classmethod
    def from_mapping(cls, source: Mapping) -> "MimicTaskConfig":
        """Build settings from the project's explicit baseline configuration."""
        reward = source["reward"]
        expected_reward_fields = {"control_dt_s", "tracking", "penalties", "survival"}
        reward_fields = set(reward)
        missing_reward_fields = expected_reward_fields - reward_fields
        if missing_reward_fields:
            raise ValueError(
                "reward is missing required fields: "
                + ", ".join(sorted(missing_reward_fields))
            )
        unsupported_reward_fields = reward_fields - expected_reward_fields
        if unsupported_reward_fields:
            raise ValueError(
                "reward contains unsupported fields: "
                + ", ".join(sorted(unsupported_reward_fields))
            )
        tracking_weights: dict[str, float] = {}
        tracking_scales: dict[str, float] = {}
        penalty_weights: dict[str, float] = {}
        term_parameters = {}
        torque_soft_limit_factor = 0.9
        for name, term in reward["tracking"].items():
            if name not in TRACKING_ERROR_SCALES:
                raise ValueError(f"unsupported tracking term {name}")
            scale_field = TRACKING_ERROR_SCALES[name]
            cls._validate_term_fields(name, term, {"weight", scale_field})
            tracking_weights[name] = cls._positive_float(
                term["weight"], f"{name} weight"
            )
            tracking_scales[name] = cls._positive_float(
                term[scale_field], f"{name} {scale_field}"
            )
        for name, term in reward["penalties"].items():
            if name not in PENALTY_PARAMETERS:
                raise ValueError(f"unsupported penalty term {name}")
            cls._validate_term_fields(name, term, {"weight"} | PENALTY_PARAMETERS[name])
            penalty_weights[name] = cls._positive_float(
                term["weight"], f"{name} weight"
            )
            if name == "joint_torque_limit":
                if term["source"] != "nominal_pd_demand":
                    raise ValueError(
                        "joint_torque_limit requires nominal_pd_demand, not "
                        "applied actuator torque"
                    )
                torque_soft_limit_factor = cls._positive_float(
                    term["soft_limit_factor"], "joint_torque_limit soft_limit_factor"
                )
            if (
                name == "joint_position_limit"
                and term["source"] != "actual_joint_position"
            ):
                raise ValueError(
                    "joint_position_limit requires measured joint position"
                )
            parameters = {
                key: cls._positive_float(value, f"{name} {key}")
                for key, value in term.items()
                if key != "weight" and key not in {"source", "soft_limit_factor"}
            }
            if parameters:
                term_parameters[name] = parameters
        survival = reward["survival"]
        cls._validate_term_fields("survival", survival, {"weight"})
        survival_weight = cls._positive_float(survival["weight"], "survival weight")
        termination = source["termination"]
        diagnostics = source.get("diagnostics", {})
        thresholds = {
            "base_contact": float(termination["base_contact_force_n"]),
            "base_height": float(termination["base_height_error_m"]),
            "base_horizontal": float(termination["base_horizontal_error_m"]),
            "base_orientation": float(termination["absolute_roll_pitch_rad"]),
            "base_orientation_tracking": float(
                termination["reference_orientation_error_rad"]
            ),
            "foot_position": float(termination["foot_position_error_m"]),
            "base_speed": float(termination["base_speed_m_s"]),
        }
        config = cls(
            control_dt_s=float(reward["control_dt_s"]),
            tracking_weights=tracking_weights,
            tracking_scales=tracking_scales,
            penalty_weights=penalty_weights,
            survival_weight=survival_weight,
            term_parameters=term_parameters,
            failure_thresholds=thresholds,
            torque_soft_limit_factor=torque_soft_limit_factor,
            diagnostic_collection=tuple(
                diagnostics.get("collect", DEFAULT_DIAGNOSTIC_COLLECTION)
            ),
            tracking_error_names=tuple(
                diagnostics.get("tracking_errors", DEFAULT_TRACKING_ERROR_NAMES)
            ),
        )
        config.validate()
        return config

    @staticmethod
    def _validate_term_fields(name: str, term: Mapping, expected: set[str]) -> None:
        """Reject legacy and pseudo-selection fields at the config boundary."""
        fields = set(term)
        missing = expected - fields
        if missing:
            raise ValueError(
                f"{name} is missing required fields: " + ", ".join(sorted(missing))
            )
        unsupported = fields - expected
        if unsupported:
            raise ValueError(
                f"{name} contains unsupported fields: " + ", ".join(sorted(unsupported))
            )

    @staticmethod
    def _positive_float(value: object, name: str) -> float:
        """Parse a finite positive scalar used as a reward weight or scale."""
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be positive and finite") from exc
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"{name} must be positive and finite")
        return number

    def validate(self) -> None:
        """Reject unsupported scales or an empty positive tracking objective."""
        if self.control_dt_s != 0.02:
            raise ValueError("Mimic baseline requires a 0.02 second control step")
        if not self.tracking_weights or any(
            not math.isfinite(weight) or weight <= 0
            for weight in self.tracking_weights.values()
        ):
            raise ValueError("at least one positive tracking term is required")
        if set(self.tracking_weights) != set(self.tracking_scales):
            raise ValueError("each enabled tracking term needs exactly one error scale")
        if any(
            not math.isfinite(scale) or scale <= 0
            for scale in self.tracking_scales.values()
        ):
            raise ValueError("tracking error scales must be positive and finite")
        if any(
            not math.isfinite(value) or value <= 0
            for value in self.penalty_weights.values()
        ):
            raise ValueError("penalty weights must be positive and finite")
        if not math.isfinite(self.survival_weight) or self.survival_weight <= 0:
            raise ValueError("survival weight must be positive and finite")
        if set(self.tracking_weights) - set(TRACKING_ERROR_SCALES):
            raise ValueError("configuration enables an unsupported tracking term")
        if set(self.penalty_weights) - set(PENALTY_PARAMETERS):
            raise ValueError("configuration enables an unsupported penalty term")
        if (
            len(set(self.diagnostic_collection)) != len(self.diagnostic_collection)
            or set(self.diagnostic_collection) - DIAGNOSTIC_COLLECTIONS
        ):
            raise ValueError(
                "diagnostic_collection contains an unsupported metric group"
            )
        if len(set(self.tracking_error_names)) != len(self.tracking_error_names) or set(
            self.tracking_error_names
        ) - set(TRACKING_ERROR_NAMES):
            raise ValueError(
                "tracking_error_names contains an unsupported tracking error"
            )
        if (
            not math.isfinite(self.torque_soft_limit_factor)
            or not 0 < self.torque_soft_limit_factor <= 1
        ):
            raise ValueError("torque soft limit factor must be in (0, 1]")
        required_failures = {
            "base_contact",
            "base_height",
            "base_horizontal",
            "base_orientation",
            "base_orientation_tracking",
            "foot_position",
            "base_speed",
        }
        if set(self.failure_thresholds) != required_failures or any(
            not math.isfinite(threshold) or threshold <= 0
            for threshold in self.failure_thresholds.values()
        ):
            raise ValueError(
                "all enabled failure thresholds must be positive and finite"
            )
        for name, required in PENALTY_PARAMETERS.items():
            required = required - {"source", "soft_limit_factor"}
            if (
                name in self.penalty_weights
                and set(self.term_parameters.get(name, {})) != required
            ):
                raise ValueError(f"{name} requires parameters: {sorted(required)}")
        if any(
            not math.isfinite(value) or value <= 0
            for parameters in self.term_parameters.values()
            for value in parameters.values()
        ):
            raise ValueError("reward parameters must be positive and finite")


@dataclass(frozen=True)
class TaskResult:
    """Per-transition reward, diagnostics and failure breakdown."""

    reward: torch.Tensor
    tracking_similarity: torch.Tensor
    tracking_terms: dict[str, torch.Tensor]
    raw_terms: dict[str, torch.Tensor]
    contributions: dict[str, torch.Tensor]
    failures: dict[str, torch.Tensor]
    diagnostics: dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def terminated(self) -> torch.Tensor:
        """Whether any early failure condition is true."""
        if not self.failures:
            return torch.zeros_like(self.reward, dtype=torch.bool)
        return torch.stack(list(self.failures.values()), dim=0).any(dim=0)


class MimicTask:
    """Evaluate the fixed legacy Mimic baseline against physical and reference state."""

    def __init__(self, config: MimicTaskConfig | None = None):
        self.config = config or MimicTaskConfig.baseline()
        self.config.validate()

    def evaluate(
        self, robot: RobotState, reference: ReferenceState, inputs: MimicTaskInputs
    ) -> TaskResult:
        """Compute weighted tracking reward for a batch of physical transitions."""
        self._validate_required_inputs(robot, reference, inputs)
        errors = self._tracking_errors(robot, reference)
        raw_tracking = {
            name: torch.exp(-(errors[name] / scale).square())
            for name, scale in self.config.tracking_scales.items()
        }
        weighted_tracking = {
            name: value * self.config.tracking_weights[name]
            for name, value in raw_tracking.items()
        }
        tracking_similarity = torch.stack(list(weighted_tracking.values()), dim=0).sum(
            0
        ) / sum(self.config.tracking_weights.values())
        failures = self._failure_reasons(robot, reference, inputs)
        terminated = torch.stack(list(failures.values()), dim=0).any(dim=0)
        raw_terms = dict(raw_tracking)
        raw_terms.update(self._regularizer_values(robot, inputs, terminated))
        finite_transition = ~failures["nonfinite"]
        tracking_similarity = torch.where(
            finite_transition,
            tracking_similarity,
            torch.zeros_like(tracking_similarity),
        )
        raw_terms = {
            name: torch.where(finite_transition, value, torch.zeros_like(value))
            for name, value in raw_terms.items()
        }
        contributions = {
            name: raw_terms[name] * weight * self.config.control_dt_s
            for name, weight in self.config.tracking_weights.items()
        }
        contributions.update(
            {
                name: -raw_terms[name] * weight * self.config.control_dt_s
                for name, weight in self.config.penalty_weights.items()
            }
        )
        contributions["survival"] = (
            raw_terms["survival"]
            * self.config.survival_weight
            * self.config.control_dt_s
        )
        reward = torch.stack(list(contributions.values()), dim=0).sum(0)
        reward = torch.where(finite_transition, reward, torch.zeros_like(reward))
        diagnostic_tracking_errors = {}
        if "tracking_errors" in self.config.diagnostic_collection:
            diagnostic_tracking_errors = compute_tracking_errors(
                _tracking_state(robot),
                _tracking_state(reference),
                self.config.tracking_error_names,
            )
            diagnostic_tracking_errors = {
                name: torch.where(finite_transition, value, torch.zeros_like(value))
                for name, value in diagnostic_tracking_errors.items()
            }
        diagnostics = self._diagnostic_values(
            diagnostic_tracking_errors,
            raw_tracking,
            tracking_similarity,
            raw_terms,
            contributions,
            failures,
            robot,
            inputs,
        )
        return TaskResult(
            reward,
            tracking_similarity,
            {name: raw_terms[name] for name in raw_tracking},
            raw_terms,
            contributions,
            failures,
            diagnostics,
        )

    def _diagnostic_values(
        self,
        tracking_errors: dict[str, torch.Tensor],
        tracking_terms: dict[str, torch.Tensor],
        tracking_similarity: torch.Tensor,
        raw_terms: dict[str, torch.Tensor],
        contributions: dict[str, torch.Tensor],
        failures: dict[str, torch.Tensor],
        robot: RobotState,
        inputs: MimicTaskInputs,
    ) -> dict[str, torch.Tensor]:
        """Return configured per-transition diagnostics without reducing the batch."""
        selected = set(self.config.diagnostic_collection)
        values = {}
        if "tracking_completion" in selected:
            values.update(
                {
                    f"tracking/{name}/completion": value
                    for name, value in tracking_terms.items()
                }
            )
            values["tracking/total/completion"] = tracking_similarity
        if "tracking_errors" in selected:
            values.update(
                {
                    f"tracking_error/{name}": value
                    for name, value in tracking_errors.items()
                }
            )
        if "contributions" in selected:
            values.update(
                {
                    f"reward/{name}/contribution": value
                    for name, value in contributions.items()
                }
            )
        if "penalty_raw" in selected:
            values.update(
                {
                    f"penalty/{name}/raw": raw_terms[name]
                    for name in self.config.penalty_weights
                    if name != "survival"
                }
            )
        if "soft_limit_fraction" in selected:
            if "joint_torque_limit" in self.config.penalty_weights:
                demand = self._required(inputs.nominal_pd_demand, "nominal_pd_demand")
                effort = self._required(inputs.rated_effort, "rated_effort")
                values["penalty/joint_torque_limit/soft_limit_fraction"] = (
                    (demand.abs() > self.config.torque_soft_limit_factor * effort)
                    .to(robot.joint_pos.dtype)
                    .mean(-1)
                )
            if "joint_position_limit" in self.config.penalty_weights:
                lower = self._required(
                    inputs.joint_position_lower, "joint_position_lower"
                )
                upper = self._required(
                    inputs.joint_position_upper, "joint_position_upper"
                )
                outside = (robot.joint_pos < lower) | (robot.joint_pos > upper)
                values["penalty/joint_position_limit/soft_limit_fraction"] = outside.to(
                    robot.joint_pos.dtype
                ).mean(-1)
        if "failure_free" in selected:
            failed = torch.stack(list(failures.values()), dim=0).any(dim=0)
            values["task/failure_free"] = (~failed).to(robot.joint_pos.dtype)
        metric_valid = ~failures["nonfinite"]
        return {
            name: value
            if name == "task/failure_free" or name.startswith("reward/")
            else torch.where(metric_valid, value, torch.full_like(value, float("nan")))
            for name, value in values.items()
        }

    def _tracking_errors(
        self, robot: RobotState, reference: ReferenceState
    ) -> dict[str, torch.Tensor]:
        """Compute only configured tracking errors."""
        errors = {}
        if "base_position" in self.config.tracking_weights:
            errors["base_position"] = (robot.base_pos_w - reference.base_pos_w).norm(
                dim=-1
            )
        if "base_orientation" in self.config.tracking_weights:
            errors["base_orientation"] = orientation_error_squared(
                robot.base_quat_w, reference.base_quat_w
            ).sqrt()
        if "base_angular_velocity" in self.config.tracking_weights:
            current_velocity = self._required(
                robot.base_ang_vel_w, "robot.base_ang_vel_w"
            )
            target_velocity = self._required(
                reference.base_ang_vel_w, "reference.base_ang_vel_w"
            )
            errors["base_angular_velocity"] = (current_velocity - target_velocity).norm(
                dim=-1
            )
        if "base_linear_velocity" in self.config.tracking_weights:
            current_velocity = self._required(
                robot.base_lin_vel_w, "robot.base_lin_vel_w"
            )
            target_velocity = self._required(
                reference.base_lin_vel_w, "reference.base_lin_vel_w"
            )
            errors["base_linear_velocity"] = (current_velocity - target_velocity).norm(
                dim=-1
            )
        if "joint_position" in self.config.tracking_weights:
            joint_count = robot.joint_pos.shape[-1]
            errors["joint_position"] = (
                (robot.joint_pos - reference.joint_pos)
                .square()
                .sum(-1)
                .div(joint_count)
                .sqrt()
            )
        if "joint_velocity" in self.config.tracking_weights:
            current_velocity = self._required(robot.joint_vel, "robot.joint_vel")
            reference_velocity = self._required(
                reference.joint_vel, "reference.joint_vel"
            )
            errors["joint_velocity"] = (
                (current_velocity - reference_velocity).square().mean(-1).sqrt()
            )
        if "keybody_position" in self.config.tracking_weights:
            robot_local = _base_local_positions(robot)
            reference_local = _base_local_positions(reference)
            squared_distances = (robot_local - reference_local).square()
            body_count = robot.keybody_pos_w.shape[-2]
            errors["keybody_position"] = (
                (squared_distances.sum(-1).square().sum(-1) / body_count).sqrt().sqrt()
            )
        return errors

    def _regularizer_values(
        self,
        robot: RobotState,
        inputs: MimicTaskInputs,
        terminated: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute only enabled regularizers and survival."""
        values = {}
        enabled = self.config.penalty_weights
        if "action_smoothness" in enabled:
            action = self._required(inputs.raw_action, "raw_action")
            previous = self._required(inputs.previous_raw_action, "previous_raw_action")
            values["action_smoothness"] = torch.linalg.vector_norm(
                action - previous, dim=-1
            )
        if "joint_acceleration" in enabled:
            acceleration = self._required(
                inputs.joint_acceleration, "joint_acceleration"
            )
            values["joint_acceleration"] = torch.linalg.vector_norm(
                acceleration, dim=-1
            )
        if "joint_torque_limit" in enabled:
            demand = self._required(inputs.nominal_pd_demand, "nominal_pd_demand")
            effort = self._required(inputs.rated_effort, "rated_effort")
            values["joint_torque_limit"] = (
                (demand.abs() - self.config.torque_soft_limit_factor * effort)
                .clamp_min(0)
                .sum(-1)
            )
        if "joint_position_limit" in enabled:
            lower = self._required(inputs.joint_position_lower, "joint_position_lower")
            upper = self._required(inputs.joint_position_upper, "joint_position_upper")
            values["joint_position_limit"] = (
                (lower - robot.joint_pos).clamp_min(0)
                + (robot.joint_pos - upper).clamp_min(0)
            ).sum(-1)
        if "raw_action_limits" in enabled:
            action = self._required(inputs.raw_action, "raw_action")
            threshold = self.config.term_parameters["raw_action_limits"]["threshold"]
            values["raw_action_limits"] = (
                (action.abs() - threshold).clamp_min(0).square().mean(-1)
            )
        if "feet_slip" in enabled:
            velocity = self._required(robot.keybody_lin_vel_w, "keybody_lin_vel_w")
            force = self._required(robot.foot_contact_force_w, "foot_contact_force_w")
            parameters = self.config.term_parameters["feet_slip"]
            active = force[..., 2].abs() > parameters["contact_force_threshold_n"]
            speed = (
                torch.linalg.vector_norm(velocity[..., :2], dim=-1)
                / parameters["speed_scale"]
            )
            cost = torch.where(speed < 1, 0.5 * speed.square(), speed - 0.5)
            values["feet_slip"] = (cost * active).sum(-1) / active.sum(-1).clamp_min(1)
        if "feet_contact_force" in enabled:
            force = self._required(robot.foot_contact_force_w, "foot_contact_force_w")
            threshold = self.config.term_parameters["feet_contact_force"]["max_force_n"]
            values["feet_contact_force"] = (
                torch.linalg.vector_norm(force[..., 2], dim=-1) - threshold
            ).clamp_min(0)
        values["survival"] = (~terminated).to(robot.joint_pos.dtype)
        return values

    def _validate_required_inputs(
        self, robot: RobotState, reference: ReferenceState, inputs: MimicTaskInputs
    ) -> None:
        """Fail at the public boundary instead of inventing physical inputs."""
        required_state = {
            "robot.base_pos_w": robot.base_pos_w,
            "robot.base_quat_w": robot.base_quat_w,
            "robot.base_lin_vel_w": robot.base_lin_vel_w,
            "robot.joint_pos": robot.joint_pos,
            "robot.keybody_pos_w": robot.keybody_pos_w,
            "robot.base_contact_force_w": robot.base_contact_force_w,
            "reference.base_pos_w": reference.base_pos_w,
            "reference.base_quat_w": reference.base_quat_w,
            "reference.joint_pos": reference.joint_pos,
            "reference.keybody_pos_w": reference.keybody_pos_w,
        }
        missing_state = [
            name for name, value in required_state.items() if value is None
        ]
        if missing_state:
            raise ValueError(
                "missing required physical state inputs: " + ", ".join(missing_state)
            )
        self._validate_state_shapes(robot, reference)
        if "base_angular_velocity" in self.config.tracking_weights:
            self._required(robot.base_ang_vel_w, "robot.base_ang_vel_w")
            self._required(reference.base_ang_vel_w, "reference.base_ang_vel_w")
        if "base_linear_velocity" in self.config.tracking_weights:
            self._required(reference.base_lin_vel_w, "reference.base_lin_vel_w")
        if "joint_velocity" in self.config.tracking_weights:
            self._required(robot.joint_vel, "robot.joint_vel")
            self._required(reference.joint_vel, "reference.joint_vel")
        if "feet_slip" in self.config.penalty_weights:
            self._required(robot.keybody_lin_vel_w, "robot.keybody_lin_vel_w")
            self._required(robot.foot_contact_force_w, "robot.foot_contact_force_w")
        if "feet_contact_force" in self.config.penalty_weights:
            self._required(robot.foot_contact_force_w, "robot.foot_contact_force_w")
        joint_shape = robot.joint_pos.shape
        batch_fields = {
            "raw_action": {"action_smoothness", "raw_action_limits"},
            "previous_raw_action": {"action_smoothness"},
            "joint_acceleration": {"joint_acceleration"},
            "nominal_pd_demand": {"joint_torque_limit"},
        }
        for name, enabled in batch_fields.items():
            if enabled & self.config.penalty_weights.keys():
                value = self._required(getattr(inputs, name), name)
                if value.shape != joint_shape:
                    raise ValueError(f"{name} must have shape {tuple(joint_shape)}")
        for name in ("rated_effort", "joint_position_lower", "joint_position_upper"):
            required_by = (
                "joint_torque_limit"
                if name == "rated_effort"
                else "joint_position_limit"
            )
            if required_by in self.config.penalty_weights:
                value = self._required(getattr(inputs, name), name)
                if value.shape not in ((joint_shape[-1],), tuple(joint_shape)):
                    raise ValueError(
                        f"{name} must have shape ({joint_shape[-1]},) or {tuple(joint_shape)}"
                    )

    @staticmethod
    def _validate_state_shapes(robot: RobotState, reference: ReferenceState) -> None:
        """Check the batch, vector, joint and keybody axes at the public seam."""
        if robot.base_pos_w.ndim != 2 or robot.base_pos_w.shape[-1] != 3:
            raise ValueError("base_pos_w must have shape (batch_size, 3)")
        batch_size = robot.base_pos_w.shape[0]
        if batch_size < 1:
            raise ValueError("state batches must not be empty")
        if robot.base_contact_force_w.ndim < 2:
            raise ValueError("base_contact_force_w must have a vector axis")
        for name, value, width in (
            ("robot.base_quat_w", robot.base_quat_w, 4),
            ("robot.base_lin_vel_w", robot.base_lin_vel_w, 3),
            ("robot.base_contact_force_w", robot.base_contact_force_w, 3),
            ("reference.base_pos_w", reference.base_pos_w, 3),
            ("reference.base_quat_w", reference.base_quat_w, 4),
        ):
            expected_shape = (batch_size, width)
            if name != "robot.base_contact_force_w" and value.shape != expected_shape:
                raise ValueError(f"{name} must have shape {expected_shape}")
            if value.shape[0] != batch_size or value.shape[-1] != width:
                raise ValueError(f"{name} has an incompatible batch/vector shape")
        if (
            robot.joint_pos.ndim != 2
            or robot.joint_pos.shape[0] != batch_size
            or robot.joint_pos.shape[-1] < 1
            or reference.joint_pos.shape != robot.joint_pos.shape
        ):
            raise ValueError(
                "robot and reference joint positions must have shape (B, J)"
            )
        if (
            robot.keybody_pos_w.ndim != 3
            or robot.keybody_pos_w.shape[0] != batch_size
            or robot.keybody_pos_w.shape[-1] != 3
            or robot.keybody_pos_w.shape[1] < 1
            or reference.keybody_pos_w.shape != robot.keybody_pos_w.shape
        ):
            raise ValueError(
                "robot and reference keybody positions must have shape (B, K, 3)"
            )
        optional_vectors = (
            ("robot.base_ang_vel_w", robot.base_ang_vel_w, (batch_size, 3)),
            ("reference.base_lin_vel_w", reference.base_lin_vel_w, (batch_size, 3)),
            ("reference.base_ang_vel_w", reference.base_ang_vel_w, (batch_size, 3)),
            ("robot.joint_vel", robot.joint_vel, robot.joint_pos.shape),
            ("reference.joint_vel", reference.joint_vel, robot.joint_pos.shape),
            (
                "robot.keybody_lin_vel_w",
                robot.keybody_lin_vel_w,
                robot.keybody_pos_w.shape,
            ),
            (
                "robot.foot_contact_force_w",
                robot.foot_contact_force_w,
                robot.keybody_pos_w.shape,
            ),
        )
        for name, value, shape in optional_vectors:
            if value is not None and value.shape != shape:
                raise ValueError(f"{name} must have shape {tuple(shape)}")

    @staticmethod
    def _required(value: torch.Tensor | None, name: str) -> torch.Tensor:
        if value is None:
            semantic = (
                " (nominal PD demand before actuator saturation)"
                if name == "nominal_pd_demand"
                else ""
            )
            raise ValueError(f"missing required physical input {name}{semantic}")
        return value

    def _failure_reasons(
        self,
        robot: RobotState,
        reference: ReferenceState,
        inputs: MimicTaskInputs,
    ) -> dict[str, torch.Tensor]:
        """Return every enabled legacy failure mask without collapsing causes."""
        batch_size = robot.base_pos_w.shape[0]
        contact = robot.base_contact_force_w.reshape(batch_size, -1, 3)
        robot_local = _base_local_positions(robot)
        reference_local = _base_local_positions(reference)
        foot_error = torch.linalg.vector_norm(robot_local - reference_local, dim=-1)
        quaternion = robot.base_quat_w / torch.linalg.vector_norm(
            robot.base_quat_w, dim=-1, keepdim=True
        )
        w, x, y, z = quaternion.unbind(-1)
        roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x.square() + y.square()))
        pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
        finite_fields = [
            robot.base_pos_w,
            robot.base_quat_w,
            robot.base_lin_vel_w,
            robot.joint_pos,
            robot.keybody_pos_w,
            robot.base_contact_force_w,
            reference.base_pos_w,
            reference.base_quat_w,
            reference.joint_pos,
            reference.keybody_pos_w,
        ]
        context_fields = []
        if "joint_velocity" in self.config.tracking_weights:
            finite_fields.append(self._required(robot.joint_vel, "robot.joint_vel"))
            finite_fields.append(
                self._required(reference.joint_vel, "reference.joint_vel")
            )
        if "base_angular_velocity" in self.config.tracking_weights:
            finite_fields.append(
                self._required(robot.base_ang_vel_w, "robot.base_ang_vel_w")
            )
            finite_fields.append(
                self._required(reference.base_ang_vel_w, "reference.base_ang_vel_w")
            )
        if "base_linear_velocity" in self.config.tracking_weights:
            finite_fields.append(
                self._required(reference.base_lin_vel_w, "reference.base_lin_vel_w")
            )
        if "feet_slip" in self.config.penalty_weights:
            finite_fields.append(
                self._required(robot.keybody_lin_vel_w, "robot.keybody_lin_vel_w")
            )
            finite_fields.append(
                self._required(robot.foot_contact_force_w, "robot.foot_contact_force_w")
            )
        if "feet_contact_force" in self.config.penalty_weights:
            finite_fields.append(
                self._required(robot.foot_contact_force_w, "robot.foot_contact_force_w")
            )
        for field_name, enabled in (
            ("raw_action", {"action_smoothness", "raw_action_limits"}),
            ("previous_raw_action", {"action_smoothness"}),
            ("joint_acceleration", {"joint_acceleration"}),
            ("nominal_pd_demand", {"joint_torque_limit"}),
            ("rated_effort", {"joint_torque_limit"}),
            ("joint_position_lower", {"joint_position_limit"}),
            ("joint_position_upper", {"joint_position_limit"}),
        ):
            if enabled & self.config.penalty_weights.keys():
                context_fields.append(
                    self._required(getattr(inputs, field_name), field_name)
                )
        finite_fields = [field for field in finite_fields if field is not None]
        finite = torch.ones(
            batch_size, dtype=torch.bool, device=robot.base_pos_w.device
        )
        for value in finite_fields:
            finite &= torch.isfinite(value).reshape(batch_size, -1).all(-1)
        for value in context_fields:
            if value.shape == robot.joint_pos.shape:
                finite &= torch.isfinite(value).all(-1)
            else:
                finite &= torch.isfinite(value).all()
        quaternion_norm = torch.linalg.vector_norm(robot.base_quat_w, dim=-1) > 1e-8
        reference_quaternion_norm = (
            torch.linalg.vector_norm(reference.base_quat_w, dim=-1) > 1e-8
        )
        finite &= quaternion_norm & reference_quaternion_norm
        thresholds = self.config.failure_thresholds
        return {
            "base_contact": contact.norm(dim=-1).amax(dim=-1)
            > thresholds["base_contact"],
            "base_height": (robot.base_pos_w[:, 2] - reference.base_pos_w[:, 2]).abs()
            > thresholds["base_height"],
            "base_horizontal": torch.linalg.vector_norm(
                robot.base_pos_w[:, :2] - reference.base_pos_w[:, :2], dim=-1
            )
            > thresholds["base_horizontal"],
            "base_orientation": (roll.abs() > thresholds["base_orientation"])
            | (pitch.abs() > thresholds["base_orientation"]),
            "base_orientation_tracking": orientation_error_squared(
                robot.base_quat_w, reference.base_quat_w
            ).sqrt()
            > thresholds["base_orientation_tracking"],
            "foot_position": foot_error.amax(dim=-1) > thresholds["foot_position"],
            "base_speed": torch.linalg.vector_norm(robot.base_lin_vel_w, dim=-1)
            > thresholds["base_speed"],
            "nonfinite": ~finite,
        }


def _base_local_positions(state: RobotState | ReferenceState) -> torch.Tensor:
    """Express keybody origins in the corresponding base's full local frame."""
    relative = state.keybody_pos_w - state.base_pos_w.unsqueeze(-2)
    quaternion = state.base_quat_w / torch.linalg.vector_norm(
        state.base_quat_w, dim=-1, keepdim=True
    )
    inverse = torch.cat((quaternion[..., :1], -quaternion[..., 1:]), -1)
    inverse = inverse.unsqueeze(-2).expand_as(
        torch.cat(
            (state.base_quat_w.unsqueeze(-2),) * state.keybody_pos_w.shape[-2], dim=-2
        )
    )
    xyz = inverse[..., 1:]
    cross = 2 * torch.cross(xyz, relative, dim=-1)
    return relative + inverse[..., :1] * cross + torch.cross(xyz, cross, dim=-1)


def _tracking_state(state: RobotState | ReferenceState) -> TrackingState:
    """Adapt shared state records to the existing unit-labelled error metrics."""
    return TrackingState(
        base_pos_w=state.base_pos_w,
        base_quat_w=state.base_quat_w,
        joint_pos=state.joint_pos,
        joint_vel=state.joint_vel,
        keybody_pos_w=state.keybody_pos_w,
        base_lin_vel_w=state.base_lin_vel_w,
        base_ang_vel_w=state.base_ang_vel_w,
    )
