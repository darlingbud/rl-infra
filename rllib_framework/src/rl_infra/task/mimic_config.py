"""Validated configuration for the shared Mimic task."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from rl_infra.metrics.mimic_tracking import TRACKING_ERROR_NAMES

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

# These are the configuration fields that also declare the unit of each scale.
TRACKING_SCALE_FIELDS = {
    "base_position": "error_scale_m",
    "base_orientation": "error_scale_rad",
    "base_angular_velocity": "error_scale_rad_s",
    "base_linear_velocity": "error_scale_m_s",
    "joint_position": "error_scale_rad",
    "joint_velocity": "error_scale_rad_s",
    "keybody_position": "error_scale_m",
}

# For each supported penalty, declare every term-specific configuration field once.
# "source" is categorical; the other fields are positive numeric parameters.
PENALTY_PARAMETERS = {
    "action_smoothness": frozenset(),
    "joint_acceleration": frozenset(),
    "raw_action_limits": frozenset({"threshold"}),
    "joint_torque_limit": frozenset({"source", "soft_limit_factor"}),
    "joint_position_limit": frozenset({"source"}),
    "feet_slip": frozenset({"speed_scale", "contact_force_threshold_n"}),
    "feet_contact_force": frozenset({"max_force_n"}),
}
NON_RUNTIME_PENALTY_FIELDS = frozenset({"source", "soft_limit_factor"})
PENALTY_SOURCE_REQUIREMENTS = {
    "joint_torque_limit": ("source", "nominal_pd_demand"),
    "joint_position_limit": ("source", "actual_joint_position"),
}
TERMINATION_THRESHOLD_FIELDS = {
    "base_contact": "base_contact_force_n",
    "base_height": "base_height_error_m",
    "base_horizontal": "base_horizontal_error_m",
    "base_orientation": "absolute_roll_pitch_rad",
    "base_orientation_tracking": "reference_orientation_error_rad",
    "foot_position": "foot_position_error_m",
    "base_speed": "base_speed_m_s",
}
REWARD_FIELDS = frozenset({"control_dt_s", "tracking", "penalties", "survival"})


@dataclass(frozen=True)
class MimicTaskConfig:
    """Resolved, validated reward and failure settings for the task evaluator."""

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
        """Parse and validate the explicit task configuration mapping."""
        reward = source["reward"]
        reward_fields = set(reward)
        missing_reward_fields = REWARD_FIELDS - reward_fields
        if missing_reward_fields:
            raise ValueError(
                "reward is missing required fields: "
                + ", ".join(sorted(missing_reward_fields))
            )
        unsupported_reward_fields = reward_fields - REWARD_FIELDS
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
            if name not in TRACKING_SCALE_FIELDS:
                raise ValueError(f"unsupported tracking term {name}")
            scale_field = TRACKING_SCALE_FIELDS[name]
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
            source_requirement = PENALTY_SOURCE_REQUIREMENTS.get(name)
            if source_requirement:
                source_field, required_source = source_requirement
                if term[source_field] != required_source:
                    if name == "joint_torque_limit":
                        raise ValueError(
                            "joint_torque_limit requires nominal_pd_demand, not "
                            "applied actuator torque"
                        )
                    raise ValueError(
                        "joint_position_limit requires measured joint position"
                    )
            if name == "joint_torque_limit":
                torque_soft_limit_factor = cls._positive_float(
                    term["soft_limit_factor"], "joint_torque_limit soft_limit_factor"
                )
            parameters = {
                key: cls._positive_float(value, f"{name} {key}")
                for key, value in term.items()
                if key != "weight" and key not in NON_RUNTIME_PENALTY_FIELDS
            }
            if parameters:
                term_parameters[name] = parameters

        survival = reward["survival"]
        cls._validate_term_fields("survival", survival, {"weight"})
        survival_weight = cls._positive_float(survival["weight"], "survival weight")
        termination = source["termination"]
        diagnostics = source.get("diagnostics", {})
        thresholds = {
            name: float(termination[field])
            for name, field in TERMINATION_THRESHOLD_FIELDS.items()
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
        """Reject legacy and pseudo-selection fields at the config seam."""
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
        if set(self.tracking_weights) - set(TRACKING_SCALE_FIELDS):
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
        if set(self.failure_thresholds) != set(TERMINATION_THRESHOLD_FIELDS) or any(
            not math.isfinite(threshold) or threshold <= 0
            for threshold in self.failure_thresholds.values()
        ):
            raise ValueError(
                "all enabled failure thresholds must be positive and finite"
            )
        for name, configured_fields in PENALTY_PARAMETERS.items():
            required_parameters = configured_fields - NON_RUNTIME_PENALTY_FIELDS
            if (
                name in self.penalty_weights
                and set(self.term_parameters.get(name, {})) != required_parameters
            ):
                raise ValueError(
                    f"{name} requires parameters: {sorted(required_parameters)}"
                )
        if any(
            not math.isfinite(value) or value <= 0
            for parameters in self.term_parameters.values()
            for value in parameters.values()
        ):
            raise ValueError("reward parameters must be positive and finite")
