"""Strict reset/randomization contracts for reference tasks; values live in YAML."""
from dataclasses import dataclass, field
from typing import List
from omegaconf import MISSING


@dataclass
class ReferenceInitialization:
    strategy: str = MISSING
    bin_frames: int = MISSING
    return_temperature: float = MISSING
    probability_ema_alpha: float = MISSING
    uniform_weight: float = MISSING
    current_weight: float = MISSING
    history_weight: float = MISSING
    return_ema_alpha: float = MISSING
    position_half_m: List[float] = MISSING
    rotation_half_rad: List[float] = MISSING
    linear_velocity_half_m_s: List[float] = MISSING
    angular_velocity_half_rad_s: List[float] = MISSING
    joint_position_half_rad: float = MISSING


@dataclass
class ReferenceRandomization:
    enabled: bool = MISSING
    distribution: str = MISSING
    robot_friction: List[float] = MISSING
    ground_friction: float = MISSING
    calibration_offset_rad: List[float] = MISSING
    com_half_m: List[float] = MISSING
    com_trigger: str = MISSING
    friction_trigger: str = MISSING
    calibration_trigger: str = MISSING
