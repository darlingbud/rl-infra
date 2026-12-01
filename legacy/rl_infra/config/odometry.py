"""Shared supervised estimator defaults and validation across training routes."""
from dataclasses import dataclass, field
from typing import List
import math

@dataclass
class SupervisedOdometry:
    enabled: bool = False
    history_length: int = 8
    hidden_dims: List[int] = field(default_factory=lambda: [128, 128])
    learning_rate: float = 0.001
    velocity_loss_weight: float = 1.0
    displacement_loss_weight: float = 1.0
    sequence_length: int = 16


def validate_estimator(odometry, check):
    check(type(odometry.history_length) is int and odometry.history_length > 0,
          'algorithm.odometry.history_length', 'expected a positive integer')
    check(type(odometry.sequence_length) is int and odometry.sequence_length > 0,
          'algorithm.odometry.sequence_length', 'expected a positive integer')
    check(bool(odometry.hidden_dims) and
          all(type(width) is int and width > 0 for width in odometry.hidden_dims),
          'algorithm.odometry.hidden_dims', 'expected positive layer widths')
    check(math.isfinite(odometry.learning_rate) and odometry.learning_rate > 0,
          'algorithm.odometry.learning_rate', 'expected a positive finite learning rate')
    for key in ('velocity_loss_weight', 'displacement_loss_weight'):
        value = odometry[key]
        check(math.isfinite(value) and value >= 0,
              'algorithm.odometry.'+key, 'expected a nonnegative finite weight')
    check(odometry.velocity_loss_weight + odometry.displacement_loss_weight > 0,
          'algorithm.odometry', 'at least one supervision loss weight must be positive')
