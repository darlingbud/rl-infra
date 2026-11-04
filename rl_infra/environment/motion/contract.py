"""Engine-independent trajectory coordinate and layout identity."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TrajectoryContract:
    fps: float
    joint_names: tuple
    body_names: tuple
    base_link: str
    quaternion_order: str = 'wxyz'
    world_axes: str = 'right_handed_z_up_x_forward_y_left'
    rotation_direction: str = 'local_to_world'
    velocity_coordinates: str = 'world_at_link_origin'
    units: str = 'SI'
    semantics: str = 'trajectory_v1'

    def __post_init__(self):
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError('Trajectory fps must be positive and finite')
        for names in (self.joint_names,self.body_names):
            if not names or len(set(names)) != len(names):
                raise ValueError('Trajectory names must be nonempty and unique')
        if self.base_link not in self.body_names:
            raise ValueError('Trajectory base link must be explicitly named')
        if self.quaternion_order != 'wxyz':
            raise ValueError('Adapt source quaternions to wxyz before constructing a trajectory')
