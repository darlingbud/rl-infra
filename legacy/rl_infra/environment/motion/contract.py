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


def reorder_joints(arrays, standard_names):
    """Data adapter: missing, duplicate, extra names fail before any reordering."""
    source=list(arrays['joint_names']); target=list(standard_names)
    if len(set(source)) != len(source) or len(set(target)) != len(target) or set(source) != set(target):
        raise ValueError('Motion joint names must exactly match the standard robot joint set')
    import numpy as np
    columns=[source.index(name) for name in target]
    result=dict(arrays)
    result['joint_names']=np.asarray(target)
    for name in ('joint_pos','joint_vel'):
        result[name]=arrays[name][...,columns].copy()
    return result
