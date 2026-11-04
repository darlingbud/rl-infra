"""Normalize canonical robot/action controls at the simulator boundary."""
import math
from numbers import Real
from rl_infra.learning.action.scale import resolve_scale


def is_reference_action(kind):
    return kind=='reference_residual'


def effective_reference_profile(robot,action=None):
    from rl_infra.environment.task.reference_tracking.robot import reference_robot
    name='go2_12dof_reference' if robot.name=='go2' else robot.name
    profile=reference_robot(name)
    names=list(robot.joint_names)
    for field,key,zero in [('stiffness','kp',False),('damping','kd',True),('effort_limit','effort',False)]:
        value=getattr(robot,field,None)
        if value is not None:
            result=resolve_scale(value,names,allow_zero=zero)
            profile[key]=[result]*len(names) if isinstance(result,Real) else result
    pose=getattr(robot,'standing_joint_pos',None)
    if pose is not None:
        if len(pose)!=len(names) or not all(math.isfinite(v) for v in pose):
            raise ValueError('Standing pose must match the standard joint layout')
        profile['default_q']=list(pose)
    scale=getattr(action,'scale',None) if action is not None else None
    if scale is not None:
        result=resolve_scale(scale,names)
        profile['action_scale']=[result]*len(names) if isinstance(result,Real) else result
    return profile
