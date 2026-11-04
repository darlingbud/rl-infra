"""Normalize canonical robot/action controls at the legacy runtime boundary."""
import math
from numbers import Real
from rl_infra.learning.action.scale import resolve_scale


def reference_action_kind(kind):
    aliases={'reference_residual':'reference_pose_scaled_residual',
             'default_pose_residual':'default_pose_scaled_residual'}
    return aliases.get(kind,kind)


def is_reference_action(kind):
    return reference_action_kind(kind)=='reference_pose_scaled_residual'


def execution_clip(action):
    clip=getattr(action,'clip',None)
    if action.kind in ('reference_residual','default_pose_residual'):
        return clip
    return action.execution_clip if clip is None else clip


def effective_reference_profile(robot,action=None):
    from rl_infra.environment.task.reference_tracking.robot import reference_robot
    name='go2_12dof_reference' if robot.name=='go2' else robot.name
    profile=reference_robot(name)
    if getattr(robot,'actuation',None) is not None:
        profile.update({k:list(v) for k,v in robot.actuation.items()})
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
