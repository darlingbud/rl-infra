"""Explicit legacy Hydra group aliases; values and unknown fields stay strict."""
import warnings

GROUPS = {
    'environment/robot':'robot','environment/motion':'task/motion','environment/task':'task',
    'learning/algorithm':'algorithm','learning/observation':'model/observation','learning/action':'model/action',
    'learning/reward':'task/reward','learning/network':'model/network','learning/normalization':'model/normalization',
    'learning/initialization':'task/initialization','learning/dr/randomization':'task/randomization',
    'learning/wrench':'task/assistance','learning/rsi':'task/sampling','learning/train':'run/train',
    'infrastructure/execution':'run/execution',
}
SIMS = {'isaaclab_default':('sim/isaaclab','default'), 'isaaclab_multi_turn':('sim/isaaclab','multi_turn'),
        'reference_physx':('sim/isaaclab','reference'), 'reference_warp':('sim/mujoco','warp'),
        'reference_go2_warp':('sim/mujoco','go2_warp')}


def migrate_overrides(overrides):
    result=[]
    for value in overrides:
        key,sep,selected=value.partition('=')
        group,at,package=key.partition('@')
        prefix=''
        while group[:1] in ('+','/') and group:
            prefix+=group[0];group=group[1:]
        if group == 'environment/sim' and selected in SIMS:
            group,selected=SIMS[selected]
            group,selected='sim',group.split('/',1)[1]+'/'+selected
        else:
            group=GROUPS.get(group,group)
        scalar_aliases={'action.execution_clip':'action.clip',
            'robot.actuation.action_scale':'action.scale','robot.actuation.kp':'robot.stiffness',
            'robot.actuation.kd':'robot.damping','robot.actuation.effort':'robot.effort_limit',
            'robot.actuation.default_q':'robot.standing_joint_pos',
            'robot.urdf':'sim.robot.urdf','robot.mjcf_manifest':'sim.robot.mjcf_manifest',
            'robot.actuation.armature':'sim.robot.armature','robot.actuation.friction':'sim.robot.frictionloss',
            'robot.asset_manifest':'sim.robot.models.isaaclab.asset_manifest',
            'robot.joint_friction':'sim.robot.models.mujoco.joint_friction',
            'robot.viscous_friction':'sim.robot.models.mujoco.viscous_friction',
            'robot.joint_friction_coeff':'sim.robot.models.isaaclab.joint_friction_coeff'}
        if group.startswith('robot.models.'):
            group='sim.robot.models.'+group[len('robot.models.'):]
        else:
            group=scalar_aliases.get(group,group)
        if group == package:
            at,package='',''
        updated=prefix+group+(at+package if at else '')+sep+selected
        if updated != value:
            warnings.warn(f'Legacy Hydra override {value!r} maps to {updated!r}; use the canonical group',FutureWarning,stacklevel=2)
        result.append(updated)
    return result
