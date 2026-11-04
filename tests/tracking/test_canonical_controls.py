"""One override changes the real controller, reward inputs and export contract."""
import json
from pathlib import Path
import pytest
import torch
from omegaconf import OmegaConf
from rl_infra.config.runtime import compose_experiment,ConfigurationError
from rl_infra.environment.robot.control import effective_reference_profile,execution_clip
from rl_infra.learning.action.tensor import action_target
from rl_infra.learning.action.reference_tracking import transform


@pytest.mark.parametrize('recipe',[
 'mimic_control_transition','supermimic_go2_control_transition','ppo_go2_control_transition',
 'supermimic_go2_warp54_mimic','ppo_go2_warp54_mimic'])
def test_canonical_overrides_control_both_algorithms_and_sim_adapters(recipe,tmp_path):
    pose=[.1,.9,-1.4]*4
    c=compose_experiment(overrides=['experiment='+recipe,'model/action@action=control_transition_standing',
        'action.scale=.2','robot.stiffness=31','robot.damping=0','robot.effort_limit=40',
        'robot.standing_joint_pos='+json.dumps(pose)]).config
    p=effective_reference_profile(c.robot,c.action)
    assert p['kp']==[31.]*12 and p['kd']==[0.]*12 and p['effort']==[40.]*12
    assert p['action_scale']==[.2]*12 and p['default_q']==pose
    raw=torch.full((2,12),50.);baseline=torch.tensor(pose).expand_as(raw)
    expected=action_target(raw,baseline,c.action,-10.,10.,scale=torch.tensor(p['action_scale']))
    _,actual=transform(raw,torch.zeros(2,16),profile=p,execution_clip=execution_clip(c.action))
    torch.testing.assert_close(actual,expected)
    if c.get('runtime')=='tracking_shared':
        from rl_infra.learning.runtime.tracking.factory import load_task
        from rl_infra.backends.mujoco.joint_mapping import JointMapping
        e=compose_experiment(overrides=['experiment='+recipe,'model/action@action=control_transition_standing',
            'action.scale=.2','robot.stiffness=31','robot.damping=0','robot.effort_limit=40',
            'robot.standing_joint_pos='+json.dumps(pose)])
        model,_,mdp=load_task(e.config,e.paths(),tmp_path,device='cpu')
        ai=list(JointMapping.from_model(model,c.robot.joint_names).actuator_ids)
        assert (model.actuator_gainprm[ai,0]==31).all()
        assert (model.actuator_forcerange[ai,1]==40).all()
        torch.testing.assert_close(mdp.reward_actuation['kp'],torch.full((12,),31.))
        torch.testing.assert_close(mdp.action_scale,torch.full((12,),.2))
        torch.testing.assert_close(mdp.default_q,torch.tensor(pose))


def test_legacy_read_alias_cannot_conflict_with_the_public_controls():
    from rl_infra.config.tracking.validate import validate
    c=OmegaConf.create(OmegaConf.to_container(compose_experiment(overrides=['experiment=supermimic_go2_warp54_mimic']).config,resolve=True))
    c.robot.actuation.kp[0]=99.
    with pytest.raises(ConfigurationError,match='read aliases'):validate(c)
    c.robot.actuation.kp[0]=20.
    c.action.execution_clip=19.
    with pytest.raises(ConfigurationError,match='legacy clip alias'):validate(c)


def test_scalar_map_and_vector_control_overrides_keep_strict_unknown_fields():
    for override in ('action.scale=.2','action.scale={hip_joint:.2}', 'action.scale='+json.dumps([.2]*12)):
        for recipe in ('mimic_control_transition','supermimic_go2_warp54_mimic'):
            c=compose_experiment(overrides=['experiment='+recipe,override]).config
            assert effective_reference_profile(c.robot,c.action)['action_scale'][0]==.2
    with pytest.raises(ConfigurationError):
        compose_experiment(overrides=['+robot.not_a_control=[1,2]'])


@pytest.mark.parametrize('recipe',['supermimic_go2_warp54_mimic','ppo_go2_warp54_mimic'])
def test_observation_augmentation_and_goal_units_are_effective_configuration(recipe,tmp_path):
    from rl_infra.learning.runtime.tracking.factory import load_task
    e=compose_experiment(overrides=['experiment='+recipe,
        'observation.noise_half_width.joint_position=.075','observation.goal_joint_velocity_scale=.2'])
    _,motion,mdp=load_task(e.config,e.paths(),tmp_path,device='cpu')
    torch.manual_seed(1307)
    noise=mdp.add_noise(torch.zeros(10000,mdp.obs_dim))[:,:12]
    assert noise.abs().max()<=.075
    assert .036<float(noise.abs().mean())<.039
    f=torch.tensor([0,1]);future=motion.future_frames(f,2)
    goals=motion.goal(f,2).reshape(2,2,-1)
    torch.testing.assert_close(goals[:,:,-12:],motion.qd[future]*.2)


def test_termination_is_independent_of_reward_and_rejects_unknown_kind():
    from types import SimpleNamespace
    from rl_infra.environment.task.termination import failure_reasons
    c=compose_experiment(overrides=['experiment=mimic','task@task=motion_tracking_transition',
        '+task/termination@termination=control_transition','termination.height_error_m=.1']).config
    assert c.reward.zest.input_semantics == 'backend_native'
    current=SimpleNamespace(base_pos_w=torch.tensor([[0.,0.,.2]]),base_quat_w=torch.tensor([[1.,0.,0.,0.]]))
    reference=SimpleNamespace(base_pos_w=torch.zeros(1,3),base_quat_w=current.base_quat_w)
    assert failure_reasons(current,reference,c.termination)['base_height'].item()
    for recipe in ('mimic_control_transition','supermimic_go2_warp54_mimic'):
        with pytest.raises(ConfigurationError,match='termination.kind'):
            compose_experiment(overrides=['experiment='+recipe,'termination.kind=typo'])
