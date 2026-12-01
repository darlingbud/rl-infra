from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from rl_infra.config.experiment import compose_experiment
from rl_infra.environment.robot.gains import resolve_gain, actuator_gain, gain_vector, effort_limits


def test_default_pd_and_effort_are_name_ordered():
    c=compose_experiment(Path(__file__).resolve().parents[2]).config
    names=['RR_calf_joint','FL_hip_joint','FR_thigh_joint']
    assert resolve_gain(c.robot.stiffness,names)==[40.,20.,20.]
    assert resolve_gain(c.robot.damping,names)==[2.,1.,1.]
    assert actuator_gain(c.robot.stiffness,names)==dict(zip(names,[40.,20.,20.]))
    assert effort_limits(c.robot,{},names)==[45.,23.5,23.5]
    assert actuator_gain(c.sim.robot.armature,names,allow_zero=True)==dict(zip(names,[.02,.01,.01]))
    assert c.action.scale==.25
    assert c.action.squash=='none' and not c.action.clip_target_to_limits
    assert c.robot.actuator_kind=='ideal_pd'
    assert resolve_gain(c.sim.robot.models.mujoco.joint_friction,names,allow_zero=True)==[.9,.25,.15]
    assert resolve_gain(c.sim.robot.models.isaaclab.joint_friction_coeff,names,allow_zero=True)==[.21,.15,.053]
    np.testing.assert_allclose(np.array(effort_limits(c.robot,{},names))*.9,[40.5,21.15,21.15])


def test_standing_pd_is_isolated_from_other_experiments():
    root=Path(__file__).resolve().parents[2]
    names=['FR_hip_joint','FR_thigh_joint','FR_calf_joint']
    for profile in ('mimic','amp_yaw_turn','mimic_stand_robust'):
        c=compose_experiment(root,[f'experiment={profile}']).config
        assert resolve_gain(c.robot.stiffness,names)==[20.,20.,40.]
        expected=[1.5,1.5,3.] if profile=='mimic_stand_robust' else [1.,1.,2.]
        assert resolve_gain(c.robot.damping,names)==expected
        if profile=='mimic_stand_robust':
            assert list(c.randomization.actuator.damping_scale)==[.8,1.2]


def test_scalar_gain_and_sdk_reordering():
    np.testing.assert_array_equal(gain_vector(20),np.full(12,20))
    names=['FR_calf_joint','FL_hip_joint','FR_thigh_joint']
    values=resolve_gain({'hip_joint':20,'thigh_joint':20,'calf_joint':40},names)
    np.testing.assert_array_equal(gain_vector(values,3)[[1,2,0]],[20,20,40])
    assert actuator_gain(25,names)==25
    assert effort_limits(SimpleNamespace(effort_limit=None),{'joints':{'a':{'effort':10}}},['a'])==[10]


def test_unmatched_names_fail():
    with pytest.raises(ValueError):
        resolve_gain({'hip_joint':20,'thigh_joint':20,'calf_joint':40},['unknown'])


def test_armature_zero_and_negative_validation():
    root=Path(__file__).resolve().parents[2]
    assert compose_experiment(root,['sim.robot.armature=0']).config.sim.robot.armature==0
    assert compose_experiment(root,['sim.robot.armature=null']).config.sim.robot.armature is None
    from rl_infra.config.experiment import ConfigurationError
    for value in ('-0.01','.nan','{hip_joint:0.01,thigh_joint:0.01,calf_joint:-0.02}'):
        with pytest.raises(ConfigurationError):
            compose_experiment(root,['sim.robot.armature='+value])
