"""A real engine permutation must preserve canonical PD transitions and torques."""
import numpy as np
import pytest
mujoco=pytest.importorskip('mujoco')
from rl_infra.backends.mujoco.joint_mapping import JointMapping


def model(order, actuators):
    bodies=''.join(f'<body pos="{["a","b","c"].index(n)*2} 0 0"><joint name="{n}" axis="0 1 0"/><geom type="capsule" size=".1" fromto="0 0 0 0 0 1" mass="1"/></body>' for i,n in enumerate(order))
    drives=''.join(f'<motor joint="{n}"/>' for n in actuators)
    return mujoco.MjModel.from_xml_string(f'<mujoco><option gravity="0 0 0" timestep=".001"/><worldbody><body><freejoint/><geom type="sphere" size=".1" mass="2"/>{bodies}</body></worldbody><actuator>{drives}</actuator></mujoco>')


def simulate(order, actuators):
    m=model(order,actuators); mapping=JointMapping.from_model(m,['a','b','c'])
    d=mujoco.MjData(m)
    qi,vi,ai=map(list,(mapping.qpos_indices,mapping.qvel_indices,mapping.actuator_ids))
    kp=np.array([10.,20.,30.]);kd=np.array([.3,.5,.7]);effort=np.array([1.,2.,3.])
    m.dof_armature[vi]=[.1,.2,.3]
    d.qpos[qi]=[.2,-.4,.7];d.qvel[vi]=[.1,.3,-.2]
    target=np.array([.3,.1,.4])
    for _ in range(20):
        d.ctrl[ai]=np.clip(kp*(target-d.qpos[qi])-kd*d.qvel[vi],-effort,effort)
        mujoco.mj_step(m,d)
    return d.qpos[qi],d.qvel[vi],d.actuator_force[ai]


def test_independent_qpos_qvel_and_actuator_maps():
    expected=simulate(['a','b','c'],['a','b','c'])
    actual=simulate(['c','a','b'],['b','c','a'])
    for a,b in zip(actual,expected): np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)


@pytest.mark.parametrize('names', [['a','a','c'],['a','missing','c']])
def test_invalid_standard_joint_set_rejected(names):
    with pytest.raises(ValueError): JointMapping.from_model(model(['a','b','c'],['b','c','a']),names)


def test_multiple_actuators_rejected():
    with pytest.raises(ValueError,match='exactly one'):
        JointMapping.from_model(model(['a','b','c'],['a','a','b','c']),['a','b','c'])
