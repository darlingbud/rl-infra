from pathlib import Path
from types import SimpleNamespace
from rl_infra.learning.action.residual import history_value
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from rl_infra.config.schema import Observation
from rl_infra.learning.observation.assembler import ObservationAssembler,widths,reference_state
from rl_infra.backends.mujoco.observations import ActorObservation


@pytest.mark.parametrize('sparse',[False,True])
@pytest.mark.parametrize('executed',[False,True])
def test_actor_numpy_matches_training_through_history_wrap_and_horizon(sparse,executed):
    root = Path(__file__).resolve().parents[2]/'configs/model/observation'
    c = OmegaConf.merge(OmegaConf.structured(Observation),OmegaConf.load(root/'mimic.yaml'))
    if sparse:
        override = OmegaConf.load(root/'mimic_history10_future10.yaml')
        del override['defaults']
        override.reference_horizon_s = 1.
        c = OmegaConf.merge(c,override)
    rng = np.random.default_rng(3)
    quat = rng.normal(size=(80,1,4)).astype(np.float32)
    quat /= np.linalg.norm(quat,axis=-1,keepdims=True)
    arrays = {'fps':np.array(100.), 'joint_pos':rng.normal(size=(80,12)).astype(np.float32),
              'body_pos_w':rng.normal(size=(80,1,3)).astype(np.float32),'body_quat_w':quat,
              'body_lin_vel_w':rng.normal(size=(80,1,3)).astype(np.float32),
              'body_ang_vel_w':rng.normal(size=(80,1,3)).astype(np.float32)}
    tensor = {k:torch.from_numpy(v) for k,v in arrays.items() if k!='fps'}
    action=SimpleNamespace(previous_action='executed' if executed else 'raw',squash='tanh',clip=.4)
    builder = ActorObservation(c,arrays,list(range(12)),action_config=action,control_dt=.015,horizon_s=1.,base_index=0,start_phase_s=.17)
    assembler = ObservationAssembler(c,widths(12,4,0,0,len(c.future_reference_offsets),0),1,'cpu',groups=('actor',))
    for step in range(75):
        q,dq,raw = (rng.normal(size=12).astype(np.float32) for _ in range(3))
        omega = rng.normal(size=3).astype(np.float32)
        state = {name:torch.from_numpy(value)[None] for name,value in
                 {'joint_pos':q,'joint_vel':dq,'last_action':history_value(torch.from_numpy(raw),action).numpy(),'torso_ang_vel_b':omega,
                  'torso_gravity_b':np.array([0.,0.,-1.],np.float32)}.items()}
        state.update(reference_state(tensor,torch.tensor([.17]),torch.tensor([step]),c,.015,1.,.01,0))
        expected = assembler.assemble({'actor':state},step)['actor'].numpy()
        actual = builder.build(step=step,base_quat=np.array([1.,0.,0.,0.]),omega_body=omega,q=q,dq=dq,raw=raw)
        np.testing.assert_allclose(actual,expected,atol=8e-5,rtol=2e-5)
        assert builder.build(step=step,base_quat=None,omega_body=None,q=None,dq=None,raw=None) is actual
    assert (builder.buffer is not None) == sparse
    builder.continuous = True
    # At the next virtual episode the reference continues, not frozen at 1s;
    # querying the clock must not reset the history or the physical robot.
    assert builder.times(100,[0])[0] == pytest.approx((.17+1.5)%.8)
    assert builder.times(66,[1,30])[1] == pytest.approx((.17+1.)%.8)


def test_portable_standing_baseline_stays_fixed_when_reference_advances():
    from rl_infra.learning.action.numpy import select_baseline,action_target
    c=SimpleNamespace(kind='default_pose_residual',standing_pose_source='robot_definition',squash='none',clip=20.,scale=.25,clip_target_to_limits=False)
    raw=np.array([100.,-100.]);initial=np.array([.1,.2]);stand=np.array([.8,-1.5])
    target=lambda ref:action_target(raw,select_baseline(ref,c,robot_standing=stand,initial_reference=initial),c,-10.,10.)
    np.testing.assert_array_equal(target(np.array([1.,2.])),target(np.array([2.,3.])))
    np.testing.assert_allclose(target(np.array([1.,2.])),stand+np.array([5.,-5.]))
    c.standing_pose_source='motion_first_frame'
    np.testing.assert_allclose(target(np.array([9.,8.])),initial+np.array([5.,-5.]))
    c.kind='reference_residual'
    np.testing.assert_allclose(target(np.array([2.,3.]))-target(np.array([1.,2.])),[1.,1.])


def test_portable_action_rejects_an_unknown_squash():
    from rl_infra.learning.action.numpy import action_target
    c=SimpleNamespace(squash='sigmoid',clip=None,scale=.25)
    with pytest.raises(ValueError,match='Unknown residual squash'):
        action_target(np.zeros(2),np.zeros(2),c,-1.,1.)
