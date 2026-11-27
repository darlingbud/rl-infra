from pathlib import Path
from types import SimpleNamespace
from rl_infra.learning.action.residual import history_value
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from rl_infra.config.schema import Observation
from rl_infra.learning.observation.assembler import (
    ObservationAssembler, reference_observations, reference_state,
)
from rl_infra.learning.observation.spec import widths
from rl_infra.backends.mujoco.observations import ActorObservation


@pytest.mark.parametrize('offsets',[False,True])
@pytest.mark.parametrize('sparse',[False,True])
@pytest.mark.parametrize('executed',[False,True])
def test_actor_numpy_matches_training_through_history_wrap_and_horizon(sparse,executed,offsets):
    root = Path(__file__).resolve().parents[2]/'configs/model/observation'
    c = OmegaConf.merge(OmegaConf.structured(Observation),OmegaConf.load(root/'mimic.yaml'))
    if sparse:
        override = OmegaConf.load(root/'mimic_history10_future10.yaml')
        del override['defaults']
        override.reference_horizon_s = 1.
        c = OmegaConf.merge(c,override)
    if offsets:
        c.actor_terms = list(c.actor_terms)+['reference_yaw_error_sincos','reference_base_position_error_xy']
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
    assembler = ObservationAssembler(c,widths(12,4,0,0,len(c.future_reference_offsets),0,
                                               c.future_reference_terms),1,'cpu',groups=('actor',))
    for step in range(75):
        q,dq,raw = (rng.normal(size=12).astype(np.float32) for _ in range(3))
        omega = rng.normal(size=3).astype(np.float32)
        state = {name:torch.from_numpy(value)[None] for name,value in
                 {'joint_pos':q,'joint_vel':dq,'last_action':history_value(torch.from_numpy(raw),action).numpy(),'torso_ang_vel_b':omega,
                  'torso_gravity_b':np.array([0.,0.,-1.],np.float32)}.items()}
        state.update(reference_state(tensor,torch.tensor([.17]),torch.tensor([step]),c,.015,1.,.01,0))
        if offsets:
            from rl_infra.learning.observation.assembler import tracking_offsets
            state.update(tracking_offsets(torch.tensor([[.2,-.3,.4]]),torch.tensor([[1.,0.,0.,0.]]),
                                          state['reference_base_pos_w'],state['reference_base_quat_w']))
        expected = assembler.assemble({'actor':state},step)['actor'].numpy()
        actual = builder.build(step=step,base_pos=np.array([.2,-.3,.4]),base_quat=np.array([1.,0.,0.,0.]),omega_body=omega,q=q,dq=dq,raw=raw)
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
    c=SimpleNamespace(kind='default_pose_residual',squash='none',clip=20.,scale=.25,clip_target_to_limits=False)
    raw=np.array([100.,-100.]);initial=np.array([.1,.2]);stand=np.array([.8,-1.5])
    target=lambda ref:action_target(raw,select_baseline(ref,c,robot_standing=stand),c,-10.,10.)
    np.testing.assert_array_equal(target(np.array([1.,2.])),target(np.array([2.,3.])))
    np.testing.assert_allclose(target(np.array([1.,2.])),stand+np.array([5.,-5.]))
    c.kind='reference_residual'
    np.testing.assert_allclose(target(np.array([2.,3.]))-target(np.array([1.,2.])),[1.,1.])


def test_portable_action_rejects_an_unknown_squash():
    from rl_infra.learning.action.numpy import action_target
    c=SimpleNamespace(squash='sigmoid',clip=None,scale=.25)
    with pytest.raises(ValueError,match='Unknown residual squash'):
        action_target(np.zeros(2),np.zeros(2),c,-1.,1.)


def test_tracking_offset_sign_frame_and_translation():
    from rl_infra.learning.observation.assembler import tracking_offsets
    q = torch.tensor([[2**-.5, 0., 0., 2**-.5]], dtype=torch.float64)
    actual = torch.tensor([[1., 2., .4]], dtype=torch.float64)
    reference = torch.tensor([[1., 1., .4]], dtype=torch.float64)
    identity = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float64)
    result = tracking_offsets(actual, identity, reference, q)
    torch.testing.assert_close(result['reference_yaw_error_sincos'],torch.tensor([[1.,0.]],dtype=torch.float64))
    torch.testing.assert_close(result['reference_base_position_error_xy'],torch.tensor([[1.,0.]],dtype=torch.float64))
    shift=torch.tensor([[100.,-50.,0.]],dtype=torch.float64)
    shifted=tracking_offsets(actual+shift,identity,reference+shift,q)
    torch.testing.assert_close(result,shifted)


def test_future_reference_fields_and_order_are_configurable_and_numpy_parity_holds():
    root=Path(__file__).resolve().parents[2]/'configs/model/observation'
    c=OmegaConf.merge(OmegaConf.structured(Observation),OmegaConf.load(root/'mimic.yaml'))
    c.actor_terms=list(c.actor_terms)+['future_reference']
    c.reference_time_offset_steps=0
    c.future_reference_offsets=[1,3]
    c.future_reference_steps=2
    c.future_reference_terms=['reference_joint_pos','reference_base_height']
    rng=np.random.default_rng(17)
    quat=rng.normal(size=(40,1,4)).astype(np.float32)
    quat/=np.linalg.norm(quat,axis=-1,keepdims=True)
    arrays={'fps':np.array(100.),'joint_pos':rng.normal(size=(40,12)).astype(np.float32),
            'body_pos_w':rng.normal(size=(40,1,3)).astype(np.float32),'body_quat_w':quat,
            'body_lin_vel_w':rng.normal(size=(40,1,3)).astype(np.float32),
            'body_ang_vel_w':rng.normal(size=(40,1,3)).astype(np.float32)}
    tensors={name:torch.from_numpy(value) for name,value in arrays.items() if name!='fps'}
    sizes=widths(12,4,0,0,len(c.future_reference_offsets),0,c.future_reference_terms)
    assembler=ObservationAssembler(c,sizes,1,'cpu',groups=('actor',))
    numpy=ActorObservation(c,arrays,list(range(12)),control_dt=.02,horizon_s=1.,
                           base_index=0,start_phase_s=.1)
    fields=reference_observations(tensors,torch.tensor([[.14,.16,.2]]),.01,0)
    expected=torch.cat((fields['reference_joint_pos'][:,1:],
                        fields['reference_base_height'][:,1:]),dim=-1).flatten(1)
    assert sizes['future_reference']==2*(12+1)
    torch.testing.assert_close(reference_state(
        tensors,torch.tensor([.1]),torch.tensor([2]),c,.02,1.,.01,0)['future_reference'],
        expected)
    state=reference_state(tensors,torch.tensor([.1]),torch.tensor([2]),c,.02,1.,.01,0)
    state.update(torso_ang_vel_b=torch.zeros(1,3),torso_gravity_b=torch.tensor([[0.,0.,-1.]]),
                 joint_pos=tensors['joint_pos'][0:1],joint_vel=torch.zeros(1,12),
                 last_action=torch.zeros(1,12))
    actual=assembler.assemble({'actor':state},0)['actor'].numpy()
    portable=numpy.build(step=2,base_quat=np.array([1.,0.,0.,0.]),omega_body=np.zeros(3),
                         q=arrays['joint_pos'][0],dq=np.zeros(12),raw=np.zeros(12))
    np.testing.assert_allclose(portable,actual,atol=8e-5,rtol=2e-5)
