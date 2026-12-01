"""Every saved Go2 preset has equal training and MuJoCo inference assembly."""
import numpy as np
import pytest
import torch

from rl_infra.config.experiment import compose_experiment
from rl_infra.learning.observation.assembler import ObservationAssembler, reference_state
from rl_infra.learning.observation.spec import widths
from rl_infra.backends.mujoco.observations import ActorObservation


@pytest.mark.parametrize('profile',['single_frame','history10','future10','history10_future10'])
def test_saved_presets_preserve_numpy_torch_parity_across_history_and_end(profile):
    c = compose_experiment(overrides=['experiment=mimic_'+profile]).config.observation
    rng = np.random.default_rng(773)
    frames = 80
    quat = rng.normal(size=(frames,1,4)).astype(np.float32)
    quat /= np.linalg.norm(quat,axis=-1,keepdims=True)
    arrays = {'fps':np.array(100.),'joint_pos':rng.normal(size=(frames,12)).astype(np.float32),
        'body_pos_w':rng.normal(size=(frames,1,3)).astype(np.float32),'body_quat_w':quat,
        'body_lin_vel_w':rng.normal(size=(frames,1,3)).astype(np.float32),
        'body_ang_vel_w':rng.normal(size=(frames,1,3)).astype(np.float32)}
    tensor = {k:torch.from_numpy(v) for k,v in arrays.items() if k != 'fps'}
    numpy = ActorObservation(c,arrays,list(range(12)),control_dt=.02,horizon_s=1.,base_index=0,start_phase_s=.13)
    torch_assembler = ObservationAssembler(c,widths(
        12,4,0,0,len(c.future_reference_offsets),0,c.future_reference_terms),1,'cpu',groups=('actor',))
    # Exceeds the 31-step sparse-history buffer and crosses the episode horizon.
    for step in range(60):
        q,dq,raw = (rng.normal(size=12).astype(np.float32) for _ in range(3))
        omega = rng.normal(size=3).astype(np.float32)
        state = {name:torch.from_numpy(value)[None] for name,value in {
            'joint_pos':q,'joint_vel':dq,'last_action':raw,'torso_ang_vel_b':omega,
            'torso_gravity_b':np.array([0.,0.,-1.],np.float32)}.items()}
        state.update(reference_state(tensor,torch.tensor([.13]),torch.tensor([step]),c,.02,1.,.01,0))
        expected = torch_assembler.assemble({'actor':state},step)['actor'].numpy()
        actual = numpy.build(step=step,base_quat=np.array([1.,0.,0.,0.]),omega_body=omega,q=q,dq=dq,raw=raw)
        np.testing.assert_allclose(actual,expected,atol=8e-5,rtol=2e-5)
