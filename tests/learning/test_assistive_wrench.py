import math
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest
import torch
from omegaconf import OmegaConf

from sim2real.config.schema import AssistiveWrench as Config, RSI
from sim2real.config.wrench import validate_wrench
from sim2real.curricula.wrench import (assistance_scale, nominal_wrench, reference_acceleration,
                                      rotation_error_world, rotation_matrix, torque_at_com)


def test_beta_schedule():
    score = torch.tensor([1.,.8,.6,.32,0.])
    torch.testing.assert_close(assistance_scale(1-score,.8,.6),torch.tensor([0.,0.,.25,.6,.6]))


def test_world_rotation_log_sign_small_and_pi():
    q = torch.tensor([[1.,0,0,0]])
    target = torch.tensor([[math.cos(.2),0,0,math.sin(.2)]])
    torch.testing.assert_close(rotation_error_world(q,target),torch.tensor([[0.,0,.4]]))
    torch.testing.assert_close(rotation_error_world(q,-target),rotation_error_world(q,target))
    torch.testing.assert_close(rotation_error_world(q,q),torch.zeros(1,3))
    result = rotation_error_world(q,torch.tensor([[0.,1,0,0]]))
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result,torch.tensor([[math.pi,0,0]]))


def evaluate(**overrides):
    zero = torch.zeros(1,3)
    q = torch.tensor([[1.,0,0,0]])
    values = dict(mass=torch.tensor(10.),inertia_b=torch.diag(torch.tensor([1.,2.,3.])),
        gravity_w=torch.tensor([0.,0,-9.81]),position=zero,quat=q,velocity=zero,omega=zero,
        reference_position=zero,reference_quat=q,reference_velocity=zero,reference_omega=zero,
        reference_accel=zero,reference_ang_accel=zero,com_offset_w=zero,config=Config())
    values.update(overrides)
    return nominal_wrench(**values)


def test_hover_gravity_lever_and_com_conversion():
    force,torque = evaluate(com_offset_w=torch.tensor([[.1,0,0]]))
    torch.testing.assert_close(force,torch.tensor([[0.,0,98.1]]))
    torch.testing.assert_close(torque,torch.tensor([[0.,-9.81,0.]]))
    torch.testing.assert_close(torque_at_com(force,torque,torch.tensor([[.1,0,0]])),torch.zeros(1,3))


def test_feedforward_velocity_and_gyro():
    f,t = evaluate(reference_position=torch.ones(1,3)*100,
        reference_velocity=torch.tensor([[.1,0,0]]),reference_accel=torch.tensor([[2.,0,0]]),
        omega=torch.tensor([[1.,2,3]]),reference_omega=torch.tensor([[1.,2,3]]),
        reference_ang_accel=torch.tensor([[1.,0,0]]))
    torch.testing.assert_close(f,torch.tensor([[30.,0,98.1]]))  # kp=0
    torch.testing.assert_close(t,torch.tensor([[7.,-6.,2.]]))


def test_rotated_inertia_and_error_use_world_axes():
    q = torch.tensor([[math.sqrt(.5),0,0,math.sqrt(.5)]])
    _,t = evaluate(quat=q,reference_quat=q,reference_ang_accel=torch.tensor([[1.,0,0]]))
    torch.testing.assert_close(t,torch.tensor([[2.,0,0.]]),atol=1e-5,rtol=1e-5)
    r = rotation_matrix(q)
    torch.testing.assert_close(r@r.transpose(-1,-2),torch.eye(3)[None],atol=1e-6,rtol=1e-6)


def test_orientation_restoring_torque():
    q = torch.tensor([[math.cos(.2),0,0,math.sin(.2)]])
    _,t = evaluate(reference_quat=q)
    torch.testing.assert_close(t,torch.tensor([[0.,0,240.]]))


def test_reference_differences():
    v = torch.tensor([[0.,0,0],[.02,0,0],[.04,0,0]])
    torch.testing.assert_close(reference_acceleration(v,.02,False),torch.tensor([[1.,0,0]]).expand(3,-1))
    torch.testing.assert_close(reference_acceleration(v,.02,True),torch.tensor([[-.5,0,0],[1.,0,0],[-.5,0,0]]))
    torch.testing.assert_close(reference_acceleration(v[:1],.02,False),torch.zeros(1,3))


def make_env():
    data = NS(body_link_pos_w=torch.zeros(2,5,3),body_com_pos_w=torch.zeros(2,5,3),
              body_link_quat_w=torch.tensor([1.,0,0,0]).expand(2,5,4).clone(),
              body_link_lin_vel_w=torch.zeros(2,5,3),body_link_ang_vel_w=torch.zeros(2,5,3))
    ref = {'body_pos_w':torch.zeros(3,5,3),'body_quat_w':data.body_link_quat_w[:1].expand(3,-1,-1),
           'body_lin_vel_w':torch.zeros(3,5,3),'body_ang_vel_w':torch.zeros(3,5,3)}
    return NS(project_config=NS(assistive_wrench=OmegaConf.structured(Config(enabled=True))),
        robot=NS(data=data,set_external_force_and_torque=Mock()),
        dr=NS(base_id=0,foot_ids=[1,2,3,4],pulses=NS(force=torch.ones(2,4,3)),
              nominal={'masses':torch.ones(2,5),'inertias':torch.eye(3).flatten().expand(2,5,9),
                       'coms':torch.zeros(2,5,7)}),
        num_envs=2,device='cpu',cfg=NS(sim=NS(gravity=(0.,0.,-9.81))),
        reference=ref,base_index=0,sample_dt=.02,periodic=True,
        scene=NS(env_origins=torch.zeros(2,3)),step_reference={k:v[:2] for k,v in ref.items()},
        adaptive_sampler=NS(counts=torch.tensor([1.,0.]),bin_length=2),rsi_start_frames=torch.tensor([1,2]))


def test_episode_fixed_beta_and_combined_force_write():
    from sim2real.backends.isaaclab.assistive_wrench import AssistiveWrench
    env = make_env()
    controller = AssistiveWrench(env)
    controller.reset(torch.tensor([0,1]))
    torch.testing.assert_close(controller.beta,torch.tensor([.6,0.]))
    env.adaptive_sampler.counts.fill_(0.)
    controller.step(torch.tensor([0.,.02]))
    torch.testing.assert_close(controller.beta,torch.tensor([.6,0.]))
    torch.testing.assert_close(controller.force[:,2],torch.tensor([.6*5*9.81,0.]))
    torch.testing.assert_close(controller.forces[:,1:],env.dr.pulses.force)
    assert env.robot.set_external_force_and_torque.call_args.kwargs['is_global'] is True
    controller.reset(torch.tensor([0]))
    assert controller.force.count_nonzero() == 0
    assert controller.forces[:,1:].count_nonzero() == 24  # Zero assistance cannot clear foot DR.
    assert controller.critic_state()['assistive_wrench_scale'].shape == (2,1)


def test_assistance_without_dr_pulses():
    from sim2real.backends.isaaclab.assistive_wrench import AssistiveWrench
    env = make_env()
    env.dr.pulses = None
    controller = AssistiveWrench(env)
    controller.reset(torch.tensor([0,1]))
    controller.step(torch.tensor([0.,.02]))
    assert controller.force[0,2] > 0
    assert controller.forces[:,1:].count_nonzero() == 0


def test_wrench_terms_are_critic_only():
    from pathlib import Path
    from sim2real.config.runtime import compose_experiment
    from sim2real.policy.observation_spec import widths,layout
    from sim2real.policy.observations import ObservationAssembler
    c = compose_experiment(Path(__file__).resolve().parents[2],[]).config.observation
    c = OmegaConf.create(OmegaConf.to_container(c))
    sizes = widths(12,4,5,5,0,4)
    baseline = layout(c,'critic',sizes)['dimension']
    extras = ['assistive_force','assistive_torque','assistive_wrench_scale']
    c.critic_terms = list(c.critic_terms)+extras
    assert layout(c,'critic',sizes)['dimension'] == baseline+7
    assembler = ObservationAssembler(c,sizes,2,'cpu')
    state = {name:torch.zeros(2,width) for name,width in sizes.items()}
    state['assistive_wrench_scale'].fill_(.6)
    obs = assembler.assemble({'actor':state,'critic':state},0)
    torch.testing.assert_close(obs['critic'][:,-1],torch.full((2,),.6))
    c.actor_terms = list(c.actor_terms)+extras
    with pytest.raises(ValueError,match='privileged'):
        ObservationAssembler(c,sizes,2,'cpu')


@pytest.mark.parametrize('field,value',[('eta',0.),('eta',1.1),('beta_max',1.),
                                      ('kp_linear',-1.),('kd_angular',float('nan'))])
def test_validation(field,value):
    config = Config()
    setattr(config,field,value)
    with pytest.raises(ValueError):
        validate_wrench(config,RSI())


def test_requires_adaptive_rsi_and_hydra_default_off():
    from pathlib import Path
    from sim2real.config.runtime import compose_experiment
    with pytest.raises(ValueError):
        validate_wrench(Config(enabled=True),RSI(start_mode='first'))
    root = Path(__file__).resolve().parents[2]
    assert not compose_experiment(root,[]).config.assistive_wrench.enabled
    assert compose_experiment(root,['assistive_wrench.enabled=true']).config.assistive_wrench.enabled
