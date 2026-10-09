"""Physics API double: verify DR semantics without launching Kit or a robot."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import torch
from omegaconf import OmegaConf
from rl_infra.backends.isaaclab.domain_randomization import DomainRandomization, NOISE_ORDER

ROOT = Path(__file__).resolve().parents[2]


def fixture(enabled=True):
    config = OmegaConf.load(ROOT/'configs/learning/dr/randomization/default.yaml')
    config.enabled = enabled
    config.capability = {'enabled': False}
    count = 8
    values = {
        'masses': torch.full((count,5),2.),
        'inertias': torch.ones(count,5,9),
        'coms': torch.zeros(count,5,7),
        'material_properties': torch.tensor([.8,.8,0.]).repeat(count,6,1),
    }
    view = NS()
    for key,value in values.items():
        setattr(view,'get_'+key,Mock(return_value=value))
        setattr(view,'set_'+key,Mock())
    actuator = NS(stiffness=torch.full((count,12),50.), damping=torch.full((count,12),4.), joint_indices=slice(None))
    robot = NS(root_physx_view=view, body_names=['base','FL','FR','RL','RR'],num_joints=12,
               actuators={'legs':actuator}, data=NS(root_vel_w=torch.ones(count,6)),
               write_root_velocity_to_sim=Mock(),set_external_force_and_torque=Mock())
    env = NS(robot=robot,asset={'base_body_name':'base'},num_envs=count,device='cpu',step_dt=.02,
             joint_ids=list(reversed(range(12))),
             project_config=NS(randomization=config,robot=NS(keybody_names=robot.body_names[1:])))
    return DomainRandomization(env), env


def test_disabled_reset_and_step_have_no_physics_writes_or_reads():
    dr,env = fixture(False)
    for _ in range(3):
        dr.reset(torch.arange(env.num_envs))
        dr.step()
        state = dr.critic_state()
        assert torch.count_nonzero(state['dr_observation_noise_std']) == 0
    assert dr.palette is None and dr.pulses is None
    for key in dr.nominal:
        assert getattr(dr.view,'get_'+key).call_count == 1
        getattr(dr.view,'set_'+key).assert_not_called()
    env.robot.write_root_velocity_to_sim.assert_not_called()
    env.robot.set_external_force_and_torque.assert_not_called()


def test_reset_is_subset_nominal_based_and_restore_is_exact():
    dr,env = fixture()
    ids = torch.tensor([1,4])
    dr.reset(ids)
    dr.reset(ids)
    state = dr.critic_state()
    assert torch.all((state['dr_link_masses'][ids] >= 1.8) & (state['dr_link_masses'][ids] <= 2.2))
    assert torch.equal(state['dr_link_masses'][0],torch.full((5,),2.))
    assert torch.all(state['dr_base_com_offset_b'][ids,0].abs() <= .1)
    assert torch.count_nonzero(state['dr_base_com_offset_b'][:,1:]) == 0
    assert torch.count_nonzero(dr.physical['coms'][:,1:]) == 0
    assert torch.all((state['dr_joint_stiffness'][ids] >= 45) & (state['dr_joint_stiffness'][ids] <= 55))
    assert torch.allclose(dr.physical['inertias'][ids,:,0],state['dr_link_masses'][ids]/2)
    for key in dr.nominal:
        assert getattr(dr.view,'get_'+key).call_count == 1
        assert torch.equal(getattr(dr.view,'set_'+key).call_args.args[1],ids)
    dr.set_strength(0.)
    dr.reset(ids)
    for key in dr.nominal:
        assert torch.equal(dr.physical[key],dr.nominal[key])
    assert torch.equal(dr.critic_state()['dr_joint_stiffness'],torch.full((8,12),50.))
    assert torch.count_nonzero(dr.critic_state()['dr_observation_noise_std']) == 0
    dr.reset(ids)
    for key in dr.nominal:
        assert getattr(dr.view,'set_'+key).call_count == 3


def test_initial_zero_level_skips_transfer_sampling_and_force_initialization():
    dr,env = fixture()
    dr.set_strength(0.)
    ids = torch.arange(env.num_envs)
    with patch.object(torch.Tensor, 'to', side_effect=AssertionError('unexpected transfer')), \
         patch('rl_infra.backends.isaaclab.domain_randomization.sample', side_effect=AssertionError('unexpected sampling')), \
         patch.object(dr.pulses, 'reset', side_effect=AssertionError('unexpected pulse reset')):
        for _ in range(3):
            dr.reset(ids)
            dr.step()
    for key in dr.nominal:
        assert getattr(dr.view,'get_'+key).call_count == 1
        getattr(dr.view,'set_'+key).assert_not_called()
    env.robot.set_external_force_and_torque.assert_not_called()
    assert not dr.has_randomized
    # The fast path must not prevent a later curriculum upgrade.
    dr.set_strength(.05)
    dr.reset(ids)
    assert dr.has_randomized
    assert dr.view.set_masses.call_count == 1


def test_impulse_adds_velocity_with_fixed_scaled_magnitude():
    dr,env = fixture()
    dr.set_strength(.4)
    dr.reset(torch.arange(8))
    dr.push_wait.fill_(100.)
    dr.push_wait[2] = 0
    dr.step()
    args,kwargs = env.robot.write_root_velocity_to_sim.call_args
    assert kwargs['env_ids'].tolist() == [2]
    assert torch.allclose((args[0][:,:2]-1).norm(dim=-1),torch.tensor([.2]),atol=1e-6)
    assert torch.equal(args[0][:,2:],torch.ones(1,4))
    assert torch.allclose(dr.critic_state()['dr_applied_base_delta_v_xy_w'][2],args[0][0,:2]-1)
    dr.push_wait.fill_(100.)
    dr.step()
    assert torch.count_nonzero(dr.push_delta) == 0


def test_noise_is_actor_only_and_cached_standard_deviation_matches_strength():
    dr,env = fixture()
    dr.set_strength(.5)
    dr.reset(torch.arange(8))
    clean = {name:torch.zeros(8,3 if name.startswith('torso') else 12) for name in NOISE_ORDER}
    clean['last_action'] = torch.ones(8,12)
    actor = dr.actor_state(clean)
    for name in NOISE_ORDER:
        assert torch.count_nonzero(clean[name]) == 0
        assert torch.count_nonzero(actor[name]) > 0
    assert actor['last_action'] is clean['last_action']
    expected = torch.tensor([.05,.0075,.0025,.125]).repeat(8,1)
    assert torch.allclose(dr.critic_state()['dr_observation_noise_std'],expected)
