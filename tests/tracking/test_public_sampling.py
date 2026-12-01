import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from rl_infra.environment.motion.sampling import sample_trajectory, wrap_phase
from rl_infra.environment.motion.transform import apply_transform
from rl_infra.environment.motion.contract import reorder_joints
from rl_infra.config.experiment import compose_experiment


def test_continuous_sampling_stays_inside_each_clip_and_matches_partitions():
    arrays={'joint_pos':torch.tensor([[0.],[10.],[100.],[110.],[120.]])}
    times=torch.tensor([.5,1.5,2.5,-1.]);ids=torch.tensor([0,0,1,1]);starts=torch.tensor([0,2]);counts=torch.tensor([2,3])
    def sample(t,i,mode):return sample_trajectory(arrays,t,i,starts,counts,1.,boundary=mode)['joint_pos']
    torch.testing.assert_close(sample(times,ids,'clamp').flatten(),torch.tensor([5.,10.,120.,100.]))
    torch.testing.assert_close(sample(times,ids,'loop').flatten(),torch.tensor([5.,5.,110.,120.]))
    for mode in ('clamp','loop'):
        torch.testing.assert_close(sample(times,ids,mode),torch.cat([sample(times[i:i+1],ids[i:i+1],mode) for i in range(4)]))


def test_reset_transform_rotates_all_link_velocity_coordinates():
    state={'base_pos_w':torch.tensor([[1.,0.,2.],[0.,1.,3.]]),
           'base_lin_vel_w':torch.tensor([[1.,0.,0.],[0.,1.,0.]]),
           'base_ang_vel_w':torch.tensor([[1.,0.,0.],[0.,1.,0.]]),
           'base_quat_w':torch.tensor([[1.,0,0,0],[1.,0,0,0]])}
    yaw=torch.tensor([torch.pi/2,-torch.pi/2]);offset=torch.tensor([[3.,4.,0.],[5.,6.,0.]])
    result=apply_transform(state,yaw,offset)
    assert result['base_pos_w'].shape==(2,3)
    torch.testing.assert_close(result['base_pos_w'],torch.tensor([[3.,5.,2.],[6.,6.,3.]]),atol=1e-6,rtol=0)
    torch.testing.assert_close(result['base_lin_vel_w'],torch.tensor([[0.,1.,0.],[1.,0.,0.]]),atol=1e-6,rtol=0)
    torch.testing.assert_close(result['base_ang_vel_w'],result['base_lin_vel_w'])


def test_named_motion_adapter_changes_data_columns_not_robot_order():
    a=dict(joint_names=np.array(['b','a']),joint_pos=np.array([[2.,1.]]),joint_vel=np.array([[4.,3.]]))
    out=reorder_joints(a,['a','b'])
    assert out['joint_pos'].tolist()==[[1.,2.]] and out['joint_vel'].tolist()==[[3.,4.]]
    assert a['joint_pos'].tolist()==[[2.,1.]]
    with pytest.raises(ValueError):reorder_joints(a,['a','a'])


def test_go2_algorithms_share_the_same_registered_task_backend_and_observation_contract():
    sm=compose_experiment(overrides=['experiment=supermimic_go2_offsets']).config
    ppo=compose_experiment(overrides=['experiment=ppo_go2_shared_offsets']).config
    for section in ('task', 'robot', 'sim', 'motion', 'observation', 'action', 'reward'):
        assert OmegaConf.to_container(sm[section], resolve=True) == \
            OmegaConf.to_container(ppo[section], resolve=True)
