"""Execute the real backend method without importing/starting Isaac Lab."""
import ast
from pathlib import Path
from types import SimpleNamespace
import torch
from rl_infra.learning.action.tensor import action_target
from rl_infra.learning.action.residual import history_value
from rl_infra.environment.motion.sampling import reference_times, clip_batches, merge_clip_batches, sample_motion_state
from rl_infra.environment.motion.transform import apply_transform


def test_54_clips_use_per_environment_anchors_not_clip_index():
    path=Path(__file__).resolve().parents[2]/'rl_infra/backends/isaaclab/joint_env.py'
    tree=ast.parse(path.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='JointReferenceEnv')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_pre_physics_step')
    namespace=dict(torch=torch,action_target=action_target,history_value=history_value,reference_times=reference_times,clip_batches=clip_batches,
                   merge_clip_batches=merge_clip_batches,sample_motion_state=sample_motion_state,apply_transform=apply_transform)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(path),'exec'),namespace)
    counts=[3]*54; starts=torch.arange(54)*3; n=4
    pos=torch.zeros(162,1,3);pos[:,0,0]=torch.arange(54).repeat_interleave(3)
    quat=torch.zeros(162,1,4);quat[...,0]=1
    q=torch.arange(54).float().repeat_interleave(3)[:,None].expand(-1,12)/100
    reference=dict(body_pos_w=pos,body_quat_w=quat,body_lin_vel_w=torch.zeros_like(pos),
                   body_ang_vel_w=torch.zeros_like(pos),joint_pos=q,joint_vel=torch.zeros_like(q),contact_state=torch.zeros(162,4))
    env=SimpleNamespace(is_yaw_turn=False,transition_reward=False,reference=reference,clip_ids=torch.tensor([53,17,0,53]),
        clip_starts=starts,clip_layout=counts,clip_frame_counts=torch.tensor(counts),
        clip_period_s=torch.full((54,),.06),clip_periodic=torch.zeros(54,dtype=torch.bool),
        rsi_start_frames=torch.zeros(n,dtype=torch.long),metric_steps=torch.zeros(n,dtype=torch.long),
        sample_dt=.02,step_dt=.02,raw=torch.zeros(n,12),previous=torch.zeros(n,12),
        anchor_yaw=torch.zeros(n),anchor_offset=torch.tensor([[1.,0,0],[2.,0,0],[3.,0,0],[4.,0,0]]),
        project_config=SimpleNamespace(task=SimpleNamespace(episode_length_s=10),
            action=SimpleNamespace(kind='reference_residual',previous_action='raw',squash='none',clip=None,clip_target_to_limits=False)),
        action_lower=torch.full((12,),-4.),action_upper=torch.full((12,),4.),action_scale=torch.ones(12)*.1,
        dr=SimpleNamespace(step=lambda:None),assistance=None)
    namespace['_pre_physics_step'](env,torch.zeros(n,12))
    torch.testing.assert_close(env.step_reference['body_pos_w'][:,0,0],torch.tensor([54.,19.,3.,57.]))
    torch.testing.assert_close(env.target[:,0],torch.tensor([.53,.17,0.,.53]))
