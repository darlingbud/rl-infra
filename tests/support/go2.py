"""Go2 standard-state adapter inputs without importing Isaac Sim."""
from types import SimpleNamespace
import pytest
import torch
from omegaconf import OmegaConf
from rl_infra.config.experiment import compose_experiment
from rl_infra.learning.preflight import preflight
from rl_infra.backends.isaaclab.control_task_adapter import IsaacLabGo2Adapter
from rl_infra.config.reward import tracking_names
from rl_infra.learning.observation.spec import widths


def config(method='supermimic_go2',extra=()):
    overrides=[f'experiment={method}',
        'motion.bundle=assets/motions/go2_stand_10s','train.num_envs=4','train.steps_per_env=4',
        'train.iterations=2','network.actor_hidden_dims=[16,16]','network.critic_hidden_dims=[16,16]',
        'network.world_hidden_dims=[32,32]','algorithm.model.world_batch=4',
        'algorithm.model.imagination_batch=4','algorithm.model.world_window=2',
        'algorithm.model.imagination_horizon=3','algorithm.model.warmup_steps=2',
        'algorithm.model.world_only_updates=0',*extra]
    if method.startswith('ppo_'):
        overrides=[v for v in overrides if not v.startswith('algorithm.model.')]
    return compose_experiment(overrides=overrides)


@pytest.fixture
def task():
    return task_for(config())


def task_for(ex):
    c=ex.config
    motion,asset,_,_=preflight(ex)
    e=SimpleNamespace(project_config=c,asset=asset,motion=motion,joint_ids=list(range(12)),
        step_dt=.02,sample_dt=.02,clip_layout=motion.layout(),base_index=0,
        reward_config=OmegaConf.to_object(c.reward),tracking_names=tracking_names(c.reward),
        num_envs=4,device='cpu')
    e.base_index=motion.arrays['body_names'].tolist().index(asset['base_body_name'])
    e.reference_keybody_ids=[motion.arrays['body_names'].tolist().index(n) for n in c.robot.keybody_names]
    e.reference_keybody_contact_ids=[motion.arrays['contact_names'].tolist().index(n) for n in c.robot.keybody_names]
    from rl_infra.environment.task.reference_tracking.task import ReferenceTrackingTask
    e.reference_tracking_task=ReferenceTrackingTask(
        c.task,c.termination,termination_kind=c.termination.kind,base_index=e.base_index,
        keybody_indices=e.reference_keybody_ids,contact_indices=e.reference_keybody_contact_ids)
    meta=motion.metadata('cpu')
    e.clip_starts=meta['clip_starts']; e.clip_periodic=meta['periodic']; e.clip_period_s=meta['period_s']
    e.clip_frame_counts=meta['frame_counts']
    e.reference={k:torch.tensor(v.copy(),dtype=torch.float32) for k,v in motion.clips[0].arrays.items()
                 if k in ('joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w','contact_state')}
    # Context is injected explicitly, not read from config ranges.
    e.dr=SimpleNamespace(critic_state=lambda:{'dr_link_masses':torch.ones(4,1),
        'dr_shape_materials':torch.ones(4,3),'dr_base_com_offset_b':torch.zeros(4,3),
        'dr_joint_stiffness':torch.ones(4,12)*20,'dr_joint_damping':torch.ones(4,12),
        'dr_applied_base_delta_v_xy_w':torch.zeros(4,2),'dr_applied_foot_forces_w':torch.zeros(4,12),
        'dr_observation_noise_std':torch.zeros(4,4),'dr_strength':torch.zeros(4,1)})
    e.observation_sizes=widths(12,4,1,1,len(c.observation.future_reference_offsets),
                               len(tracking_names(c.reward)),c.observation.future_reference_terms)
    e.action_lower=torch.tensor([asset['joints'][n]['lower'] for n in motion.arrays['joint_names']])
    e.action_upper=torch.tensor([asset['joints'][n]['upper'] for n in motion.arrays['joint_names']])
    e.effort=torch.ones(12)*23.5
    return IsaacLabGo2Adapter(e,ex.paths()['sim.robot.models.isaaclab.asset_manifest'])


def physical(task):
    clock=torch.zeros(4,3)
    ref=task.references(clock); bi=task.env.base_index
    state=torch.cat((ref['body_pos_w'][:,bi],ref['body_quat_w'][:,bi],
        ref['body_lin_vel_w'][:,bi],ref['body_ang_vel_w'][:,bi],ref['joint_pos'],ref['joint_vel'],
        torch.ones(4,12)*.2,torch.ones(4,12)*.3,torch.zeros(4,3),torch.ones(4,12)*10),-1)
    return state,clock
