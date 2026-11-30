"""Regression tests for missing/biased/stale metrics and output contracts."""
from types import SimpleNamespace
import json
import torch
import pytest
from rl_infra.learning.metrics.tracking import RolloutMetrics
from rl_infra.learning.normalization.reference import RunningNorm
from rl_infra.learning.runtime.go2.logging import RunLogger,record,value_diagnostics
from rl_infra.learning.algorithm.go2_shared.learner import Learner
from tests.support.go2 import config,task,physical


class Writer:
    def __init__(self): self.values=[]
    def add_scalar(self,key,value,step): self.values.append((key,value,step))
    def flush(self): pass


def fake_learner():
    return SimpleNamespace(task=SimpleNamespace(n=12),world=None,replay=None,actor=SimpleNamespace(norm=RunningNorm(2)),
        critic=SimpleNamespace(norm=RunningNorm(2)),actor_updates=8,critic_updates=8,world_updates=0,
        opt_a=SimpleNamespace(param_groups=[{'lr':.001}]),opt_v=SimpleNamespace(param_groups=[{'lr':.001}]))


def emit(logger,env,learner=None,step=16):
    observer=SimpleNamespace(max_actor_error=0.,max_critic_error=0.,max_reward_error=0.,max_foot_position_error=0.)
    return logger.emit(env,learner or fake_learner(),observer,iteration=1,vector_steps=step,timing={'interval_s':1.})


def test_interval_aggregation_env_metrics_reward_percent_and_axes(tmp_path,capsys):
    c=config('ppo_go2_shared').config; writer=Writer(); logger=RunLogger(c,tmp_path,writer)
    env=SimpleNamespace(metrics=RolloutMetrics(),record_rollout_metrics=lambda:None)
    env.metrics.add('Tracking/foot_position_rms_m',torch.tensor([1.,3.]),mode='rms')
    name='joint_position'; term=c.reward.terms[name]
    env.metrics.add('Reward/zest/'+name,torch.tensor([term.weight*.02*.5]))
    env.metrics.add('Episode/duration_s',torch.tensor([2.,4.]))
    env.metrics.add('Episode/completed_count',torch.tensor([True,True]),mode='sum')
    logger.updates({'actor_loss':1.,'WorldModel/horizon_1/normalized_rmse':1.})
    logger.updates({'actor_loss':3.,'WorldModel/horizon_1/normalized_rmse':3.})
    result=emit(logger,env)
    assert result['Loss/actor']==2.
    assert result['WorldModel/horizon_1/normalized_rmse']==pytest.approx(5**.5)
    assert result['Tracking/foot_position_rms_m']==pytest.approx(5**.5)
    assert result['RewardPercent/joint_position']==pytest.approx(50.)
    assert result['Episode/duration_mean_s']==3.
    assert result['Episode/completed_count']==2
    assert all(step==16 for _,_,step in writer.values)
    row=json.loads((tmp_path/'metrics.jsonl').read_text())
    assert row['Loss/actor']==2. and row['real_transitions']==64
    # Draining again must not repeat an old completed-episode mean or loss.
    result=emit(logger,env,step=32)
    assert 'Episode/duration_mean_s' not in result and 'Loss/actor' not in result
    assert result['Episode/completed_count']==0.


def test_output_group_filters_and_console_selection(tmp_path,capsys):
    c=config(extra=['logging.tensorboard.groups=[Loss]','logging.jsonl.groups=[Tracking]',
                    'logging.console.groups=[Reward]','logging.console.metrics=[Reward/total_per_step]']).config
    writer=Writer(); logger=RunLogger(c,tmp_path,writer)
    env=SimpleNamespace(metrics=RolloutMetrics(),record_rollout_metrics=lambda:None)
    env.metrics.add('Tracking/test',torch.ones(2)); env.metrics.add('Reward/total_per_step',torch.ones(2))
    logger.updates({'actor_loss':2.})
    emit(logger,env)
    assert [k for k,_,_ in writer.values]==['Loss/actor']
    row=json.loads((tmp_path/'metrics.jsonl').read_text())
    assert 'Tracking/test' in row and 'Loss/actor' not in row and 'Reward/total_per_step' not in row
    console=json.loads(capsys.readouterr().out)
    assert 'Reward/total_per_step' in console and 'Tracking/test' not in console


def test_undefined_explained_variance_is_not_faked():
    m=RolloutMetrics()
    value_diagnostics(m,torch.ones(4),torch.ones(4),enabled=True)
    result=m.drain()
    assert result['Policy/explained_variance_defined']==0.
    assert 'Policy/explained_variance' not in result
    value_diagnostics(m,torch.arange(4.),torch.arange(4.),enabled=True)
    assert m.drain()['Policy/explained_variance']==1.


def test_all_logging_off_has_no_diagnostics_or_output(task,tmp_path,capsys):
    c=config(extra=['logging.tensorboard.enabled=false','logging.jsonl.enabled=false',
                    'logging.console.enabled=false']).config
    logger=RunLogger(c,tmp_path)
    env=SimpleNamespace(record_rollout_metrics=lambda:pytest.fail('diagnostics should be skipped'))
    assert emit(logger,env)=={}
    assert not list(tmp_path.iterdir()) and not capsys.readouterr().out
    s,clock=physical(task); zero=torch.zeros(4,12); ctx=task.context()
    _,tracking,term,_=task.reward(s,clock,zero,zero)
    x,cx=task.observations(s,clock,zero,ctx,tracking)
    # The additional diagnostics must consume no RNG or alter any gradient/update.
    states=[]
    for cfg in (task.c,c):
        torch.manual_seed(12)
        learner=Learner(task,64,cx.shape[-1],cfg,'cpu')
        for i in range(3):
            learner.replay.add(s0=s,s1=s,clock=clock,previous=zero,tracking0=tracking,context=ctx,
                actor=x,critic=cx,action=zero,ended=term)
        result=learner.fit_world(); result.update(learner.imagine())
        if not learner.diagnostics_enabled: assert result=={}
        states.append(learner.state_dict())
    for k,v in states[0].items(): torch.testing.assert_close(v,states[1][k],atol=0,rtol=0)


def test_reduction_weights_unequal_minibatches():
    m=RolloutMetrics()
    record(m,'loss',torch.tensor(1.),weight=2)
    record(m,'loss',torch.tensor(3.),weight=6)
    assert m.drain()['loss']==2.5


def test_evaluation_summary_retains_failure_tail(tmp_path,capsys):
    from rl_infra.learning.runtime.go2.logging import evaluation_scalars
    result=dict(completed_clip=[False,True],failed=[True,False],trial_steps=[2,10],
        planned_steps_per_trial=10,tracking_score_with_failure_tail=[.1,.9],
        reward_per_planned_step=[.2,1.8],termination_reasons={'foot_position':[1,0]},
        max_actor_parity_error=0.,max_critic_parity_error=0.,max_reward_parity_error=0.,max_foot_fk_error_m=0.)
    values=evaluation_scalars(result,.02)
    assert values['Evaluation/survived_fraction']==.6
    assert values['Evaluation/tracking_score_with_failure_tail']==.5
    assert values['Evaluation/completion_fraction']==.5
    assert values['Evaluation/termination/foot_position']==.5
    writer=Writer(); logger=RunLogger(config().config,tmp_path,writer)
    logger.write(values,iteration=2,vector_steps=32,metadata={'clip':'test'})
    assert all(step==32 for _,_,step in writer.values)
    row=json.loads((tmp_path/'metrics.jsonl').read_text())
    assert row['clip']=='test' and row['Evaluation/survived_fraction']==.6
