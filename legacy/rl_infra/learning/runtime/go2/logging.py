"""Go2 shared scalar logging: interval reductions, group filters and explicit axes."""
import json
import math
from pathlib import Path
import torch
from rl_infra.infrastructure.logging import groups
from rl_infra.learning.metrics.tracking import (
    RolloutMetrics,
    TrackingRewardPercent,
    canonicalize_public_metrics,
    record_public_sampler_metrics,
    record_public_randomization_transition,
    record_public_task_transition,
)

ALIASES = dict(actor_loss='Loss/actor',value_loss='Loss/value',world_loss='WorldModel/loss',
               actor_grad='Policy/actor_grad_norm',critic_grad='Policy/critic_grad_norm',
               world_grad='WorldModel/grad_norm',imagined_survival='Imagination/final_survival')


def record(metrics,name,values,*,enabled=True,mode='mean',weight=1):
    """Losses use sample weights; optimizer-step diagnostics use one weight/update."""
    if enabled:
        values=torch.as_tensor(values).detach()
        metrics.add(name,values.expand(weight) if values.ndim==0 and weight!=1 else values,mode)


def value_diagnostics(metrics,predicted,target,*,enabled,prefix='Policy'):
    if not enabled: return
    predicted,target=predicted.detach(),target.detach()
    record(metrics,prefix+'/value_mean',predicted)
    record(metrics,prefix+'/target_mean',target)
    record(metrics,prefix+'/target_std',target.std(unbiased=False))
    variance=target.var(unbiased=False)
    defined=bool(variance > 1e-12)
    record(metrics,prefix+'/explained_variance_defined',float(defined))
    if defined:
        record(metrics,prefix+'/explained_variance',1-(target-predicted).var(unbiased=False)/variance)


class RunLogger:
    def __init__(self,config,directory,writer=None):
        self.c=config; self.directory=Path(directory); self.writer=writer
        self.enabled=any(output.enabled for output in config.logging.values())
        self.interval=RolloutMetrics()
        self.reward_percent=TrackingRewardPercent(config.reward,config.sim.dt*config.sim.decimation)
        self.last_metrics={}

    def updates(self,metrics):
        if not self.enabled: return
        for key,value in metrics.items():
            # Per-update values are already reduced over all their minibatches.
            mode='rms' if key.endswith('/normalized_rmse') or '/error_rms/' in key else 'mean'
            self.interval.add(ALIASES.get(key,key),torch.as_tensor(value),mode)

    def emit(self,env,learner,observer,*,iteration,vector_steps,timing):
        if not self.enabled: return {}
        env.record_rollout_metrics()
        scalars=env.metrics.drain()
        scalars.update(self.reward_percent(scalars))
        scalars.update(self.interval.drain())
        scalars = canonicalize_public_metrics(scalars)
        # No completed episodes means no episode averages, not stale last-round values.
        scalars.setdefault('Episode/completed_count',0.)
        scalars.update({'Train/real_vector_steps':vector_steps,
            'Train/real_transitions':vector_steps*self.c.train.num_envs,
            'Train/actor_updates':learner.actor_updates,'Train/critic_updates':learner.critic_updates,
            'Train/world_updates':learner.world_updates,'Policy/exploration_std':self.c.network.init_noise_std,
            'Policy/actor_learning_rate':learner.opt_a.param_groups[0]['lr'],
            'Policy/critic_learning_rate':learner.opt_v.param_groups[0]['lr'],
            'Policy/entropy':learner.task.n*(0.5*math.log(2*math.pi*math.e)+math.log(self.c.network.init_noise_std)),
            'Diagnostics/actor_parity_max':observer.max_actor_error,
            'Diagnostics/critic_parity_max':observer.max_critic_error,
            'Diagnostics/reward_parity_max':observer.max_reward_error,
            'Diagnostics/termination_boundary_disagreements':getattr(observer,'termination_boundary_disagreements',0),
            'Diagnostics/foot_fk_parity_max_m':observer.max_foot_position_error})
        for name,value in timing.items(): scalars['Perf/'+name]=value
        if str(getattr(env,'device','cpu')).startswith('cuda') and torch.cuda.is_available():
            device=env.device
            scalars.update({'Perf/gpu_allocated_mib':torch.cuda.memory_allocated(device)/2**20,
                'Perf/gpu_reserved_mib':torch.cuda.memory_reserved(device)/2**20,
                'Perf/gpu_peak_allocated_mib':torch.cuda.max_memory_allocated(device)/2**20})
        for name,module in (('actor',learner.actor.norm),('critic',learner.critic.norm),
            ('world_input',None if learner.world is None else learner.world.in_norm),
            ('world_output',None if learner.world is None else learner.world.out_norm)):
            if module is None: continue
            std=module.std()
            scalars.update({f'Normalization/{name}/count':float(module.count),
                f'Normalization/{name}/std_min':float(std.min()),
                f'Normalization/{name}/std_mean':float(std.mean()),
                f'Normalization/{name}/std_max':float(std.max()),
                f'Normalization/{name}/mean_abs_max':float(module.mean.abs().max())})
        if learner.world is not None:
            m=self.c.algorithm.model
            scalars.update({'WorldModel/learning_rate':learner.opt_w.param_groups[0]['lr'],
                'Replay/vector_steps':learner.replay.size,
                'Replay/physical_transitions':learner.replay.size*self.c.train.num_envs,
                'Replay/occupancy_fraction':learner.replay.size/learner.replay.capacity,
                'Train/warmup_remaining_vector_steps':max(0,m.warmup_steps-vector_steps),
                'Train/world_only_remaining_updates':max(0,m.world_only_updates-learner.world_updates),
                'WorldModel/output_floor_active_fraction':float((learner.world.out_norm.std()<learner.world.output_floor).float().mean())})
        if groups.unknown_groups(scalars): raise ValueError('Unregistered Go2 metric group: '+str(groups.unknown_groups(scalars)))
        if not all(math.isfinite(float(v)) for v in scalars.values()):
            raise FloatingPointError('Nonfinite Go2 logging metric')
        self.last_metrics=dict(scalars)
        self.write(scalars,iteration=iteration,vector_steps=vector_steps)
        return scalars

    def write(self,scalars,*,iteration,vector_steps,metadata=None):
        if not self.enabled: return
        scalars=canonicalize_public_metrics(scalars)
        if groups.unknown_groups(scalars): raise ValueError('Unregistered Go2 metric group')
        if not all(math.isfinite(float(v)) for v in scalars.values()):
            raise FloatingPointError('Nonfinite Go2 logging metric')
        row=dict(iteration=iteration,vector_steps=vector_steps,real_transitions=vector_steps*self.c.train.num_envs,**(metadata or {}))
        if self.writer is not None:
            for key,value in groups.select(scalars,self.c.logging.tensorboard.groups).items():
                self.writer.add_scalar(key,value,vector_steps)
            self.writer.flush()
        if self.c.logging.jsonl.enabled:
            with (self.directory/'metrics.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({**row,**groups.select(scalars,self.c.logging.jsonl.groups)},allow_nan=False)+'\n')
        if self.c.logging.console.enabled:
            selected=groups.select(scalars,self.c.logging.console.groups)
            wanted=list(self.c.logging.console.metrics)
            if wanted: selected={k:selected[k] for k in wanted if k in selected}
            print(json.dumps({**row,**selected},allow_nan=False),flush=True)



def evaluation_scalars(result,control_dt):
    """Trial reductions retain the full planned denominator already in result."""
    mean=lambda values:sum(values)/len(values)
    return {
        'Evaluation/completion_fraction':mean(result['completed_clip']),
        'Evaluation/failure_fraction':mean(result['failed']),
        'Evaluation/survived_fraction':mean(result['trial_steps'])/result['planned_steps_per_trial'],
        'Evaluation/duration_s':mean(result['trial_steps'])*control_dt,
        'Evaluation/planned_steps_per_trial':result['planned_steps_per_trial'],
        'Evaluation/tracking_score_with_failure_tail':mean(result['tracking_score_with_failure_tail']),
        'Evaluation/reward_per_planned_step':mean(result['reward_per_planned_step']),
        **{'Evaluation/termination/'+k:mean(v) for k,v in result['termination_reasons'].items()},
        **{'Evaluation/'+k:result[k] for k in ('max_actor_parity_error','max_critic_parity_error',
                                             'max_reward_parity_error','max_foot_fk_error_m')},
    }


class TransitionLogger:
    """Native backend diagnostics using only the shared transition contract."""
    def __init__(self, config, directory, sampler=None):
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(str(Path(directory)/'tensorboard')) if config.logging.tensorboard.enabled else None
        self.logger = RunLogger(config, directory, self.writer)
        self.returns = torch.zeros(config.train.num_envs, device=config.machine.device)
        self.lengths = torch.zeros_like(self.returns)
        self.sampler = sampler
        self.transitions = 0

    def transition(self, transition, *, components=None):
        if not self.logger.enabled:
            return
        reward = transition['reward'].detach().reshape(-1)
        ended = transition['ended'].bool().reshape(-1)
        self.returns += reward
        self.lengths += 1
        self.transitions += 1
        public = transition.get('public_metrics', {})
        record_public_randomization_transition(
            self.logger.interval, public.get('randomization', {}))
        record_public_task_transition(
            self.logger.interval,
            reward=reward,
            reward_kind=self.logger.c.reward.kind,
            reward_terms=components or {},
            tracking_errors=public.get('tracking_errors', {}),
            failure_reasons=public.get('failure_reasons', {}),
            terminated=transition.get('terminated', torch.zeros_like(ended)),
            truncated=transition.get(
                'truncated',
                ended & ~transition.get('terminated', torch.zeros_like(ended))),
            ended=ended,
            episode_returns=self.returns,
            episode_lengths=self.lengths,
            control_dt=self.logger.c.sim.dt*self.logger.c.sim.decimation,
            rsi_scores=public.get('rsi_scores'),
            rsi_ended=public.get('rsi_ended'),
        )
        self.returns[ended] = 0
        self.lengths[ended] = 0

    def emit(self, iteration, vector_steps, metrics, elapsed):
        if not self.logger.enabled:
            return {}
        record_public_sampler_metrics(self.logger.interval, self.sampler)
        scalars = self.logger.interval.drain()
        scalars.update(self.logger.reward_percent(scalars))
        scalars.update({'Episode/completed_count':scalars.get('Episode/completed_count',0.),
            'Train/real_vector_steps':vector_steps,
            'Train/real_transitions':vector_steps*self.logger.c.train.num_envs,
            'Perf/transitions_per_s':self.transitions*self.returns.numel()/elapsed,
            'Perf/iteration_s':elapsed})
        self.logger.write(scalars, iteration=iteration, vector_steps=vector_steps)
        self.transitions = 0
        return canonicalize_public_metrics(scalars)

    def close(self):
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
