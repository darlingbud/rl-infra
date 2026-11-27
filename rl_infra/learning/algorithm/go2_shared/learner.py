"""Separate simulator PPO and differentiable model-based Go2 updates.

SuperMimic keeps source mechanics (windowed model fitting, frozen differentiable
model/value rollout, survival weights, imagined lambda-return value targets).
The Go2 state and auxiliary sensors are explicit adaptations. Policy inputs
are the configured flat observation tensors; no frame layout is assumed here.
"""
from rl_infra.learning.action.residual import history_value
import torch
from torch import nn
from torch.distributions import Normal
from rl_infra.model.network.scalar import ScalarNet
from rl_infra.model.network.world_model.go2 import Dynamics
from rl_infra.learning.algorithm.go2_shared.replay import Replay
from rl_infra.learning.algorithm.reference_ppo.learner import generalized_advantage
from rl_infra.learning.metrics.tracking import RolloutMetrics
from rl_infra.learning.runtime.go2.logging import record,value_diagnostics
from rl_infra.learning.algorithm.supermimic.odometry import EpisodeInputSchedule


def optimize(loss,optimizer,parameters,limit):
    parameters=list(parameters)
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
    optimizer.zero_grad(set_to_none=True); loss.backward()
    norm=nn.utils.clip_grad_norm_(parameters,limit,error_if_nonfinite=True)
    optimizer.step()
    return norm.detach()


class Learner(nn.Module):
    def __init__(self,task,actor_dim,critic_dim,c,device,*,odometry_layout=None):
        super().__init__(); self.task,self.c=task,c
        # Both arms get identical policy/value initial weights for a given seed.
        self.actor=ScalarNet(actor_dim,c.network.actor_hidden_dims,task.n,c,'actor').to(device)
        self.critic=ScalarNet(critic_dim,c.network.critic_hidden_dims,1,c,'critic').to(device)
        self.opt_a=torch.optim.Adam(self.actor.parameters(),lr=c.algorithm.learning_rate)
        self.opt_v=torch.optim.Adam(self.critic.parameters(),lr=c.algorithm.learning_rate)
        self.world=None; self.replay=None; self.opt_w=None
        if c.algorithm.name == 'supermimic':
            self.world=Dynamics(task,c).to(device)
            self.opt_w=torch.optim.Adam(self.world.parameters(),lr=c.algorithm.learning_rate)
            self.replay=Replay(c.algorithm.model.replay_steps)
        self.odometry=None; self.odometry_layout=odometry_layout
        self.input_schedule=None
        if c.algorithm.odometry.enabled:
            if odometry_layout is None:
                raise ValueError('Enabled supervised odometry requires the resolved actor observation layout')
            from rl_infra.learning.algorithm.supermimic.odometry import SupervisedOdometry
            settings=c.algorithm.odometry
            self.odometry=SupervisedOdometry(
                num_envs=c.train.num_envs,num_joints=task.n,
                history_length=settings.history_length,hidden_dims=list(settings.hidden_dims),
                learning_rate=settings.learning_rate,
                velocity_loss_weight=settings.velocity_loss_weight,
                displacement_loss_weight=settings.displacement_loss_weight,
                sequence_length=settings.sequence_length,
                dt=c.sim.physics_dt*c.sim.control_substeps,device=device)
            self.input_schedule=EpisodeInputSchedule(
                num_envs=c.train.num_envs,
                warmup_steps=c.algorithm.model.warmup_steps,
                truth_steps=settings.truth_steps,
                ramp_steps=settings.ramp_steps,
                seed=c.train.seed,
                device=device)
        self.real_vector_steps=0
        self._schedule_selection=None
        self.diagnostics_enabled=any(output.enabled for output in c.logging.values())
        self.world_updates=0; self.actor_updates=0; self.critic_updates=0
        self._rollout=[]
        self._iteration_metrics={}

    def _observe_odometry(self,transition):
        if self.odometry is None:
            return {}
        from rl_infra.environment.robot.state import RobotState
        from rl_infra.environment.task.reference_tracking.rotations import quat_to_mat

        before=RobotState.from_tensor(transition['s0'],self.task.n)
        after=RobotState.from_tensor(transition['s1'],self.task.n)
        metrics=self.odometry.step(
            transition['actor'],transition['previous'],
            (before.root_position_w,quat_to_mat(before.root_orientation_wxyz)),
            (after.root_position_w,quat_to_mat(after.root_orientation_wxyz)),
            transition['clock'][:,2] == 0,transition['ended'],
            actor_layout=self.odometry_layout)
        return {'Odometry/'+name:value for name,value in metrics.items()}

    @torch.no_grad()
    def policy_observation(self, observations, state, clock, backend):
        """Select and hold each episode's tracking-error source before acting."""
        if self.input_schedule is None:
            return observations
        from rl_infra.environment.robot.state import RobotState

        physical = RobotState.from_tensor(state, self.task.n)
        fresh = clock[:, 2] == 0
        selection = self.input_schedule.select(
            fresh, vector_steps=self.real_vector_steps)
        self._schedule_selection = selection
        ids = fresh.nonzero(as_tuple=False).flatten()
        if ids.numel():
            self.odometry.integrator.reset(
                ids, physical.root_position_w[ids, :2])
        predicted_position = (
            self.odometry.integrator.origin_xy
            + self.odometry.integrator.displacement
        )
        selected_position = torch.where(
            selection.predicted[:, None],
            predicted_position,
            physical.root_position_w[:, :2],
        )
        if not selection.predicted.any():
            return observations
        return backend.with_tracking_position(observations, selected_position)

    def _input_schedule_metrics(self):
        selection=self._schedule_selection
        if selection is None:
            return {}
        predicted=float(selection.predicted.float().mean())
        return {
            'Odometry/schedule_progress_steps':selection.progress_steps,
            'Odometry/schedule_target_predicted_fraction':selection.target_fraction,
            'Odometry/branch_predicted_fraction':predicted,
            'Odometry/branch_truth_fraction':1.0-predicted,
        }

    def distribution(self,obs):
        return Normal(self.actor(obs),self.c.network.init_noise_std)

    @torch.no_grad()
    def act(self,obs):
        dist=self.distribution(obs)
        action=dist.sample()
        return action,dist.log_prob(action).sum(-1)

    def ppo(self,rollout):
        c=self.c; a=c.algorithm
        diagnostics=RolloutMetrics(); enabled=self.diagnostics_enabled
        fields={k:torch.stack([r[k] for r in rollout]) for k in rollout[0]}
        with torch.no_grad():
            values=self.critic(fields['critic']).squeeze(-1)
            nxt=self.critic(fields['next_critic']).squeeze(-1)
            adv,targets=generalized_advantage(fields['reward'],values,nxt,fields['terminated'],
                                              fields['ended'],a.gamma,a.lam)
            record(diagnostics,'PPO/advantage_mean',adv,enabled=enabled)
            if enabled: record(diagnostics,'PPO/advantage_std',adv.std(unbiased=False))
            value_diagnostics(diagnostics,values,targets,enabled=enabled)
            adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-8)
        # Statistics remain fixed during the entire PPO ratio update. Refresh
        # after updating, matching the observations' stored old log likelihoods.
        x=fields['actor'].flatten(0,1); cx=fields['critic'].flatten(0,1)
        actions=fields['action'].flatten(0,1); oldlog=fields['logp'].flatten()
        adv=adv.flatten(); targets=targets.flatten(); oldvalue=values.flatten()
        for _ in range(a.num_learning_epochs):
            for ids in torch.tensor_split(torch.randperm(len(x),device=x.device),a.num_mini_batches):
                if not len(ids): continue
                dist=self.distribution(x[ids]); logp=dist.log_prob(actions[ids]).sum(-1)
                ratio=(logp-oldlog[ids]).exp()
                policy=-torch.minimum(ratio*adv[ids],ratio.clamp(1-a.clip_param,1+a.clip_param)*adv[ids]).mean()
                policy=policy-a.entropy_coef*dist.entropy().sum(-1).mean()
                v=self.critic(cx[ids]).squeeze(-1)
                err=(v-targets[ids]).square()
                if a.use_clipped_value_loss:
                    clipped=oldvalue[ids]+(v-oldvalue[ids]).clamp(-a.clip_param,a.clip_param)
                    err=torch.maximum(err,(clipped-targets[ids]).square())
                vl=a.value_loss_coef*err.mean()
                ag=optimize(policy,self.opt_a,self.actor.parameters(),a.max_grad_norm)
                vg=optimize(vl,self.opt_v,self.critic.parameters(),a.max_grad_norm)
                if enabled:
                    count=len(ids)
                    record(diagnostics,'actor_loss',policy,weight=count)
                    record(diagnostics,'value_loss',vl,weight=count)
                    record(diagnostics,'actor_grad',ag); record(diagnostics,'critic_grad',vg)
                    record(diagnostics,'Policy/actor_grad_clip_fraction',ag>a.max_grad_norm)
                    record(diagnostics,'Policy/critic_grad_clip_fraction',vg>a.max_grad_norm)
                    record(diagnostics,'PPO/approx_kl',ratio.detach()-1-(logp-oldlog[ids]).detach())
                    record(diagnostics,'PPO/clip_fraction',(ratio.detach()-1).abs()>a.clip_param)
                    record(diagnostics,'Policy/entropy',dist.entropy().detach().sum(-1))
                    record(diagnostics,'Policy/action_mean_abs',dist.mean.detach().abs())
                    if a.use_clipped_value_loss:
                        record(diagnostics,'PPO/value_clip_fraction',(v.detach()-oldvalue[ids]).abs()>a.clip_param)
                self.actor_updates+=1; self.critic_updates+=1
        with torch.no_grad():
            self.actor.norm.update(x); self.critic.norm.update(cx)
        return diagnostics.drain()

    def fit_world(self):
        a=self.c.algorithm; m=a.model
        diagnostics=RolloutMetrics(); enabled=self.diagnostics_enabled
        for _ in range(m.world_batches):
            b=self.replay.sample(m.world_batch,m.world_window)
            if b is None: return diagnostics.drain()
            with torch.no_grad():
                self.world.in_norm.update(self.world.inputs(b['s0'].flatten(0,1),b['action'].flatten(0,1),b['context'].flatten(0,1),b['clock'].flatten(0,1)))
                self.world.out_norm.update(self.world.targets(b['s0'].flatten(0,1),b['s1'].flatten(0,1)))
            state=b['s0'][0]; loss=0
            for t in range(m.world_window):
                state=self.world.step(state,b['action'][t],b['context'][t],b['clock'][t])
                physical_error=self.world.error(state,b['s1'][t])
                error=physical_error/self.world.scale()
                # Source _wm_err sums valid horizons and averages over batch
                # and coordinates. Only the logged loss is divided by window.
                valid=b['mask'][t]
                loss=loss+(error.square().mean(-1)*valid).mean()
                if enabled:
                    record(diagnostics,f'WorldModel/horizon_{t+1}/normalized_rmse',error[valid.bool()],mode='rms')
                    widths=(3,3,3,3,self.task.n,self.task.n,self.task.n,self.task.n,3,12)
                    names=('position_m','rotation_rad','linear_velocity_m_s','angular_velocity_rad_s',
                           'joint_position_rad','joint_velocity_rad_s','joint_acceleration_rad_s2',
                           'computed_torque_nm','base_contact_force_n','foot_contact_force_n')
                    for name,part in zip(names,physical_error.detach().split(widths,-1)):
                        record(diagnostics,'WorldModel/error_rms/'+name,part[valid.bool()],mode='rms')
            grad=optimize(loss,self.opt_w,self.world.parameters(),a.max_grad_norm)
            self.world_updates+=1
            record(diagnostics,'world_loss',loss/m.world_window,enabled=enabled)
            record(diagnostics,'world_grad',grad,enabled=enabled)
            if enabled: record(diagnostics,'WorldModel/grad_clip_fraction',grad>a.max_grad_norm)
        return diagnostics.drain()

    def imagine(self):
        a=self.c.algorithm; m=a.model
        diagnostics=RolloutMetrics(); enabled=self.diagnostics_enabled
        b=self.replay.sample(m.imagination_batch)
        if b is None: return {}
        s=b['s0'][0]; clock=b['clock'][0]; prev=b['previous'][0]
        ctx=b['context'][0]; tracking=b['tracking0'][0]
        obs=b['actor'][0]; cx=b['critic'][0]
        history_state = {
            group:b[group+'_history'][0]
            for group in ('actor','critic') if group+'_history' in b
        }
        for module in (self.world,self.critic):
            module.requires_grad_(False)
        try:
            survival=s.new_ones(len(s)); objective=s.new_zeros(len(s))
            critic_inputs=[]; rewards=[]; continuations=[]; timeouts=[]
            if enabled:
                effective_steps=torch.zeros_like(survival)
                reward_return=torch.zeros_like(survival)
                bootstrap_return=torch.zeros_like(survival)
            for t in range(m.imagination_horizon):
                critic_inputs.append(cx.detach())
                act=self.actor(obs)
                previous_qd=self.task.unpack(s)[5]
                s=self.world.step(s,act,ctx,clock); clock=self.task.advance(clock)
                reward,tracking,failed,_=self.task.reward(s,clock,act,prev,previous_joint_velocity=previous_qd)
                cont=self.task.survival(s,clock)
                # Time/clip limits bootstrap from their physical next state,
                # then cut the imagined episode just as PPO cuts GAE.
                timeout=self.task.truncated(clock)
                obs,cx1,history_state=self.task.observations(
                    s,clock,act,ctx,tracking,history_state=history_state,
                    advance_history=True,return_history=True)
                reward_term=(a.gamma**t)*survival*reward
                bootstrap_term=(a.gamma**(t+1))*survival*cont*timeout*self.critic(cx1).squeeze(-1)
                objective=objective+reward_term
                objective=objective+bootstrap_term
                if enabled:
                    effective_steps+=survival.detach()
                    reward_return+=reward_term.detach(); bootstrap_return+=bootstrap_term.detach()
                    record(diagnostics,'Imagination/reward_per_step',reward)
                    record(diagnostics,'Imagination/hard_failure_fraction',failed)
                    record(diagnostics,'Imagination/soft_continuation',cont)
                    record(diagnostics,'Imagination/timeout_fraction',timeout)
                    record(diagnostics,f'Imagination/horizon_{t+1}/survival',survival*cont*(~timeout))
                    record(diagnostics,'Policy/action_mean_abs',act.abs())
                survival=survival*cont*(~timeout)
                rewards.append(reward.detach()); continuations.append(cont.detach())
                timeouts.append(timeout); prev=history_value(act,self.c.action)
                cx=cx1
            lastcx=cx
            critic_inputs.append(lastcx.detach())
            final_bootstrap=a.gamma**m.imagination_horizon*survival*self.critic(lastcx).squeeze(-1)
            objective=objective+final_bootstrap
            if enabled:
                bootstrap_return+=final_bootstrap.detach()
                record(diagnostics,'Imagination/discounted_reward_return',reward_return)
                record(diagnostics,'Imagination/bootstrap_return',bootstrap_return)
                record(diagnostics,'Imagination/effective_steps',effective_steps)
                record(diagnostics,'Imagination/objective',objective)
            loss=-objective.mean()
            grad=optimize(loss,self.opt_a,self.actor.parameters(),a.max_grad_norm)
            self.actor_updates+=1
        finally:
            self.world.requires_grad_(True); self.critic.requires_grad_(True)
        with torch.no_grad():
            X=torch.stack(critic_inputs)
            self.critic.norm.update(X)
            V=self.critic(X).squeeze(-1); ret=V[-1]; targets=[]
            for t in reversed(range(len(rewards))):
                bootstrap=torch.where(timeouts[t],V[t+1],(1-a.lam)*V[t+1]+a.lam*ret)
                ret=rewards[t]+a.gamma*continuations[t]*bootstrap
                targets.append(ret)
            Y=torch.stack(targets[::-1]).flatten(); xf=X[:-1].flatten(0,1)
        value_diagnostics(diagnostics,V[:-1].flatten(),Y,enabled=enabled)
        value_loss=(self.critic(xf).squeeze(-1)-Y).square().mean()
        vg=optimize(value_loss,self.opt_v,self.critic.parameters(),a.max_grad_norm)
        self.critic_updates+=1
        if enabled:
            for name,value in dict(actor_loss=loss,actor_grad=grad,value_loss=value_loss,
                               critic_grad=vg,imagined_survival=survival,
                               **{'Policy/actor_grad_clip_fraction':grad>a.max_grad_norm,
                                  'Policy/critic_grad_clip_fraction':vg>a.max_grad_norm}).items():
                record(diagnostics,name,value)
        return diagnostics.drain()

    def model_step(self,transition,vector_steps):
        self.replay.add(**transition)
        with torch.no_grad(): self.actor.norm.update(transition['actor'])
        if vector_steps < self.c.algorithm.model.warmup_steps: return {}
        metrics=self.fit_world()
        if self.world_updates > self.c.algorithm.model.world_only_updates:
            metrics.update(self.imagine())
        return metrics

    def observe_real_transition(self, transition, vector_steps):
        """Feed one backend-neutral real transition into this learner's update route."""
        odometry_metrics=self._observe_odometry(transition)
        schedule_metrics=self._input_schedule_metrics()
        if self.world is not None:
            self._iteration_metrics=self.model_step(transition,vector_steps)
            self._iteration_metrics.update(odometry_metrics)
            self._iteration_metrics.update(schedule_metrics)
            self.real_vector_steps += 1
            return self._iteration_metrics
        self._rollout.append(transition)
        self.real_vector_steps += 1
        return {**odometry_metrics,**schedule_metrics}

    def finish_iteration(self):
        """Complete the learner-specific update boundary for one shared iteration."""
        if self.world is not None:
            self._iteration_metrics={}
            return {}
        if not self._rollout:
            raise ValueError("Cannot update PPO from an empty real rollout")
        rollout,self._rollout=self._rollout,[]
        return self.ppo(rollout)

    def training_state(self):
        state=dict(networks=self.state_dict(),actor_optimizer=self.opt_a.state_dict(),
            critic_optimizer=self.opt_v.state_dict(),world_optimizer=None if self.opt_w is None else self.opt_w.state_dict(),
            replay=None if self.replay is None else self.replay.state_dict(),
            counters=dict(world_updates=self.world_updates,actor_updates=self.actor_updates,
                critic_updates=self.critic_updates,real_vector_steps=self.real_vector_steps))
        if self.odometry is not None:
            state['odometry_estimator']=self.odometry.estimator.state_dict()
            state['odometry_optimizer']=self.odometry.optimizer.state_dict()
            state['input_schedule']=self.input_schedule.state_dict()
        return state

    def restore(self,state):
        self.load_state_dict(state['networks']); self.opt_a.load_state_dict(state['actor_optimizer'])
        self.opt_v.load_state_dict(state['critic_optimizer'])
        if self.world is not None:
            self.opt_w.load_state_dict(state['world_optimizer']); self.replay.load_state_dict(state['replay'])
        if self.odometry is not None:
            if 'odometry_estimator' not in state or 'odometry_optimizer' not in state:
                raise ValueError('Checkpoint lacks supervised-odometry estimator or optimizer state')
            self.odometry.estimator.load_state_dict(state['odometry_estimator'])
            self.odometry.optimizer.load_state_dict(state['odometry_optimizer'])
            if 'input_schedule' not in state:
                raise ValueError('Checkpoint lacks predicted-input schedule state')
            self.input_schedule.load_state_dict(state['input_schedule'])
        elif 'odometry_estimator' in state or 'odometry_optimizer' in state:
            raise ValueError('Checkpoint has supervised-odometry state but configuration disables odometry')
        for k,v in state['counters'].items(): setattr(self,k,v)
