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
        self.policy_gradient=False
        self._pending_odometry_context=None
        if c.algorithm.odometry.enabled:
            if odometry_layout is None:
                raise ValueError('Enabled supervised odometry requires the resolved actor observation layout')
            from rl_infra.learning.algorithm.supermimic.odometry import SupervisedOdometry
            settings=c.algorithm.odometry
            self.policy_gradient=settings.policy_gradient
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
    def policy_observation(self, observations, state, clock, backend, *,
                           previous_action=None):
        """Select and hold each episode's tracking-error source before acting."""
        if self.input_schedule is None:
            return observations
        from rl_infra.environment.robot.state import RobotState
        from rl_infra.learning.algorithm.supermimic.odometry import odometry_features

        physical = RobotState.from_tensor(state, self.task.n)
        fresh = clock[:, 2] == 0
        selection = self.input_schedule.select(
            fresh, vector_steps=self.real_vector_steps)
        self._schedule_selection = selection
        ids = fresh.nonzero(as_tuple=False).flatten()
        if ids.numel():
            self.odometry.integrator.reset(
                ids, physical.root_position_w[ids, :2])
            if previous_action is None:
                previous_action = torch.zeros(
                    self.c.train.num_envs, self.task.n, device=state.device)
            features = odometry_features(
                observations["policy"], previous_action, self.task.n,
                actor_layout=self.odometry_layout)
            self.odometry.history[ids] = features[ids, None].expand(
                -1, self.odometry.history_length, -1)
        predicted_position = (
            self.odometry.integrator.origin_xy
            + self.odometry.integrator.displacement
        )
        selected_position = torch.where(
            selection.predicted[:, None],
            predicted_position,
            physical.root_position_w[:, :2],
        )
        policy_displacement_before = self.odometry.integrator.displacement.clone()
        policy_yaw = torch.zeros_like(self.odometry.trajectory_coordinate_count)
        policy_valid = torch.zeros_like(fresh)
        for index, records in enumerate(self.odometry.sequences):
            if not fresh[index] and records:
                policy_displacement_before[index] = records[-1]["predicted_before"]
                policy_yaw[index] = records[-1]["yaw"]
                policy_valid[index] = True
        self._pending_odometry_context = {
            "odometry_history": self.odometry.history.detach().clone(),
            "odometry_origin": self.odometry.integrator.origin_xy.detach().clone(),
            "odometry_displacement": self.odometry.integrator.displacement.detach().clone(),
            "odometry_predicted": selection.predicted.detach().clone(),
            "odometry_selected_position": selected_position.detach().clone(),
            "odometry_policy_displacement_before": policy_displacement_before.detach().clone(),
            "odometry_policy_yaw": policy_yaw.detach().clone(),
            "odometry_policy_valid": policy_valid.detach().clone(),
            "odometry_policy_history": self.odometry.history.detach().clone(),
        }
        if not selection.predicted.any():
            return observations
        return backend.with_tracking_position(observations, selected_position)

    def _shift_tracking_position(self, observations, state, delta_xy):
        """Shift the actor XY tracking error by a world-frame position delta."""
        from rl_infra.environment.robot.state import RobotState

        terms = {
            term["name"]: term for term in self.odometry_layout["terms"]
        }
        position = terms.get("reference_base_position_error_xy")
        yaw_error = terms.get("reference_yaw_error_sincos")
        if position is None or yaw_error is None:
            raise ValueError(
                "Policy-gradient odometry requires reference yaw and XY tracking fields"
            )
        actor = observations
        physical = RobotState.from_tensor(state, self.task.n)
        w, x, y, z = physical.root_orientation_wxyz.unbind(-1)
        actual_yaw = torch.atan2(
            2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
        yaw_start = yaw_error["offset"]
        reference_yaw_error = torch.atan2(
            actor[..., yaw_start], actor[..., yaw_start + 1])
        heading = actual_yaw + reference_yaw_error
        cosine, sine = heading.cos(), heading.sin()
        delta = delta_xy
        offset = torch.stack(
            (cosine * delta[..., 0] + sine * delta[..., 1],
             -sine * delta[..., 0] + cosine * delta[..., 1]),
            dim=-1,
        )
        start = position["offset"]
        return torch.cat(
            (
                actor[..., :start],
                actor[..., start : start + 2] + offset,
                actor[..., start + 2 :],
            ),
            dim=-1,
        )

    def _with_estimated_tracking_position(self, observations, state, position_xy):
        from rl_infra.environment.robot.state import RobotState

        physical = RobotState.from_tensor(state, self.task.n)
        return self._shift_tracking_position(
            observations, state, position_xy - physical.root_position_w[..., :2])

    def _advance_imagined_odometry(self, state, actor, previous, history,
                                   displacement, origin, predicted):
        """Advance a private imagined estimate; never mutates real-episode state."""
        from rl_infra.learning.algorithm.supermimic.odometry import odometry_features
        from rl_infra.environment.robot.state import RobotState

        feature = odometry_features(
            actor, previous, self.task.n, actor_layout=self.odometry_layout)
        history = torch.cat((history[:, 1:], feature[:, None]), dim=1)
        velocity = self.odometry.estimator(history)
        if not self.policy_gradient:
            velocity = velocity.detach()
        physical = RobotState.from_tensor(state, self.task.n)
        w, x, y, z = physical.root_orientation_wxyz.unbind(-1)
        yaw = torch.atan2(
            2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
        cosine, sine = yaw.cos(), yaw.sin()
        world_velocity = torch.stack(
            (cosine * velocity[:, 0] - sine * velocity[:, 1],
             sine * velocity[:, 0] + cosine * velocity[:, 1]),
            dim=-1,
        )
        displacement = displacement + world_velocity * (
            self.c.sim.physics_dt * self.c.sim.control_substeps)
        estimated_position = origin + displacement
        return history, displacement, torch.where(
            predicted[:, None], estimated_position,
            physical.root_position_w[..., :2])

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
        if self.odometry is not None:
            required = {
                "odometry_history", "odometry_origin",
                "odometry_displacement", "odometry_predicted",
                "odometry_selected_position", "odometry_policy_history",
                "odometry_policy_displacement_before", "odometry_policy_yaw",
                "odometry_policy_valid",
            }
            missing = required - b.keys()
            if missing:
                raise ValueError(
                    "Replay lacks imagined odometry start state: "
                    + ", ".join(sorted(missing))
                )
            odometry_history = b["odometry_history"][0]
            odometry_origin = b["odometry_origin"][0]
            odometry_displacement = b["odometry_displacement"][0]
            odometry_predicted = b["odometry_predicted"][0].bool()
            selected_position = b["odometry_selected_position"][0]
            policy_history = b["odometry_policy_history"][0]
            policy_displacement_before = b[
                "odometry_policy_displacement_before"][0]
            policy_yaw = b["odometry_policy_yaw"][0]
            policy_valid = b["odometry_policy_valid"][0].bool()
            if self.policy_gradient and odometry_predicted.any():
                velocity = self.odometry.estimator(policy_history)
                cosine, sine = policy_yaw.cos(), policy_yaw.sin()
                world_velocity = torch.stack(
                    (cosine * velocity[:, 0] - sine * velocity[:, 1],
                     sine * velocity[:, 0] + cosine * velocity[:, 1]),
                    dim=-1,
                )
                candidate_position = odometry_origin + policy_displacement_before + (
                    world_velocity
                    * (self.c.sim.physics_dt * self.c.sim.control_substeps)
                )
                delta = candidate_position - candidate_position.detach()
                active = odometry_predicted & policy_valid
                delta = torch.where(active[:, None], delta, torch.zeros_like(delta))
                obs = self._shift_tracking_position(obs, s, delta)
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
            self.opt_a.zero_grad(set_to_none=True)
            if self.odometry is not None:
                self.odometry.optimizer.zero_grad(set_to_none=True)
            for t in range(m.imagination_horizon):
                critic_inputs.append(cx.detach())
                act=self.actor(obs)
                previous_qd=self.task.unpack(s)[5]
                odometry_state, odometry_actor, odometry_previous = s, obs, prev
                s=self.world.step(s,act,ctx,clock); clock=self.task.advance(clock)
                reward,tracking,failed,_=self.task.reward(s,clock,act,prev,previous_joint_velocity=previous_qd)
                cont=self.task.survival(s,clock)
                # Time/clip limits bootstrap from their physical next state,
                # then cut the imagined episode just as PPO cuts GAE.
                timeout=self.task.truncated(clock)
                obs,cx1,history_state=self.task.observations(
                    s,clock,act,ctx,tracking,history_state=history_state,
                    advance_history=True,return_history=True)
                if self.odometry is not None:
                    (odometry_history, odometry_displacement,
                     estimated_position) = self._advance_imagined_odometry(
                        odometry_state,
                        odometry_actor,
                        odometry_previous,
                        odometry_history,
                        odometry_displacement,
                        odometry_origin,
                        odometry_predicted,
                    )
                    if odometry_predicted.any():
                        obs = self._with_estimated_tracking_position(
                            obs, s, estimated_position)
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
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite imagined policy objective")
            loss.backward()
            grad=nn.utils.clip_grad_norm_(
                self.actor.parameters(), a.max_grad_norm, error_if_nonfinite=True)
            self.opt_a.step()
            if self.odometry is not None and self.policy_gradient:
                nn.utils.clip_grad_norm_(
                    self.odometry.estimator.parameters(),
                    a.max_grad_norm,
                    error_if_nonfinite=True,
                )
                self.odometry.optimizer.step()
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
        if self.odometry is not None:
            context = self._pending_odometry_context
            self._pending_odometry_context = None
            if context is None:
                selection = self._schedule_selection
                context = {
                    "odometry_history": self.odometry.history.detach().clone(),
                    "odometry_origin": self.odometry.integrator.origin_xy.detach().clone(),
                    "odometry_displacement": self.odometry.integrator.displacement.detach().clone(),
                    "odometry_predicted": (
                        torch.zeros(self.c.train.num_envs, dtype=torch.bool,
                                    device=self.odometry.device)
                        if selection is None else selection.predicted.detach().clone()
                    ),
                    "odometry_selected_position": transition["s0"][:, :2].detach().clone(),
                    "odometry_policy_history": self.odometry.history.detach().clone(),
                    "odometry_policy_displacement_before": self.odometry.integrator.displacement.detach().clone(),
                    "odometry_policy_yaw": torch.zeros(
                        self.c.train.num_envs, device=self.odometry.device),
                    "odometry_policy_valid": torch.zeros(
                        self.c.train.num_envs, dtype=torch.bool,
                        device=self.odometry.device),
                }
            transition.update(context)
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
            from omegaconf import OmegaConf
            state['odometry_configuration']=OmegaConf.to_container(self.c.algorithm.odometry, resolve=True)
            state['odometry_estimator']=self.odometry.estimator.state_dict()
            state['odometry_optimizer']=self.odometry.optimizer.state_dict()
            state['input_schedule']=self.input_schedule.state_dict()
        return state

    def restore(self,state):
        # Reject incompatible estimator recipes before mutating any learning state.
        if self.odometry is not None:
            from omegaconf import OmegaConf
            if state.get('odometry_configuration') != OmegaConf.to_container(self.c.algorithm.odometry, resolve=True):
                raise ValueError('odometry configuration missing or incompatible')
            for key in ('odometry_estimator', 'odometry_optimizer', 'input_schedule'):
                if key not in state:
                    raise ValueError(f'Checkpoint lacks odometry state: {key}')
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
            # Resume resets the simulator; discard all old episode-local state.
            self.input_schedule.predicted.zero_()
            self.odometry.history.zero_()
            self.odometry.integrator.origin_xy.zero_()
            self.odometry.integrator.displacement = torch.zeros_like(self.odometry.integrator.displacement)
            self.odometry.sequences = [[] for _ in range(self.c.train.num_envs)]
            self.odometry.trajectory_squared_error.zero_()
            self.odometry.trajectory_coordinate_count.zero_()
            self._pending_odometry_context = None
            self._schedule_selection = None
            self._rollout = []
            self._iteration_metrics = {}
        elif 'odometry_estimator' in state or 'odometry_optimizer' in state:
            raise ValueError('Checkpoint has supervised-odometry state but configuration disables odometry')
        for k,v in state['counters'].items(): setattr(self,k,v)
