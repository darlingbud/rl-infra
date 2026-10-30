"""Separate simulator PPO and differentiable model-based Go2 updates.

SuperMimic keeps source mechanics (windowed model fitting, frozen differentiable
model/value rollout, survival weights, imagined lambda-return value targets).
The Go2 state, auxiliary sensors and single-frame MLP are explicit adaptations.
"""
import torch
from torch import nn
from torch.distributions import Normal
from rl_infra.learning.runtime.go2.networks import ScalarNet,Dynamics
from rl_infra.learning.runtime.go2.replay import Replay
from rl_infra.learning.algorithm.reference_ppo.learner import generalized_advantage


def optimize(loss,optimizer,parameters,limit):
    parameters=list(parameters)
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
    optimizer.zero_grad(set_to_none=True); loss.backward()
    norm=nn.utils.clip_grad_norm_(parameters,limit,error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


class Learner(nn.Module):
    def __init__(self,task,actor_dim,critic_dim,c,device):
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
        self.world_updates=0; self.actor_updates=0; self.critic_updates=0

    def distribution(self,obs):
        return Normal(self.actor(obs),self.c.network.init_noise_std)

    @torch.no_grad()
    def act(self,obs):
        dist=self.distribution(obs)
        action=dist.sample()
        return action,dist.log_prob(action).sum(-1)

    def ppo(self,rollout):
        c=self.c; a=c.algorithm
        fields={k:torch.stack([r[k] for r in rollout]) for k in rollout[0]}
        with torch.no_grad():
            values=self.critic(fields['critic']).squeeze(-1)
            nxt=self.critic(fields['next_critic']).squeeze(-1)
            adv,targets=generalized_advantage(fields['reward'],values,nxt,fields['terminated'],
                                              fields['ended'],a.gamma,a.lam)
            adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-8)
        # Statistics remain fixed during the entire PPO ratio update. Refresh
        # after updating, matching the observations' stored old log likelihoods.
        x=fields['actor'].flatten(0,1); cx=fields['critic'].flatten(0,1)
        actions=fields['action'].flatten(0,1); oldlog=fields['logp'].flatten()
        adv=adv.flatten(); targets=targets.flatten(); oldvalue=values.flatten()
        metrics={}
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
                metrics=dict(actor_loss=float(policy.detach()),value_loss=float(vl.detach()),
                    actor_grad=optimize(policy,self.opt_a,self.actor.parameters(),a.max_grad_norm),
                    critic_grad=optimize(vl,self.opt_v,self.critic.parameters(),a.max_grad_norm))
                self.actor_updates+=1; self.critic_updates+=1
        with torch.no_grad():
            self.actor.norm.update(x); self.critic.norm.update(cx)
        return metrics

    def fit_world(self):
        a=self.c.algorithm; m=a.model; metrics={}
        for _ in range(m.world_batches):
            b=self.replay.sample(m.world_batch,m.world_window)
            if b is None: return metrics
            with torch.no_grad():
                self.world.in_norm.update(self.world.inputs(b['s0'].flatten(0,1),b['action'].flatten(0,1),b['context'].flatten(0,1),b['clock'].flatten(0,1)))
                self.world.out_norm.update(self.world.targets(b['s0'].flatten(0,1),b['s1'].flatten(0,1)))
            state=b['s0'][0]; loss=0
            for t in range(m.world_window):
                state=self.world.step(state,b['action'][t],b['context'][t],b['clock'][t])
                error=self.world.error(state,b['s1'][t])/self.world.scale()
                loss=loss+error.square().mean()/m.world_window
            grad=optimize(loss,self.opt_w,self.world.parameters(),a.max_grad_norm)
            self.world_updates+=1
            metrics=dict(world_loss=float(loss.detach()),world_grad=grad)
        return metrics

    def imagine(self):
        a=self.c.algorithm; m=a.model
        b=self.replay.sample(m.imagination_batch)
        if b is None: return {}
        s=b['s0'][0]; clock=b['clock'][0]; prev=b['previous'][0]
        ctx=b['context'][0]; tracking=b['tracking0'][0]
        for module in (self.world,self.critic):
            module.requires_grad_(False)
        try:
            survival=s.new_ones(len(s)); objective=s.new_zeros(len(s))
            critic_inputs=[]; rewards=[]; continuations=[]; timeouts=[]
            for t in range(m.imagination_horizon):
                obs,cx=self.task.observations(s,clock,prev,ctx,tracking)
                critic_inputs.append(cx.detach())
                act=self.actor(obs)
                s=self.world.step(s,act,ctx,clock); clock=self.task.advance(clock)
                reward,tracking,_,_=self.task.reward(s,clock,act,prev)
                cont=self.task.survival(s,clock)
                # Time/clip limits bootstrap from their physical next state,
                # then cut the imagined episode just as PPO cuts GAE.
                timeout=self.task.truncated(clock)
                _,cx1=self.task.observations(s,clock,act,ctx,tracking)
                objective=objective+(a.gamma**t)*survival*reward
                objective=objective+(a.gamma**(t+1))*survival*cont*timeout*self.critic(cx1).squeeze(-1)
                survival=survival*cont*(~timeout)
                rewards.append(reward.detach()); continuations.append(cont.detach())
                timeouts.append(timeout); prev=act
            _,lastcx=self.task.observations(s,clock,prev,ctx,tracking)
            critic_inputs.append(lastcx.detach())
            objective=objective+a.gamma**m.imagination_horizon*survival*self.critic(lastcx).squeeze(-1)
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
        value_loss=(self.critic(xf).squeeze(-1)-Y).square().mean()
        vg=optimize(value_loss,self.opt_v,self.critic.parameters(),a.max_grad_norm)
        self.critic_updates+=1
        return dict(actor_loss=float(loss.detach()),actor_grad=grad,value_loss=float(value_loss.detach()),
                    critic_grad=vg,imagined_survival=float(survival.detach().mean()))

    def model_step(self,transition,vector_steps):
        self.replay.add(**transition)
        with torch.no_grad(): self.actor.norm.update(transition['actor'])
        if vector_steps < self.c.algorithm.model.warmup_steps: return {}
        metrics=self.fit_world()
        if self.world_updates > self.c.algorithm.model.world_only_updates:
            metrics.update(self.imagine())
        return metrics

    def training_state(self):
        return dict(networks=self.state_dict(),actor_optimizer=self.opt_a.state_dict(),
            critic_optimizer=self.opt_v.state_dict(),world_optimizer=None if self.opt_w is None else self.opt_w.state_dict(),
            replay=None if self.replay is None else self.replay.state_dict(),
            counters=dict(world_updates=self.world_updates,actor_updates=self.actor_updates,critic_updates=self.critic_updates))

    def restore(self,state):
        self.load_state_dict(state['networks']); self.opt_a.load_state_dict(state['actor_optimizer'])
        self.opt_v.load_state_dict(state['critic_optimizer'])
        if self.world is not None:
            self.opt_w.load_state_dict(state['world_optimizer']); self.replay.load_state_dict(state['replay'])
        for k,v in state['counters'].items(): setattr(self,k,v)
