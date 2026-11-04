"""Bounded actor-action diagnostics; not an independent generalization benchmark.

Extends the recorded-action diagnostic in HoloMotion f52dd81 without changing
training. Physical states after termination are never treated as valid targets.
"""
import torch

from rl_infra.environment.task.reference_tracking.mdp import normalize_xi, unflatten_state


def action_statistics(actions, clip, valid=None):
    """Actions are [time, trajectory, joint]; optional validity is [time, trajectory]."""
    if valid is None:
        valid = torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device)
    selected = actions[valid]
    if not selected.numel():
        return {'available': False, 'valid_action_vectors': 0}
    if not torch.isfinite(selected).all():
        raise FloatingPointError('Nonfinite diagnostic actions')
    outside = actions.abs() > clip
    trajectories = valid.any(0)
    return dict(available=True,valid_action_vectors=int(valid.sum()),
                abs_max=float(selected.abs().max()),abs_p99=float(torch.quantile(selected.abs().flatten(),.99)),
                outside_element_fraction=float((selected.abs()>clip).float().mean()),
                outside_trajectory_fraction=float((outside.any(-1)&valid).any(0)[trajectories].float().mean()),
                mean_absolute_clipping_delta=float((selected-selected.clamp(-clip,clip)).abs().mean()))


@torch.no_grad()
def paired_rollout(learner, env, frames, *, horizon, mode, seed, observation_noise=True):
    """Use the same action sequence in WM and physics, with two feedback sources."""
    if mode not in ('physical_policy_recorded_actions','imagined_policy_open_loop'):
        raise ValueError('Unknown paired diagnostic mode')
    if horizon < 1 or (frames+horizon > learner.motion.clip_end[learner.motion.clip_id[frames]]).any():
        raise ValueError('Diagnostic starts must have a complete reference horizon')
    motion, mdp = learner.motion, learner.mdp
    device = frames.device
    generator = torch.Generator(device=device).manual_seed(seed)
    env.done_eval.zero_()
    env.failed_eval.zero_()
    env.reset(torch.arange(env.N,device=device),frames=frames)
    state = tuple(value.clone() for value in env.state())
    context, previous = env.xi.clone(), env.a_prev.clone()
    frame = frames.clone()
    def noisy(obs):
        if not observation_noise:
            return obs
        noise = torch.rand(obs.shape,device=device,generator=generator)*2-1
        return obs+noise*mdp.obs_noise
    first = noisy(mdp.obs(state,previous,context,frame))
    imagined_history = first[:,None].repeat(1,learner.Hh,1)
    physical_history = imagined_history.clone()
    survival = torch.ones(env.N,device=device)
    physical_return = torch.zeros_like(survival)
    predicted_return = torch.zeros_like(survival)
    actions, valid_steps, errors, alive_steps, returns = [], [], [], [], []
    for step in range(horizon):
        active = ~env.done_eval
        history = physical_history if mode == 'physical_policy_recorded_actions' else imagined_history
        raw = learner.pi(history,motion.goal(frame,learner.K))
        if not torch.isfinite(raw).all():
            raise FloatingPointError('Nonfinite actor action; physical diagnostic stopped')
        transition = env.step(raw)
        wm_action = transition['a'] if mode == 'physical_policy_recorded_actions' else raw
        clip = getattr(mdp, 'imagination_action_clip', None)
        if clip is not None:
            wm_action = wm_action.clamp(-clip, clip)
        next_state = learner.wm.step(state,mdp.world_action(wm_action,frame,context),normalize_xi(context))
        if not all(torch.isfinite(value).all() for value in next_state):
            raise FloatingPointError('Nonfinite imagined state; diagnostic rejected')
        frame += 1
        reward_context = {} if getattr(mdp, 'zest_reward', None) is None else dict(previous_state=state, context=context)
        reward = mdp.reward(next_state,frame,wm_action,previous, **reward_context)
        done = mdp.soft_termination(next_state,frame,
            tz=learner.args.height_temperature,tt=learner.args.tilt_temperature)
        predicted_return += survival*reward
        physical_return += torch.where(active,transition['r'],0.)
        survival *= 1-done
        error = learner.wm.state_error(next_state,unflatten_state(transition['s1']))
        actions.append(raw.clone())
        valid_steps.append(active.clone())
        errors.append(error.clone())
        alive_steps.append(survival.clone())
        returns.append((predicted_return.clone(),physical_return.clone()))
        # Couple observation noise between branches; action noise is absent.
        obs_i = mdp.obs(next_state,wm_action,context,frame)
        obs_p = mdp.obs(env.state(),env.a_prev,env.xi,env.f)
        noise = noisy(torch.zeros_like(obs_i))
        imagined_history = torch.cat((imagined_history[:,1:],(obs_i+noise)[:,None]),1)
        physical_history = torch.cat((physical_history[:,1:],(obs_p+noise)[:,None]),1)
        state, previous = next_state, wm_action
    actions, valid = torch.stack(actions), torch.stack(valid_steps)
    summaries = []
    for length in sorted({1,min(8,horizon),min(24,horizon),horizon}):
        index = length-1
        mask = valid[index]
        predicted, actual = returns[index]
        row = dict(horizon=length,valid_state_pairs=int(mask.sum()),
                   physical_mean_normalized_return=float((actual/(.1*length)).mean()),
                   predicted_mean_normalized_return=float((predicted/(.1*length)).mean()),
                   normalized_return_mae=float(((predicted-actual)/(.1*length)).abs().mean()),
                   mean_predicted_survival=float(alive_steps[index].mean()))
        if mask.any():
            e = errors[index][mask]
            row.update(root_position_component_rmse_m=float(e[:,:3].square().mean().sqrt()),
                       root_orientation_angle_rmse_rad=float(e[:,3:6].square().sum(-1).mean().sqrt()),
                       joint_position_component_rmse_rad=float(e[:,12:41].square().mean().sqrt()))
        summaries.append(row)
    return dict(mode=mode,seed=seed,horizon=horizon,trajectories=env.N,
                observation_noise=observation_noise,action_exploration_noise=False,
                action_statistics_all_rollout_steps=action_statistics(actions,env.execution_clip),
                action_statistics_physical_valid_prefix=action_statistics(actions,env.execution_clip,valid),
                state_errors_scope='Physical valid prefix including terminal transition only; no post-reset targets',
                return_scope='Undiscounted fixed horizon; physical failure tail zero; model return uses soft survival',
                steps=summaries,physics_status=env.status_summary())
