"""Shared physical collection with independent reference optimization loops.

The CLI invokes this lifecycle after explicit resource/configuration checks.
Only MuJoCo Warp is implemented here; no other backend is substituted.
"""
import copy
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import math
from pathlib import Path
import random
import time


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def check_runtime(c):
    import torch
    from .tracking_metrics import transition_tracking_errors
    if c.sim.backend != 'mujoco_warp':
        try:
            installed = version('isaacsim')
        except PackageNotFoundError:
            installed = 'not installed'
        raise ValueError(f'Isaac PhysX tracking lifecycle is unqualified: installed Isaac Sim {installed}; source uses 5.0 / Isaac Lab 2.2. No backend fallback is permitted')
    expected = {'mujoco':'3.16.0','mujoco-warp':'3.16.0','warp-lang':'1.18.0'}
    for name, required in expected.items():
        try:
            installed = version(name)
        except PackageNotFoundError:
            raise ValueError(f'{name}=={required} is required in the isolated tracking environment') from None
        if installed != required:
            raise ValueError(f'{name} version {installed} is unqualified; source contract requires {required}')
    if not c.machine.device.startswith('cuda') or not torch.cuda.is_available():
        raise ValueError('MuJoCo Warp tracking requires an accessible CUDA GPU')
    return {name:version(name) for name in expected} | {'torch':str(torch.__version__),
            'device':torch.cuda.get_device_name(c.machine.device)}


def _history(history, observation, fresh):
    import torch
    from .tracking_metrics import transition_tracking_errors
    return torch.where(fresh[:,None,None],observation[:,None].expand_as(history),
                       torch.cat((history[:,1:],observation[:,None]),1))


def evaluate(c, model, motion, mdp, policy):
    """Independent physical worlds, complete planned denominators and RNG isolation."""
    import torch
    from .tracking_metrics import transition_tracking_errors
    from rl_infra.backends.mujoco_warp.tracking import WarpTrackingBackend
    from rl_infra.environment.task.reference_tracking.mdp import MAX_STEP_REWARD
    from rl_infra.environment.task.reference_tracking.mdp import unflatten_state
    device = c.machine.device
    # Include construction and resets inside the fork: these also draw RNG.
    with torch.random.fork_rng(devices=[torch.device(device).index or 0]), torch.no_grad():
        torch.manual_seed(c.train.seed+1000003)
        env = WarpTrackingBackend(model,motion,mdp,len(motion.names),device=device,
            evaluation=True,gamma=c.algorithm.gamma,capture_graph=c.execution.capture_graph,
            control_substeps=c.sim.control_substeps,execution_clip=c.action.clip)
        env.reset(torch.arange(env.N,device=device),frames=motion.clip_start)
        history = torch.zeros(env.N,c.observation.history_length,mdp.obs_dim,device=device)
        returns = torch.zeros(env.N,device=device)
        executed = torch.zeros(env.N,device=device,dtype=torch.long)
        root_error_sum = torch.zeros_like(returns)
        body_error_sum = torch.zeros_like(returns)
        tracking_sums = {}
        for _ in range(int(motion.clip_len.max())-1):
            active = ~env.done_eval
            if not active.any(): break
            observation = mdp.obs(env.state(),env.a_prev,env.xi,env.f)
            history = _history(history,observation,env.ep_step == 0)
            action = policy(history,motion.goal(env.f,c.observation.future_frames))
            transition = env.step(action)
            for key,value in transition_tracking_errors(mdp,transition).items():
                tracking_sums[key] = tracking_sums.get(key,torch.zeros_like(returns)) + torch.where(active,value,0.)
            returns += torch.where(active,transition['r'],0.)
            executed += active
            state = unflatten_state(transition['s1'])
            root_error = (state[0]-motion.root_p[env.f]).norm(dim=-1)
            body_error = (mdp.kin.forward(*state)[0]-motion.body_p[env.f]).norm(dim=-1).mean(-1)
            root_error_sum += torch.where(active,root_error,0.)
            body_error_sum += torch.where(active,body_error,0.)
        planned = motion.clip_len-1
        max_step_reward = getattr(mdp, "max_step_reward", MAX_STEP_REWARD)
        scores = returns/(planned*max_step_reward)
        completed = (executed == planned) & ~env.failed_eval
        result = {'names':motion.names,'normalized_return':float(scores.mean()),
                  'completed_clip_fraction':float(completed.float().mean()),
                  'per_clip_scores':scores.tolist(),'executed_transitions':executed.tolist(),
                  'planned_transitions':planned.tolist(),'failed_clips':int(env.failed_eval.sum()),
                  'complete':bool(env.done_eval.all()),'physics_status':env.status_summary()}
        result['tracking_semantics'] = 'physical_tracking_v1'
        result['tracking'] = {key:float((value/executed.clamp_min(1)).mean()) for key,value in tracking_sums.items()}
        result.update(
            scope='Training-set benchmark; deterministic complete clips starting at frame zero',
            evaluation_protocol={'mode':('rl_infra_go2_warp_execution_clip_v1' if c.robot.name == 'go2_12dof_reference' else 'rl_infra_g1_warp_execution_clip_v1'),
                                 'action_clip':float(c.action.clip),
                                 'holomotion_native_action_clip':None},
            reward_denominator=f'{max_step_reward:g} multiplied by full planned transitions, including unexecuted failure tails',
            reward_kind=c.reward.kind, max_step_reward=max_step_reward,
            frame_weighted_normalized_return=float(returns.sum()/(max_step_reward*planned.sum())),
            evaluated_clips=env.N,observation_noise=False,reset_noise=False,
            domain_randomization=False,foot_friction=1.0,control_interval_s=float(c.sim.control_dt),
            clips=[dict(name=name,normalized_return=float(scores[i]),total_reward=float(returns[i]),
                        failed=bool(env.failed_eval[i]),planned_steps=int(planned[i]),
                        executed_steps=int(executed[i]),
                        tracking={key:float(value[i]/executed[i].clamp_min(1)) for key,value in tracking_sums.items()},
                        mean_root_position_error_mm=float(1000*root_error_sum[i]/executed[i].clamp_min(1)),
                        mean_global_tracked_body_error_mm=float(1000*body_error_sum[i]/executed[i].clamp_min(1)))
                   for i,name in enumerate(motion.names)])
        del env
        return result


def run(experiment, output):
    """Execute a bounded run; only a successfully finalized run emits success.

    Physical checkpoints save learning state at episode restart boundaries;
    they do not claim to serialize native contact solver state.
    """
    import numpy as np
    import torch
    from .tracking_metrics import transition_tracking_errors
    from omegaconf import OmegaConf
    from rl_infra.backends.mujoco_warp.tracking import WarpTrackingBackend
    from rl_infra.environment.task.reference_tracking.mdp import unflatten_state,normalize_xi
    from .factory import load_task,make_learner,make_schedule
    from .checkpoints import make_contract,restore,file_digest
    c = experiment.config
    runtime = check_runtime(c)
    contract = make_contract(experiment,runtime)
    experiment.resources(strict=True)
    output = experiment.snapshot(Path(output))
    device = c.machine.device
    torch.cuda.set_device(device)
    torch.manual_seed(c.train.seed)
    np.random.seed(c.train.seed)
    random.seed(c.train.seed)
    clock = dict(real_vector_steps=0,real_transitions=0,world_updates=0,
                 world_optimizer_steps=0,policy_optimizer_steps=0,critic_optimizer_steps=0,
                 algorithm_updates=0,imagined_transitions=0)
    launched = time.monotonic()
    evaluation_s = 0.
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(output/'tensorboard'))
        atomic_json(output/'source_manifest.json',{'source_sha256':contract['source_sha256'],'input_sha256':contract['input_sha256']})
        atomic_json(output/'runtime_manifest.json',runtime | {
            'compile':c.execution.compile,'capture_graph':c.execution.capture_graph,
            'physical_resume':'learning_state_at_episode_boundary','source_motion':'user-selected HDF5 bundle'})
        model,motion,mdp = load_task(c,experiment.paths(),output,device=device)
        learner = make_learner(c,motion,mdp,device=device)
        if c.algorithm.name == 'reference_ppo' and c.execution.compile:
            learner.pi.forward = torch.compile(learner.pi.forward)
            learner.critic.forward = torch.compile(learner.critic.forward)
        env = WarpTrackingBackend(model,motion,mdp,c.train.num_envs,device=device,
            gamma=c.algorithm.gamma,max_episode_steps=c.task.max_episode_steps,
            capture_graph=c.execution.capture_graph,control_substeps=c.sim.control_substeps,
            execution_clip=c.action.clip)
        atomic_json(output/'task_contract.json',experiment.resources()['resolved_contract'] | {
            'joint_names':list(c.robot.joint_names),'tracked_bodies':list(c.robot.tracked_bodies),
            'clip_names':motion.names,'clip_lengths':motion.clip_len.tolist()})
        preparation_s = time.monotonic()-launched
        schedule = make_schedule(c) if c.algorithm.name == 'supermimic' else None
        pressure = None
        if schedule is not None:
            from rl_infra.learning.algorithm.supermimic.cache_pressure import PhysicsCachePressure
            pressure = PhysicsCachePressure(torch,device,c.execution.release_phase_cache)
        history = torch.zeros(c.train.num_envs,c.observation.history_length,mdp.obs_dim,device=device)
        prior = None
        if c.train.resume_mode != 'none':
            bundle = torch.load(experiment.paths()['train.checkpoint'],map_location=device,weights_only=False)
            restored_clock = restore(bundle,contract,learner,env,schedule,mode=c.train.resume_mode)
            if restored_clock is not None:
                clock.update(restored_clock)
                prior = bundle.get('normalization_prior')
                if prior is not None: prior = {k:v.to(device) for k,v in prior.items()}
            del bundle
        next_save,next_eval = c.train.checkpoint_interval_s,c.evaluation.interval_s
        collection_s,optimization_s = 0.,0.
        checkpoint_s = 0.
        phase_totals = dict(world_update_host_s=0.,actor_critic_update_host_s=0.,
                           actor_host_s=0.,critic_host_s=0.)
        first_calls = {}
        def elapsed(): return time.monotonic()-launched-evaluation_s
        def save(label):
            nonlocal checkpoint_s
            checkpoint_started = time.monotonic()
            if schedule is not None:
                from rl_infra.learning.algorithm.supermimic.diagnostics import dynamics_diagnostics
                diagnostic = dynamics_diagnostics(learner,seed=c.train.seed+997,
                    horizon=c.algorithm.world_model.rollout_window)
                diagnostic.update(real_vector_steps=clock['real_vector_steps'],
                                  world_updates=clock['world_updates'])
                atomic_json(output/f'world_diagnostic_{label}.json',diagnostic)
                for row in diagnostic.get('steps', []):
                    for key,value in row.items():
                        if key != 'step':
                            writer.add_scalar(f'WorldModelDiagnostics/step_{row["step"]}/{key}',
                                              value,clock['real_vector_steps'])
                writer.flush()
            payload = {'format':'tracking_learning_state_v1','algorithm':c.algorithm.name,
                'resolved_config':OmegaConf.to_container(c,resolve=True),'contract':contract,
                'physical_resume_supported':False,'episode_boundary_resume_supported':True,'clock':clock.copy(),
                'pi':learner.pi.state_dict(),'critic':learner.critic.state_dict(),
                'torch_rng':torch.random.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(device),
                'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                'curriculum':{k:getattr(env,k).cpu() for k in ('bin_G','bin_w_avg')}}
            if schedule is not None:
                payload.update(wm=learner.wm.state_dict(),opt_wm=learner.opt_wm.state_dict(),
                    opt_pi=learner.opt_pi.state_dict(),opt_v=learner.opt_v.state_dict(),
                    replay=learner.buffer.state_dict(),schedule=schedule.state_dict())
                if learner.odometry is not None:
                    payload.update(
                        odometry_estimator=learner.odometry.estimator.state_dict(),
                        opt_odometry=learner.odometry.optimizer.state_dict(),
                    )
            else:
                payload.update(log_std=learner.log_std.detach(),optimizer=learner.optimizer.state_dict(),
                               learning_rate=learner.learning_rate,
                               normalization_prior=None if prior is None else {k:prior[k].cpu() for k in ('history','goal','critic_input')})
            directory = output/'checkpoints'
            directory.mkdir(exist_ok=True)
            target = directory/f'{label}.pt'
            temporary = target.with_suffix('.pt.tmp')
            torch.save(payload,temporary)
            temporary.replace(target)
            atomic_json(output/'latest_checkpoint.json',{'path':str(target.relative_to(output)),
                'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'clock':clock.copy()})
            from .checkpoints import prune_intermediate_checkpoints
            prune_intermediate_checkpoints(directory,c.train.checkpoint_keep_last)
            checkpoint_s += time.monotonic()-checkpoint_started
            return target
        def collect():
            nonlocal history
            observation = mdp.add_noise(mdp.obs(env.state(),env.a_prev,env.xi,env.f))
            history = _history(history,observation,env.ep_step == 0)
            goal = motion.goal(env.f,c.observation.future_frames)
            return observation,goal
        def log_evaluation(result):
            step = clock['real_vector_steps']
            for key in ('normalized_return', 'completed_clip_fraction', 'frame_weighted_normalized_return'):
                writer.add_scalar('Evaluation/'+key,result[key],step)
            for key,value in result['tracking'].items(): writer.add_scalar('EvaluationTracking/'+key,value,step)
            for clip in result['clips']:
                for key,value in clip['tracking'].items():
                    writer.add_scalar('EvaluationClips/'+clip['name']+'/'+key,value,step)
            writer.flush()
        def run_evaluation(label):
            nonlocal evaluation_s
            before = time.monotonic()
            result = evaluate(c,model,motion,mdp,learner.pi)
            atomic_json(output/f'evaluation/{label}.json',result)
            log_evaluation(result)
            evaluation_s += time.monotonic()-before
            if not result['complete']:
                raise RuntimeError('Complete-clip evaluation did not finish')
        starting_clock = clock.copy()
        save('initial')
        if c.evaluation.enabled:
            run_evaluation('resumed' if c.train.resume_mode != 'none' else 'initial')
        while (clock['real_vector_steps'] < c.train.budget.real_vector_steps and
               clock['algorithm_updates'] < c.train.budget.algorithm_updates and
               elapsed() < c.train.budget.wall_time_s):
            tracking_batches = []
            collection_start = time.monotonic()
            step_timing = {key:0. for key in phase_totals}
            if schedule is not None:
                # Never split an exact schedule event group to satisfy a budget.
                forecast = copy.deepcopy(schedule)
                world_events,_ = forecast.advance()
                if clock['algorithm_updates']+world_events > c.train.budget.algorithm_updates: break
                odometry_metrics = None
                with torch.no_grad():
                    observation,goal = collect()
                    learner.pi.obs_norm.update(observation)
                    learner.pi.goal_norm.update(goal)
                    raw = learner.pi(history,goal)+c.algorithm.exploration_std*torch.randn(c.train.num_envs,mdp.num_joints,device=device)
                    pressure.before_launch()
                    transition = env.step(raw)
                    tracking_batches.append(transition_tracking_errors(mdp,transition))
                    learner.buffer.add(transition)
                    state,next_state = unflatten_state(transition['s']),unflatten_state(transition['s1'])
                    learner.wm.in_norm.update(learner.wm.inputs(state,mdp.world_action(transition['a'],transition['f'],transition['xi']),normalize_xi(transition['xi'])))
                    learner.wm.out_norm.update(learner.wm.targets(state,next_state))
                if learner.odometry is not None:
                    odometry_metrics = learner.odometry.step(
                        observation,
                        transition['a_prev'],
                        unflatten_state(transition['s']),
                        unflatten_state(transition['s1']),
                        transition['ep_step'] == 0,
                        transition['done'],
                    )
                clock['real_vector_steps'] += 1
                step_timing['collection_host_s'] = time.monotonic()-collection_start
                collection_s += step_timing['collection_host_s']
                update_start = time.monotonic()
                world_events,actor_events = schedule.advance()
                rate = c.algorithm.learning_rate*(.03+.97*.5*(1+math.cos(math.pi*min(schedule.world_updates/c.algorithm.lr_decay_updates,1.))))
                learner.set_learning_rate(rate)
                metrics = {'learning_rate':rate}
                if odometry_metrics is not None:
                    metrics.update({
                        'odometry_'+key: value
                        for key, value in odometry_metrics.items()
                    })
                for _ in range(world_events):
                    world_started = time.monotonic()
                    batches = [learner.wm_update() for _ in range(c.algorithm.world_model.batches_per_update)]
                    metrics['world_loss'] = float(torch.stack([v[0] for v in batches]).mean())
                    metrics['world_last_step_normalized_mse'] = float(torch.stack([v[1] for v in batches]).mean())
                    metrics['world_gradient_norm_before_clipping'] = float(learner.last_world_gradient_norm)
                    schedule.complete_world()
                    clock['world_optimizer_steps'] += c.algorithm.world_model.batches_per_update
                    duration = time.monotonic()-world_started
                    step_timing['world_update_host_s'] += duration
                    first_calls.setdefault('world_update_host_s',duration)
                for _ in range(actor_events):
                    policy_started = time.monotonic()
                    values = learner.policy_update()
                    metrics.update(policy_loss=float(values[0]),critic_loss=float(values[1]),
                        imagined_normalized_step_reward=float(values[2]),
                        actor_gradient_norm_before_clipping=float(values[3]),
                        imagined_survival=float(values[4]))
                    metrics.update(getattr(learner, 'last_value_diagnostics', {}))
                    duration = time.monotonic()-policy_started
                    step_timing['actor_critic_update_host_s'] += duration
                    for key,value in learner.last_policy_timing.items():
                        step_timing[key] += value
                    first_calls.setdefault('actor_critic_update_host_s',duration)
                    schedule.complete_actor()
                    clock['policy_optimizer_steps'] += 1
                    if c.algorithm.imagination.use_critic:
                        clock['critic_optimizer_steps'] += c.algorithm.critic_epochs*c.algorithm.critic_minibatches
                    clock['imagined_transitions'] += c.algorithm.imagination.batch_size*c.algorithm.imagination.horizon
                clock['algorithm_updates'] = clock['world_updates'] = schedule.world_updates
                mean_reward = float(transition['r'].mean())
            else:
                steps = c.algorithm.ppo.rollout_steps
                if clock['real_vector_steps']+steps > c.train.budget.real_vector_steps: break
                # A logical PPO update owns the complete rollout and minibatches.
                if clock['algorithm_updates']+1 > c.train.budget.algorithm_updates: break
                with torch.no_grad():
                    if prior is None:
                        observation = mdp.obs(env.state(),env.a_prev,env.xi,env.f)
                        learner.pi.obs_norm.update(observation)
                        learner.pi.goal_norm.update(motion.goal(env.f,c.observation.future_frames))
                        learner.critic.norm.update(learner.critic_input(env.state(),env.f,env.xi))
                    else:
                        learner.pi.obs_norm.update(prior['history'][:,:,-1])
                        learner.pi.goal_norm.update(prior['goal'])
                        learner.critic.norm.update(prior['critic_input'])
                    records = []
                    for _ in range(steps):
                        _,goal = collect()
                        features = learner.critic_input(env.state(),env.f,env.xi)
                        distribution = learner.distribution(history,goal)
                        raw = distribution.sample()
                        value = learner.critic(features)
                        transition = env.step(raw)
                        tracking_batches.append(transition_tracking_errors(mdp,transition))
                        frame = torch.minimum(transition['f']+1,motion.clip_end[motion.clip_id[transition['f']]])
                        next_value = learner.critic(learner.critic_input(unflatten_state(transition['s1']),frame,transition['xi']))
                        records.append(dict(history=history,goal=goal,critic_input=features,
                            sampled_action=raw,log_probability=distribution.log_prob(raw).sum(-1),
                            mean=distribution.loc,std=distribution.scale.clone(),value=value,
                            next_value=next_value,reward=transition['r'],terminated=transition['terminated'],ended=transition['done']))
                        clock['real_vector_steps'] += 1
                    prior = {k:torch.stack([row[k] for row in records]) for k in records[0]}
                    mean_reward = float(prior['reward'].mean())
                step_timing['collection_host_s'] = time.monotonic()-collection_start
                collection_s += step_timing['collection_host_s']
                update_start = time.monotonic()
                metrics = learner.update(prior)
                clock['algorithm_updates'] += 1
                clock['policy_optimizer_steps'] += metrics['optimizer_steps']
                clock['critic_optimizer_steps'] += metrics['optimizer_steps']
            step_timing['optimization_host_s'] = time.monotonic()-update_start
            optimization_s += step_timing['optimization_host_s']
            for key in phase_totals:
                phase_totals[key] += step_timing[key]
            clock['real_transitions'] = clock['real_vector_steps']*c.train.num_envs
            if schedule is None and c.execution.release_phase_cache: torch.cuda.empty_cache()
            phase = ('ppo' if schedule is None else
                     'replay_warmup' if clock['real_vector_steps'] <= c.algorithm.schedule.warmup_vector_steps else
                     'world_only' if schedule.actor_eligible_steps == 0 else
                     'joint_learning')
            tracking_keys = list(tracking_batches[0])
            tracking_values = torch.stack([torch.stack([batch[key].mean() for batch in tracking_batches]).mean()
                                           for key in tracking_keys]).tolist()
            tracking_metrics = dict(zip(tracking_keys,tracking_values))
            record = clock | {'training_wall_s':elapsed(),'real_mean_step_reward':mean_reward,'metrics':metrics,
                              'phase':phase,'phase_timings':step_timing,'tracking_semantics':'physical_tracking_v1','tracking':tracking_metrics}
            if pressure is not None:
                record['cache_pressure'] = pressure.summary()
            with (output/'metrics.jsonl').open('a') as stream: stream.write(json.dumps(record,allow_nan=False)+'\n')
            for key,value in tracking_metrics.items(): writer.add_scalar('Tracking/physical_tracking_v1/'+key,value,clock['real_vector_steps'])
            for key,value in clock.items(): writer.add_scalar('clock/'+key,value,clock['real_vector_steps'])
            writer.add_scalar('reward/real_mean_step_reward',mean_reward,clock['real_vector_steps'])
            writer.add_scalar('reward/real_normalized_mean_step_reward',mean_reward/mdp.max_step_reward,clock['real_vector_steps'])
            if mdp.zest_reward is not None:
                for key,value in transition['terms'].items():
                    writer.add_scalar('RewardTerms/'+key,float(value.mean()),clock['real_vector_steps'])
            for key,value in metrics.items(): writer.add_scalar('optimization/'+key,value,clock['real_vector_steps'])
            for key,value in step_timing.items(): writer.add_scalar('Timing/'+key,value,clock['real_vector_steps'])
            if elapsed() >= next_save:
                save(f'step_{clock["real_vector_steps"]}')
                next_save = elapsed()+c.train.checkpoint_interval_s
            if c.evaluation.enabled and elapsed() >= next_eval:
                run_evaluation(f'step_{clock["real_vector_steps"]}')
                next_eval = elapsed()+c.evaluation.interval_s
        if clock['policy_optimizer_steps'] == starting_clock['policy_optimizer_steps']:
            raise RuntimeError('Budget ended without a policy update; run is not training success')
        checkpoint = save('final')
        if c.evaluation.enabled:
            run_evaluation('final')
        from rl_infra.policy.reference_tracking import export_policy
        export_started = time.monotonic()
        export_policy(learner.pi,c,output/'policy_export')
        export_s = time.monotonic()-export_started
        result = clock | {'status':'completed','checkpoint':str(checkpoint.relative_to(output)),
            'preparation_s':preparation_s,'collection_s':collection_s,'optimization_s':optimization_s,
            'evaluation_s':evaluation_s,'training_wall_s':elapsed(),'process_wall_s':time.monotonic()-launched,
            'physics_status':env.status_summary(),'peak_torch_allocated_bytes':torch.cuda.max_memory_allocated(device),
            'physical_resume_supported':False,'deployment_supported':False,
            'run_increments':{key:clock[key]-starting_clock[key] for key in clock}}
        result.update(checkpoint_and_diagnostics_s=checkpoint_s,export_s=export_s,
            phase_host_totals=phase_totals,first_call_host_s=first_calls,
            timing_scope='Host wall time without extra CUDA synchronization; phase attribution is approximate. '
                         'Runner clock starts after runtime checks, input hashing and config snapshot. '
                         'Preparation and lazy compilation count toward training budget; evaluation is excluded. '
                         'Actor/critic totals subdivide actor_critic_update_host_s; do not sum both levels. '
                         'PPO optimizer is joint and is not split into actor/critic totals.')
        if pressure is not None:
            result['cache_pressure'] = pressure.summary()
        changed = [name for name,sha in contract['source_sha256'].items() if file_digest(experiment.root/name) != sha]
        if changed: raise RuntimeError(f'Source changed during run: {changed}')
        atomic_json(output/'training_result.json',result)
        return result
    except Exception as exc:
        atomic_json(output/'training_error.json',{'status':'failed','error':str(exc),'clock':clock})
        raise
    finally:
        if writer is not None: writer.close()
