"""Isaac Lab lifecycle, bounded training, snapshots and full learner restoration."""
from datetime import datetime,timezone
from rl_infra.learning.action.residual import history_value
import json
import os
from pathlib import Path
import random
import time
import numpy as np
from omegaconf import OmegaConf


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def train(experiment,args):
    import torch
    from rl_infra.learning.preflight import preflight,contract_digest
    from rl_infra.policy.contract import interface
    c=experiment.config; paths=experiment.paths()
    motion,asset,policy,digest=preflight(experiment)
    if args.preflight:
        print(json.dumps(dict(status='preflight_passed',runtime=c.runtime,algorithm=c.algorithm.name,
                              simulation_verified=False,policy_interface=policy),indent=2)); return 0
    if not torch.cuda.is_available(): raise RuntimeError('Go2 Isaac Lab requires a usable CUDA device')
    name=args.run_name or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    if not name or name in ('.','..') or '/' in name or '\\' in name:
        raise ValueError('--run-name must be one directory name')
    out=experiment.snapshot(Path(paths['machine.runs_dir'])/c.name/name)
    app=env=None; start=time.perf_counter()
    try:
        random.seed(c.train.seed); np.random.seed(c.train.seed); torch.manual_seed(c.train.seed)
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=not args.gui,device=c.machine.device).app
        from rl_infra.backends.isaaclab.joint_env import JointReferenceEnv,environment_config
        from rl_infra.backends.isaaclab.control_task_adapter import Go2Task,TransitionObserver
        from rl_infra.learning.algorithm.go2_shared.learner import Learner
        cfg=environment_config(c,asset,Path(paths['sim.robot.models.isaaclab.asset_manifest']),motion,out/'asset_cache')
        env=JointReferenceEnv(cfg,c,motion,asset)
        task=Go2Task(env,paths['sim.robot.models.isaaclab.asset_manifest']); observer=TransitionObserver(task)
        env.collection_observer=observer
        obs,_=env.reset()
        observer.check_observations(obs)
        topology=dict(link_names=list(env.robot.body_names),shape_count=env.robot.root_physx_view.max_shapes,
                      shape_order='PhysX articulation material-property index')
        policy.update(interface(c,motion.arrays['joint_names'].tolist(),topology))
        digest=contract_digest(c,policy)
        write_json(out/'policy_interface.json',policy)
        learner=Learner(task,obs['policy'].shape[-1],obs['critic'].shape[-1],c,c.machine.device)
        write_json(out/'runtime_contract.json',dict(runtime=c.runtime,algorithm=c.algorithm.name,
            contract_sha256=digest,actor_dimension=obs['policy'].shape[-1],critic_dimension=obs['critic'].shape[-1],
            state_dimension=task.state_dim,context_dimension=task.context_dim,
            state_fields=dict(zip(('root_position','root_quaternion_wxyz','root_linear_velocity_world',
                'root_angular_velocity_world','joint_position','joint_velocity','joint_acceleration_physx',
                'computed_torque','base_contact_force_world','feet_contact_force_world'),task.widths)),
            precision='fp32',backend='isaaclab',
            auxiliary_reset_policy='zero before first physical control step; measured thereafter; reset samples masked on read',
            resume_physics='fresh episodes; learning/replay/RNG restored'))
        completed=vector_steps=0
        if c.train.resume_mode == 'full':
            saved=torch.load(paths['train.checkpoint'],map_location=c.machine.device,weights_only=False)
            if saved.get('format') != 'go2-shared-v1': raise ValueError('Unsupported Go2 checkpoint format')
            if saved['runtime'] != c.runtime or saved['contract_sha256'] != digest:
                raise ValueError('Checkpoint task/learning contract mismatch')
            if saved['num_envs'] != c.train.num_envs: raise ValueError('Full restore requires unchanged num_envs')
            learner.restore(saved['learner'])
            if env.adaptive_sampler is not None:
                env.adaptive_sampler.load_state_dict(saved['sampler'])
            completed=saved['iteration']; vector_steps=saved['vector_steps']
            random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
            torch.set_rng_state(saved['torch_rng'].cpu()); torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
            obs,_=env.reset()
            observer.check_observations(obs)
        if completed >= c.train.iterations: raise ValueError('Total iteration budget is already exhausted')
        metrics={}; rollout=[]; last_checkpoint=None
        from rl_infra.learning.runtime.go2.logging import RunLogger
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(out/'tensorboard')) if c.logging.tensorboard.enabled else None
        logger=RunLogger(c,out,writer)
        from rl_infra.learning.runtime.go2.watch import start_parallel_evaluation
        start_parallel_evaluation(out,c,experiment.root)
        # reset() contributes initialization-only diagnostics; each logged interval
        # starts at its first physical transition.
        env.metrics.drain()
        training_started=time.perf_counter()
        try:
            for iteration in range(completed,c.train.iterations):
                if logger.enabled: torch.cuda.reset_peak_memory_stats(c.machine.device)
                interval_started=time.perf_counter()
                collection_s=learning_s=checkpoint_s=0.
                actor_before=learner.actor_updates; world_before=learner.world_updates
                env.set_training_iteration(iteration)
                for _ in range(c.train.steps_per_env):
                    phase_started=time.perf_counter()
                    with torch.no_grad():
                        s0=task.capture(); clock=task.clock(); previous=history_value(env.raw,c.action).clone()
                        tracking0=env.tracking_rewards.clone()
                        action,logp=learner.act(obs['policy'])
                        actor=obs['policy'].clone(); critic=obs['critic'].clone()
                        obs,reward,terminated,truncated,extras=env.step(action)
                        terminal=observer.last
                        observer.check_observations(obs)
                        if not torch.equal(terminated,terminal['terminated']): raise RuntimeError('Terminal-state capture mismatch')
                        transition=dict(s0=s0,s1=terminal['s1'],clock=clock,previous=previous,
                            tracking0=tracking0,context=terminal['context'],actor=actor,critic=critic,action=action,
                            logp=logp,reward=terminal['reward'],next_critic=terminal['next_critic'],
                            terminated=terminal['terminated'],ended=terminal['ended'])
                    collection_s+=time.perf_counter()-phase_started
                    vector_steps+=1
                    phase_started=time.perf_counter()
                    if c.algorithm.name == 'supermimic':
                        metrics=learner.model_step(transition,vector_steps)
                    else: rollout.append(transition)
                    if c.algorithm.name == 'supermimic': logger.updates(metrics)
                    learning_s+=time.perf_counter()-phase_started
                if c.algorithm.name == 'mimic_ppo':
                    phase_started=time.perf_counter()
                    metrics=learner.ppo(rollout); rollout=[]
                    learning_s+=time.perf_counter()-phase_started
                    logger.updates(metrics)
                if (iteration+1)%c.train.save_interval == 0 or iteration+1 == c.train.iterations:
                    phase_started=time.perf_counter()
                    last_checkpoint=out/f'checkpoint_{iteration+1}.pt'; temporary=out/'checkpoint.tmp'
                    torch.save(dict(format='go2-shared-v1',runtime=c.runtime,contract_sha256=digest,num_envs=c.train.num_envs,
                        resolved_config=OmegaConf.to_container(c,resolve=True),policy_interface=policy,
                        state_semantics='world_link_origin_wxyz_standard_joints_v1',tracking_semantics=c.tracking.semantics,
                        sampler=None if env.adaptive_sampler is None else env.adaptive_sampler.state_dict(),
                        iteration=iteration+1,vector_steps=vector_steps,learner=learner.training_state(),
                        python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all()),temporary)
                    os.replace(temporary,last_checkpoint)
                    checkpoints=sorted(out.glob('checkpoint_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
                    for old in checkpoints[:-c.train.keep_last_checkpoints]: old.unlink()
                    checkpoint_s=time.perf_counter()-phase_started
                elapsed=time.perf_counter()-interval_started
                timing=dict(collection_s=collection_s,learning_s=learning_s,checkpoint_s=checkpoint_s,
                    interval_s=elapsed,training_wall_time_s=time.perf_counter()-training_started,
                    real_transitions_per_s=c.train.steps_per_env*c.train.num_envs/max(elapsed,1e-9),
                    actor_updates_per_s=(learner.actor_updates-actor_before)/max(elapsed,1e-9))
                if learner.world is not None:
                    m=c.algorithm.model
                    timing.update(world_updates_per_s=(learner.world_updates-world_before)/max(elapsed,1e-9),
                        model_fit_transitions_per_real_transition=(learner.world_updates-world_before)*m.world_batch*m.world_window/(c.train.steps_per_env*c.train.num_envs),
                        imagined_transitions_per_real_transition=(learner.actor_updates-actor_before)*m.imagination_batch*m.imagination_horizon/(c.train.steps_per_env*c.train.num_envs))
                logger.emit(env,learner,observer,iteration=iteration+1,vector_steps=vector_steps,timing=timing)
            # Trace deterministic, normalized Actor only. This does not imply
            # acceptance by the real-robot deployment package exporter.
            actor=learner.actor.eval()
            with torch.no_grad():
                exported=torch.jit.trace(actor,obs['policy'][:1]); exported.save(str(out/'actor.pt'))
                if not torch.allclose(exported(obs['policy']),actor(obs['policy']),atol=1e-6,rtol=1e-5):
                    raise RuntimeError('Exported actor parity failed')
            write_json(out/'training_result.json',dict(status='completed',runtime=c.runtime,
                algorithm=c.algorithm.name,completed_iterations=c.train.iterations,real_vector_steps=vector_steps,
                real_transitions=vector_steps*c.train.num_envs,world_updates=learner.world_updates,
                actor_updates=learner.actor_updates,critic_updates=learner.critic_updates,
                checkpoint=str(last_checkpoint),actor_export='actor.pt',actor_dimension=obs['policy'].shape[-1],
                max_actor_parity_error=observer.max_actor_error,max_critic_parity_error=observer.max_critic_error,
                max_reward_parity_error=observer.max_reward_error,max_foot_fk_error_m=observer.max_foot_position_error,
                metrics=metrics,logged_metrics=logger.last_metrics,wall_time_s=time.perf_counter()-start))
        finally:
            if writer is not None: writer.close()
        return 0
    except Exception as exc:
        write_json(out/'training_error.json',dict(error=str(exc)))
        raise
    finally:
        try:
            if env is not None: env.close()
        finally:
            if app is not None: app.close()
