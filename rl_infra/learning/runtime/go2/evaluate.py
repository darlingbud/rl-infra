"""Deterministic full-library PhysX evaluation, independent of the training process."""
import argparse
import copy
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
import sys
import time
from omegaconf import OmegaConf


@contextmanager
def simulation_arguments():
    """Kit must not interpret evaluator flags (notably its own --publish)."""
    original=sys.argv
    sys.argv=original[:1]
    try:yield
    finally:sys.argv=original


def load_run(run):
    """Use the immutable resolved snapshot, rather than today's recipe defaults."""
    from rl_infra.config.go2_shared import Go2Experiment,validate
    from rl_infra.config.runtime import ComposedExperiment
    metadata=json.loads((run/'config_manifest.json').read_text())
    c=OmegaConf.merge(OmegaConf.structured(Go2Experiment),OmegaConf.load(run/'resolved_config.yaml'))
    validate(c)
    return ComposedExperiment(c,Path(metadata['project_root']),metadata['overrides'],metadata['config_sources'])


def maximum_step_reward(c):
    bounded={'base_position','base_orientation','base_angular_velocity','base_linear_velocity',
             'joint_position','joint_velocity','keybody_position','survival'}
    for name,term in c.reward.terms.items():
        if term.weight > 0 and name not in bounded:
            raise ValueError('No known reward upper bound for '+name)
    dt=c.sim.dt*c.sim.decimation if c.reward.scale_by_dt else 1.
    value=sum(max(0.,t.weight) for t in c.reward.terms.values())*dt
    if not math.isfinite(value) or value <= 0: raise ValueError('Positive reward upper bound required')
    return value


def planned_steps(clip,control_dt):
    # Open clips contain both endpoints: N samples define N-1 transitions.
    # Periodic clips exclude a duplicate endpoint: include the closing transition.
    duration=(clip.frame_count-(0 if clip.periodic else 1))*clip.sample_dt
    return max(1,math.ceil(duration/control_dt-1e-8))


def summarize_trials(clips,steps,rewards,tracking,failed,reasons,upper,dt,replicas):
    per_clip=[]
    for i,clip in enumerate(clips):
        ids=slice(i*replicas,(i+1)*replicas); planned=planned_steps(clip,dt)
        ns=steps[ids]; rs=rewards[ids]; fs=failed[ids]
        per_clip.append(dict(name=clip.name,identity=clip.identity,planned_steps=planned,
            trial_steps=ns,failed=fs,completed_clip=[n>=planned and not f for n,f in zip(ns,fs)],
            normalized_return=[r/(planned*upper) for r in rs],
            reward_per_planned_step=[r/planned for r in rs],
            tracking_score_with_failure_tail=[v/planned for v in tracking[ids]],
            termination_reasons={k:v[ids] for k,v in reasons.items()}))
    mean=lambda a:sum(a)/len(a)
    scores=[mean(p['normalized_return']) for p in per_clip]
    scalars={'Evaluation/normalized_return':mean(scores),
        'Evaluation/normalized_return_frame_weighted':sum(rewards)/(sum(p['planned_steps'] for p in per_clip)*replicas*upper),
        'Evaluation/failure_fraction':mean([float(v) for v in failed]),
        'Evaluation/completion_fraction':mean([float(v) for p in per_clip for v in p['completed_clip']]),
        'Evaluation/survived_fraction':mean([mean(p['trial_steps'])/p['planned_steps'] for p in per_clip]),
        'Evaluation/duration_s':mean(steps)*dt,
        'Evaluation/reward_per_planned_step':mean([mean(p['reward_per_planned_step']) for p in per_clip]),
        'Evaluation/tracking_score_with_failure_tail':mean([mean(p['tracking_score_with_failure_tail']) for p in per_clip]),
        'Evaluation/failed_clips':sum(any(p['failed']) for p in per_clip),
        'Evaluation/clip_count':len(clips),'Evaluation/reward_upper_bound_per_step':upper}
    for k,v in reasons.items():scalars['Evaluation/termination/'+k]=mean(v)
    for p in per_clip:
        base='Evaluation/per_clip/'+p['name']+'/'
        scalars.update({base+'normalized_return':mean(p['normalized_return']),
            base+'failure_fraction':mean([float(v) for v in p['failed']]),
            base+'completion_fraction':mean([float(v) for v in p['completed_clip']])})
    if not all(math.isfinite(v) for v in scalars.values()):raise FloatingPointError('Nonfinite evaluation metric')
    return per_clip,scalars


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--all-clips',action='store_true')
    parser.add_argument('--clip-index',type=int,default=0)
    parser.add_argument('--num-envs',type=int,help='Trials per clip, not total physical environments')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--publish',action='store_true',help='Write evaluation events into the training TensorBoard directory')
    args=parser.parse_args(argv)
    args.run=args.run.resolve();args.output=args.output.resolve()
    if args.output.exists():raise FileExistsError(args.output)
    ex=load_run(args.run);original=ex.config
    replicas=args.num_envs if args.num_envs is not None else original.evaluation.num_envs
    seed=args.seed if args.seed is not None else original.evaluation.parallel.seed
    if replicas <= 0 or not 0 <= seed < 2**32:parser.error('Positive trials and uint32 seed required')
    args.output.mkdir(parents=True)
    from rl_infra.learning.runtime.go2.runner import write_json
    app=env=None;started=time.perf_counter()
    try:
        import numpy as np
        import torch
        from rl_infra.learning.preflight import preflight,contract_digest
        from rl_infra.environment.motion.library import MotionLibrary
        from rl_infra.model.network.scalar import ScalarNet
        motion,asset,_,_=preflight(ex)
        policy=json.loads((args.run/'policy_interface.json').read_text())
        if motion.hashes != policy['motion_hashes']:raise ValueError('Evaluation motion hashes differ from training')
        expected=contract_digest(original,policy)
        from rl_infra.learning.runtime.composition import training_capability_identity
        from rl_infra.learning.runtime.go2.checkpoint_contract import (
            CHECKPOINT_FORMAT,
            TASK_SEMANTICS_VERSION,
        )
        expected_capabilities=training_capability_identity(original)
        checkpoint=args.checkpoint
        if checkpoint is None:
            candidates=list(args.run.glob('checkpoint_*.pt'))
            checkpoint=max(candidates,key=lambda p:int(p.stem.split('_')[-1])) if candidates else None
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if checkpoint is not None:
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
            if (saved.get('format') != CHECKPOINT_FORMAT
                    or saved.get('task_semantics_version') != TASK_SEMANTICS_VERSION
                    or saved.get('capability_identity') != expected_capabilities
                    or saved['contract_sha256'] != expected):
                raise ValueError('Checkpoint evaluation contract mismatch')
            runtime=json.loads((args.run/'runtime_contract.json').read_text())
            actor=ScalarNet(runtime['actor_dimension'],
                original.network.actor_hidden_dims,len(motion.arrays['joint_names']),original,'actor')
            actor.load_state_dict({k[len('actor.'):]:v for k,v in saved['learner']['networks'].items() if k.startswith('actor.')})
            iteration=saved['iteration'];vector_steps=saved['vector_steps'];del saved
            actor=actor.to(original.machine.device).eval()
        else:
            actor=torch.jit.load(str(args.run/'actor.pt'),map_location=original.machine.device).eval()
            training=json.loads((args.run/'training_result.json').read_text())
            iteration=training['completed_iterations'];vector_steps=training['real_vector_steps']
        selected=motion.clips if args.all_clips else [motion.clips[args.clip_index]]
        library=MotionLibrary(selected)
        c=copy.deepcopy(original);OmegaConf.set_readonly(c,False)
        c.train.num_envs=len(selected)*replicas;c.initialization.start_mode='first';c.randomization.enabled=False
        c.task.terminate_at_motion_end=False
        dt=c.sim.dt*c.sim.decimation
        c.task.episode_length_s=max(c.task.episode_length_s,max(p.period_s for p in selected)+dt)
        starts=[int(start) for start in library.clip_starts for _ in range(replicas)]
        from isaaclab.app import AppLauncher
        with simulation_arguments():
            app=AppLauncher(headless=True,device=c.machine.device).app
        from rl_infra.backends.isaaclab.joint_env import JointReferenceEnv,environment_config
        from rl_infra.backends.isaaclab.control_task_adapter import IsaacLabGo2Adapter,TransitionObserver
        cfg=environment_config(c,asset,Path(ex.paths()['sim.robot.models.isaaclab.asset_manifest']),library,args.output/'asset_cache')
        env=JointReferenceEnv(cfg,c,library,asset,evaluation_start_frames=starts)
        task=IsaacLabGo2Adapter(env,ex.paths()['sim.robot.models.isaaclab.asset_manifest']);observer=TransitionObserver(task);env.collection_observer=observer
        obs,_=env.reset();observer.check_observations(obs)
        device=env.device;n=c.train.num_envs
        planned=torch.tensor([planned_steps(p,dt) for p in selected for _ in range(replicas)],device=device)
        active=torch.ones(n,device=device,dtype=torch.bool);steps=torch.zeros(n,device=device,dtype=torch.long)
        rewards=torch.zeros(n,device=device);tracking=torch.zeros_like(rewards);failed=torch.zeros_like(active);reasons={}
        physical_sums={}
        from rl_infra.learning.metrics.physical_tracking import errors as physical_errors, SEMANTICS
        with torch.no_grad():
            for t in range(int(planned.max())):
                action=actor(obs['policy']);action[~active]=0
                obs,_,term,trunc,_=env.step(action);transition=observer.last;observer.check_observations(obs)
                current,reference,*_=task.terms(transition['s1'],transition['clock1'])
                for key,value in physical_errors(current,reference).items():
                    physical_sums[key]=physical_sums.get(key,torch.zeros_like(rewards))+torch.where(active,value,0.)
                rewards+=torch.where(active,transition['reward'],0.)
                tracking+=torch.where(active,transition['tracking'].mean(-1),0.)
                steps+=active;failed|=active&term
                for k,v in env._termination_reasons.items():
                    if k not in reasons:reasons[k]=torch.zeros_like(steps)
                    reasons[k]+=(active&v).long()
                active&=~(term|trunc|(steps>=planned))
                if (t+1)%50 == 0:
                    env.metrics.drain()
                    write_json(args.output/'progress.json',dict(vector_steps=t+1,active_trials=int(active.sum())))
                if not bool(active.any()):break
        upper=maximum_step_reward(original)
        per_clip,scalars=summarize_trials(selected,steps.tolist(),rewards.tolist(),tracking.tolist(),failed.tolist(),
            {k:v.tolist() for k,v in reasons.items()},upper,dt,replicas)
        physical_means={key:value/steps.clamp_min(1) for key,value in physical_sums.items()}
        for i,p in enumerate(per_clip):
            p['tracking_semantics']=SEMANTICS
            p['tracking']={key:float(value[i*replicas:(i+1)*replicas].mean()) for key,value in physical_means.items()}
        physical_summary={key:sum(p['tracking'][key] for p in per_clip)/len(per_clip) for key in physical_means}
        scalars.update({'Evaluation/'+SEMANTICS+'/'+key:value for key,value in physical_summary.items()})
        parity=dict(max_actor_parity_error=observer.max_actor_error,max_critic_parity_error=observer.max_critic_error,
            max_reward_parity_error=observer.max_reward_error,max_foot_fk_error_m=observer.max_foot_position_error)
        scalars.update({'Evaluation/'+k:v for k,v in parity.items()})
        result=dict(status='completed',tracking_semantics=SEMANTICS,tracking=physical_summary,checkpoint=str(checkpoint) if checkpoint else 'actor.pt',iteration=iteration,
            real_vector_steps=vector_steps,physics_vector_steps=t+1,deterministic=True,start_frame=0,seed=seed,
            domain_randomization=False,backend='isaaclab',actor_dimension=obs['policy'].shape[-1],
            reward_upper_bound_per_step=upper,per_clip=per_clip,scalars=scalars,**parity,wall_time_s=time.perf_counter()-started)
        if len(per_clip)==1:
            p=per_clip[0];result.update({k:p[k] for k in ('trial_steps','failed','completed_clip','tracking_score_with_failure_tail','reward_per_planned_step','termination_reasons')})
            result.update(clip=p['identity'],planned_steps_per_trial=p['planned_steps'])
        from rl_infra.learning.runtime.go2.logging import RunLogger
        from torch.utils.tensorboard import SummaryWriter
        directory=args.run/'tensorboard' if args.publish else args.output/'tensorboard'
        writer=SummaryWriter(str(directory),filename_suffix='.evaluation') if original.logging.tensorboard.enabled else None
        try:
            logger=RunLogger(original,args.output,writer)
            logger.write(scalars,iteration=iteration,vector_steps=vector_steps,metadata={'checkpoint_iteration':iteration})
        finally:
            if writer is not None:writer.close()
        # Result is the completion marker, only after events/JSONL are flushed.
        temporary=args.output/'evaluation_result.tmp';write_json(temporary,result);temporary.replace(args.output/'evaluation_result.json')
        print(json.dumps(dict(status='completed',iteration=iteration,normalized_return=scalars['Evaluation/normalized_return'],
            failure_fraction=scalars['Evaluation/failure_fraction'],clip_count=len(selected))),flush=True)
        return 0
    except Exception as exc:
        import traceback
        write_json(args.output/'evaluation_error.json',dict(error=str(exc),traceback=traceback.format_exc()))
        raise
    finally:
        try:
            if env is not None:env.close()
        finally:
            if app is not None:app.close()


if __name__ == '__main__':
    raise SystemExit(main())
