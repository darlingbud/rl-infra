"""Independent deterministic full-clip Isaac Lab evaluation of a saved Go2 Actor.

Run in a separate process after training. Failed trials retain their unobserved
clip tail as zero score in the fixed planned denominator; auto-reset episodes
cannot re-enter a trial. This is physics acceptance, not convergence acceptance.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
from omegaconf import OmegaConf
from rl_infra.config.runtime import compose_experiment
from rl_infra.learning.runtime.go2.runner import write_json


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--clip-index',type=int,default=0)
    parser.add_argument('--num-envs',type=int,default=4)
    args=parser.parse_args(argv)
    if args.num_envs <= 0: parser.error('--num-envs must be positive')
    if args.output.exists(): raise FileExistsError(args.output)
    import torch
    from rl_infra.learning.preflight import preflight
    from rl_infra.environment.motion.library import MotionLibrary
    # Recompose original overrides and validate the exact recorded recipe.
    metadata=json.loads((args.run/'config_manifest.json').read_text())
    ex=compose_experiment(overrides=metadata['overrides'])
    motion,asset,_,_=preflight(ex)
    if not 0 <= args.clip_index < len(motion.clips): raise ValueError('Invalid clip index')
    c=copy.deepcopy(ex.config)
    OmegaConf.set_readonly(c,False)
    c.train.num_envs=args.num_envs; c.initialization.start_mode='first'
    c.randomization.enabled=False
    clip=motion.clips[args.clip_index]
    # A full-clip trial must not stop merely because the training episode clock
    # is shorter than this clip. Numerical failure guards remain unchanged.
    c.task.episode_length_s=max(c.task.episode_length_s,clip.period_s)
    library=MotionLibrary([clip])
    args.output.mkdir(parents=True)
    app=env=None
    try:
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,device=c.machine.device).app
        from rl_infra.backends.isaaclab.joint_env import JointReferenceEnv,environment_config
        from rl_infra.learning.runtime.go2.task import Go2Task,TransitionObserver
        cfg=environment_config(c,asset,Path(ex.paths()['robot.asset_manifest']),library,args.output/'asset_cache')
        env=JointReferenceEnv(cfg,c,library,asset)
        task=Go2Task(env,ex.paths()['robot.asset_manifest']); observer=TransitionObserver(task)
        env.collection_observer=observer
        actor=torch.jit.load(str(args.run/'actor.pt'),map_location=c.machine.device).eval()
        obs,_=env.reset()
        observer.check_observations(obs)
        planned=max(1,math.ceil(clip.period_s/env.step_dt))
        active=torch.ones(args.num_envs,device=c.machine.device,dtype=torch.bool)
        steps=torch.zeros(args.num_envs,device=c.machine.device,dtype=torch.long)
        reward_sum=torch.zeros(args.num_envs,device=c.machine.device)
        tracking_sum=torch.zeros_like(reward_sum); failed=torch.zeros_like(active)
        reasons={}; executed=0
        with torch.no_grad():
            for t in range(planned):
                action=actor(obs['policy'])
                obs,_,terminated,truncated,_=env.step(action)
                transition=observer.last
                observer.check_observations(obs)
                reward_sum+=active*transition['reward']
                tracking_sum+=active*transition['tracking'].mean(-1)
                steps+=active.long(); failed|=active&terminated
                for key,value in env._termination_reasons.items():
                    if key not in reasons: reasons[key]=torch.zeros_like(steps)
                    reasons[key]+=(active&value).long()
                active&=~(terminated|truncated); executed=t+1
                if not active.any(): break
        result=dict(status='completed',clip=clip.identity,planned_steps_per_trial=planned,
            physics_vector_steps=executed,trial_steps=steps.tolist(),failed=failed.tolist(),
            completed_clip=(steps>=planned).tolist(),
            tracking_score_with_failure_tail=(tracking_sum/planned).tolist(),
            reward_per_planned_step=(reward_sum/planned).tolist(),
            termination_reasons={k:v.tolist() for k,v in reasons.items()},
            max_actor_parity_error=observer.max_actor_error,max_critic_parity_error=observer.max_critic_error,
            max_reward_parity_error=observer.max_reward_error,max_foot_fk_error_m=observer.max_foot_position_error,
            actor_dimension=obs['policy'].shape[-1],deterministic=True,start_frame=0,backend='isaaclab')
        write_json(args.output/'evaluation_result.json',result)
        from rl_infra.learning.runtime.go2.logging import RunLogger,evaluation_scalars
        from torch.utils.tensorboard import SummaryWriter
        training=json.loads((args.run/'training_result.json').read_text())
        writer=SummaryWriter(str(args.output/'tensorboard')) if c.logging.tensorboard.enabled else None
        try:
            logger=RunLogger(c,args.output,writer)
            logger.write(evaluation_scalars(result,env.step_dt),
                iteration=training['completed_iterations'],vector_steps=training['real_vector_steps'],
                metadata={'clip':clip.identity})
        finally:
            if writer is not None: writer.close()
        if c.logging.console.enabled: print(json.dumps(result),flush=True)
        return 0
    except Exception as exc:
        write_json(args.output/'evaluation_error.json',dict(error=str(exc))); raise
    finally:
        try:
            if env is not None: env.close()
        finally:
            if app is not None: app.close()


if __name__ == '__main__':
    raise SystemExit(main())
