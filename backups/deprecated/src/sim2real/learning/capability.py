# Archived: retired grouped/initialization DR contract.
"""Adapter for the inherited capability state machine and the direct environment."""
import json
from pathlib import Path
import torch
from omegaconf import OmegaConf
from sim2real.curricula.capability import CapabilityCurriculum
from sim2real.tasks.domain_randomization import GROUPS, level


class GroupedController:
    def __init__(self, env, config, directory):
        self.env = env.unwrapped
        self.config = OmegaConf.to_container(config, resolve=True)
        self.course = CapabilityCurriculum(self.config, {g:level(self.env.dr.c,g) for g in GROUPS})
        self.events = Path(directory)/'capability_events.jsonl'

    def state_dict(self):
        return self.course.state_dict()

    def load_state_dict(self, state):
        self.course.load_state_dict(state)
        self.apply()

    def apply(self):
        # DR adapter and action adapter share this mutable runtime config.
        self.env.dr.c.levels = dict(self.course.levels)

    @staticmethod
    def metrics(raw):
        if raw.get('Episode/completed_count', 0) <= 0:
            return None
        return {'success_rate':1-raw['Termination/failure_episode_fraction'],
                'tracking_error':raw['Tracking/joint_position_rms_rad'],
                'foot_rms':raw['Tracking/foot_position_rms_m'],
                'feet_within_2cm':raw['Tracking/all_feet_within_2cm_fraction'],
                'mean_reward':raw['Episode/return']}

    def observe(self, runner, iteration, metrics):
        event = self.course.observe(iteration, metrics)
        if runner.writer:
            for group, values in self.course.group_log_state().items():
                for key,value in values.items():
                    runner.writer.add_scalar(f'Capability/{group}/{key}',value,iteration)
        if event:
            data={'kind':event.kind,'iteration':iteration,'group':event.group,
                  'levels':event.levels,'details':event.details}
            with self.events.open('a') as stream:
                stream.write(json.dumps(data)+'\n')
            print('CAPABILITY '+json.dumps(data),flush=True)
        return event

    def after_training_iteration(self, *, runner, iteration, obs, episode_infos,
                                 reward_buffer, length_buffer, current_reward_sum,
                                 current_episode_length):
        metrics=self.metrics(getattr(runner,'capability_metrics',{}))
        if metrics is None:
            return obs
        event=self.observe(runner,iteration,metrics)
        if event is None or event.kind != 'upgraded':
            return obs
        self.apply()
        runner.eval_mode()
        try:
            # Synchronized full episodes at the new difficulty; no PPO storage
            # or normalization updates. Keep these samples out of training logs.
            for _ in range(self.config['scheduler']['immediate_eval_iterations']):
                with torch.inference_mode():
                    obs,_=runner.env.reset()
                    self.env.metrics.drain()
                    for _ in range(int(runner.env.max_episode_length)):
                        obs,_,_,_=runner.env.step(runner.alg.policy.act_inference(obs))
                measured=self.metrics(self.env.metrics.drain())
                if measured is None:
                    raise RuntimeError('Capability evaluation produced no complete episodes')
                self.observe(runner,iteration,measured)
        finally:
            runner.train_mode()
        with torch.inference_mode():
            obs,_=runner.env.reset()
            runner.env.episode_length_buf=torch.randint_like(runner.env.episode_length_buf,
                                                             high=int(runner.env.max_episode_length))
            runner.alg.policy.reset(torch.ones(runner.env.num_envs,device=runner.env.device))
        self.env.metrics.drain()
        reward_buffer.clear()
        length_buffer.clear()
        current_reward_sum.zero_()
        current_episode_length.zero_()
        return obs
