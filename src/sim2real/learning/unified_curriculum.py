"""Integrate count-based DR progression without additional evaluation rollouts."""
import json
from pathlib import Path
from omegaconf import OmegaConf
import torch
from sim2real.curricula.unified import UnifiedCurriculum


class UnifiedController:
    def __init__(self, env, config, directory):
        self.env = env.unwrapped
        self.course = UnifiedCurriculum(OmegaConf.to_container(config,resolve=True))
        self.events = Path(directory)/'curriculum_events.jsonl'
        self.logging = self.env.project_config.logging
        self.apply()

    def apply(self):
        self.env.dr.set_strength(self.course.strength)

    def state_dict(self):
        return self.course.state_dict()

    def load_state_dict(self, state):
        self.course.load_state_dict(state)
        self.apply()

    def after_training_iteration(self, *, runner, iteration, obs, episode_infos,
                                 reward_buffer, length_buffer, current_reward_sum, current_episode_length):
        event = self.course.observe(self.env.course_counts.drain())
        if runner.writer is not None:
            metrics = event['evaluated_window']
            for name in ('level','strength','window_iterations','samples','episodes','success_rate'):
                runner.writer.add_scalar('Curriculum/'+name,metrics[name],iteration)
            for name,value in metrics['fractions'].items():
                runner.writer.add_scalar('Curriculum/'+name+'_within_fraction',value,iteration)
        # Every decision (including a failed gate) is observable without TB.
        # The event is already computed for training; no extra rollout/reduction.
        if self.logging.jsonl.enabled:
            with self.events.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps({'iteration':iteration,**event},allow_nan=False)+'\n')
        if self.logging.console.enabled:
            metrics = event['evaluated_window']
            gates = ', '.join(f'{name}={value:.1%}' for name,value in metrics['fractions'].items())
            print(f"DR curriculum: level={event['level']}, strength={event['strength']:.0%}, "
                  f"upgraded={event['upgraded']}, window={metrics['window_iterations']}, "
                  f"success={metrics['success_rate']:.1%}, {gates}",flush=True)
        if not event['upgraded']:
            return obs
        self.apply()
        # Reset at a PPO boundary, so physical parameters are sampled under the
        # new strength before any new-window data; never run extra evaluation.
        with torch.inference_mode():
            obs,_ = runner.env.reset()
            runner.alg.policy.reset(torch.ones(runner.env.num_envs,device=runner.env.device,dtype=torch.bool))
        self.env.course_counts.drain()
        reward_buffer.clear()
        length_buffer.clear()
        current_reward_sum.zero_()
        current_episode_length.zero_()
        return obs
