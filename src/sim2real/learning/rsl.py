"""Explicit vendored RSL loading, runner config and new-run resume semantics."""
import importlib
import json
from pathlib import Path
import sys

from omegaconf import OmegaConf


def load_rsl(path):
    path = Path(path).resolve()
    expected = path/'rsl_rl/__init__.py'
    if not expected.is_file():
        raise ValueError(f'RSL-RL fork missing: {expected}')
    if 'rsl_rl' in sys.modules and Path(sys.modules['rsl_rl'].__file__).resolve() != expected:
        raise ValueError('Another RSL-RL is already imported; use a fresh process')
    sys.path.insert(0, str(path))
    module = importlib.import_module('rsl_rl')
    if (Path(module.__file__).resolve() != expected or module.__version__ != '3.0.1+ad.v1'
            or module.__fork_name__ != 'rsl_rl_ad_v1'):
        raise ValueError('Unexpected RSL-RL source/version')
    return {'path': str(expected), 'version': module.__version__, 'fork': module.__fork_name__}


def runner_config(c):
    from sim2real.policy.action_std import resolve_noise_std_mode
    algorithm = OmegaConf.to_container(c.algorithm, resolve=True)
    algorithm.pop('name')
    algorithm['class_name'] = 'PPO'
    algorithm['diagnostics_enabled'] = any(output.enabled for output in c.logging.values())
    n = c.network
    return {'num_steps_per_env': c.train.steps_per_env, 'save_interval': c.train.save_interval,
            'logger': 'tensorboard' if c.logging.tensorboard.enabled else 'none',
            'collect_episode_logs': c.logging.tensorboard.enabled,
            'console_logging': c.logging.console.enabled,
            'obs_groups': {'policy': ['policy'], 'critic': ['critic']},
            'algorithm': algorithm,
            'policy': {'class_name': 'ActorCritic', 'actor_hidden_dims': list(n.actor_hidden_dims),
                       'critic_hidden_dims': list(n.critic_hidden_dims), 'activation': n.activation,
                       'init_noise_std': n.init_noise_std, 'min_noise_std': n.min_noise_std, 'max_noise_std': n.max_noise_std,
                       'std_mode': resolve_noise_std_mode(n.noise_std_mode),
                       'noise_std_type': 'log', 'actor_obs_normalization': c.observation.normalization == 'running',
                       'critic_obs_normalization': c.observation.normalization == 'running'}}


def make_runner(env, config, directory, contract_hash):
    from rsl_rl.runners import OnPolicyRunner
    from sim2real.learning.metrics import TrackingRewardPercent
    reward_percent = (TrackingRewardPercent(config.reward, config.sim.dt * config.sim.decimation)
                      if any(output.enabled for output in config.logging.values()) else None)

    class ProjectRunner(OnPolicyRunner):
        def _prepare_logging_writer(self):
            if config.logging.tensorboard.enabled:
                return super()._prepare_logging_writer()
            self.logger_type = 'none'
            self.writer = None

        def log(self, locs, *args, **kwargs):
            # No diagnostic reductions, device-to-host copies or formatting when
            # there is no output consumer. Curriculum owns its separate counts.
            if not any(output.enabled for output in config.logging.values()):
                return
            target = getattr(self.env,'unwrapped',self.env)
            if not hasattr(target,'metrics'):
                if self.writer is not None:
                    return super().log(locs,*args,**kwargs)
                return
            from sim2real.learning.metrics import ScalarFilter, compact_metrics
            writer = self.writer
            if writer is not None:
                try:
                    self.writer = ScalarFilter(writer)
                    super().log(locs,*args,**kwargs)
                finally:
                    self.writer = writer
            import json
            if hasattr(target,'record_rollout_metrics'):
                target.record_rollout_metrics()
            self.capability_metrics = target.metrics.drain()
            metrics = compact_metrics(self.capability_metrics)
            metrics.update(reward_percent(metrics))
            iteration = locs['it']
            if writer is not None:
                for name,value in metrics.items():
                    writer.add_scalar(name,value,iteration)
            # The base writer already emitted PPO scalars. Add them only to
            # JSONL/console data here, avoiding duplicate TensorBoard records.
            metrics.update({name if name.startswith('PPO/') else 'Loss/'+name:value
                            for name,value in locs['loss_dict'].items()})
            if config.logging.jsonl.enabled:
                with (Path(self.log_dir)/'metrics.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps({'iteration':iteration,**metrics},allow_nan=False)+'\n')
            selected = ['Tracking/foot_position_rms_m','Tracking/joint_position_rms_rad',
                        'Termination/failure_episode_fraction','Reset/joint_noise_amplitude_rad']
            if config.logging.console.enabled:
                print('Tracking metrics: '+', '.join(f'{key}={metrics[key]:.4f}' for key in selected if key in metrics))
                if writer is None:
                    print('PPO: '+', '.join(f'{key}={value:.5g}' for key,value in locs['loss_dict'].items()))

        def save(self, path, infos=None):
            sampler = getattr(self.env.unwrapped,'adaptive_sampler',None)
            super().save(path, infos={'schema_version': '2.0', 'contract_sha256': contract_hash,
                                     'completed_iterations': self.current_learning_iteration+1,
                                     'rsi_state':sampler.state_dict() if sampler is not None else None})
    runner = ProjectRunner(env, runner_config(config), log_dir=str(directory), device=config.machine.device)
    if config.randomization.enabled and config.randomization.capability.enabled:
        from sim2real.learning.unified_curriculum import UnifiedController
        runner.capability_curriculum = UnifiedController(env,config.randomization.capability,directory)
    return runner


def restore(runner, config, path, contract_hash):
    import torch
    mode = config.train.resume_mode
    if mode == 'none':
        return 0
    checkpoint = torch.load(path, map_location=runner.device, weights_only=False)
    if mode == 'full':
        info = checkpoint.get('infos') or {}
        if info.get('contract_sha256') != contract_hash:
            raise ValueError('Full resume requires matching new-project policy/task/asset/motion contract')
        completed = info.get('completed_iterations')
        if type(completed) is not int or completed != checkpoint['iter']+1:
            raise ValueError('Missing or inconsistent completed iteration metadata')
        sampler = runner.env.unwrapped.adaptive_sampler
        if info.get('schema_version') != '2.0':
            raise ValueError('Full resume requires current checkpoint metadata schema 2.0')
        course_enabled = config.randomization.enabled and config.randomization.capability.enabled
        if course_enabled and checkpoint.get('capability_curriculum_state_dict') is None:
            raise ValueError('Full resume requires saved DR curriculum state')
        if sampler is not None and info.get('rsi_state') is None:
            raise ValueError('Full resume requires saved adaptive RSI state')
        runner.load_checkpoint(checkpoint, load_optimizer=True)
        if sampler is not None:
            sampler.load_state_dict(info['rsi_state'])
        # Apply restored DR strength and RSI probabilities to fresh episodes;
        # do not continue reset states sampled under the initial curriculum.
        runner.env.reset()
        runner.current_learning_iteration = completed
    elif mode == 'finetune':
        # Stage transition: preserve Actor/Critic AND observation statistics;
        # intentionally start a new optimizer and stage-local curriculum clock.
        from sim2real.policy.tensor import validate_interface
        if config.train.finetune_load_curriculum:
            state = checkpoint.get('capability_curriculum_state_dict')
            if state is None or runner.capability_curriculum is None:
                raise ValueError('Finetune curriculum restore requested but checkpoint/runner has no curriculum')
        saved = json.loads((Path(path).parent/'policy_interface.json').read_text())
        names = runner.env.unwrapped.motion.arrays['joint_names'].tolist()
        if config.train.finetune_reset_critic:
            if config.train.finetune_load_optimizer:
                raise ValueError('Resetting critic requires a fresh optimizer')
            # Validate all Actor/action semantics using the original critic layout.
            from omegaconf import OmegaConf
            from sim2real.config.schema import Experiment
            old = OmegaConf.merge(OmegaConf.structured(Experiment),
                                 OmegaConf.load(Path(path).parent/'resolved_config.yaml'))
            compatible = OmegaConf.create(OmegaConf.to_container(config,resolve=True))
            compatible.observation.critic_terms = old.observation.critic_terms
            compatible.observation.critic_history_terms = old.observation.critic_history_terms
            validate_interface(compatible,saved,names)
            current = runner.alg.policy.state_dict()
            actor = {k:v for k,v in checkpoint['model_state_dict'].items()
                     if k.startswith(('actor.', 'actor_obs_normalizer.')) or k in ('std','log_std')}
            expected = {k for k in current if k.startswith(('actor.', 'actor_obs_normalizer.')) or k in ('std','log_std')}
            if set(actor) != expected or any(actor[k].shape != current[k].shape for k in expected):
                raise ValueError('Actor parameters do not match checkpoint'
                                 '（注意 noise_std_mode：fixed/constant/variable 的 log_std 形状不同）')
            current.update(actor)
            runner.alg.policy.load_state_dict(current, strict=True)
            print('Finetune: Actor/normalizer restored; Critic/critic normalizer reinitialized')
        else:
            robot = runner.env.unwrapped.robot
            topology = {'link_names':list(robot.body_names),
                        'shape_count':robot.root_physx_view.max_shapes,
                        'shape_order':'PhysX articulation material-property index'}
            validate_interface(config,saved,names,topology=topology)
            runner.alg.policy.load_state_dict(checkpoint['model_state_dict'], strict=True)
        if config.train.finetune_load_curriculum:
            runner.capability_curriculum.load_state_dict(state)
            # Initial episodes were sampled before loading the saved level.
            # Reset once here so physical parameters/noise match that level.
            runner.env.reset()
        if config.train.finetune_load_optimizer:
            runner.alg.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            rate = (runner.alg.optimizer.param_groups[0]['lr'] if runner.alg.schedule == 'adaptive' and not config.train.finetune_override_learning_rate
                    else config.algorithm.learning_rate)
            runner.alg.learning_rate = rate
            for group in runner.alg.optimizer.param_groups:
                group['lr'] = rate
        runner.current_learning_iteration = 0
    else:
        # Load weights only; fresh normalization, optimizer and iteration state.
        current = runner.alg.policy.state_dict()
        weights = {k:v for k,v in checkpoint['model_state_dict'].items() if 'normalizer' not in k}
        expected = {k for k in current if 'normalizer' not in k}
        if set(weights) != expected:
            raise ValueError('Policy weights do not match the configured architecture')
        current.update(weights)
        runner.alg.policy.load_state_dict(current, strict=True)
        runner.current_learning_iteration = 0
    if mode == 'finetune' and config.train.finetune_keep_iteration:
        # Keep the clock used by restored curriculum upgrade/recovery timestamps.
        runner.current_learning_iteration = int(checkpoint['iter'])+1
    return runner.current_learning_iteration


def remaining_iterations(config, completed):
    count = config.train.iterations if config.train.iteration_mode == 'additional' else config.train.iterations-completed
    if count <= 0:
        raise ValueError(f'Total iteration target is already reached ({completed})')
    return count
