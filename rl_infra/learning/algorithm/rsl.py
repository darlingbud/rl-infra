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
    from rl_infra.learning.network.noise import resolve_noise_std_mode
    algorithm = OmegaConf.to_container(c.algorithm, resolve=True)
    algorithm.pop('name')
    algorithm.pop('runner')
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
    from rl_infra.learning.metrics.tracking import TrackingRewardPercent
    reward_percent = (TrackingRewardPercent(config.reward, config.sim.dt * config.sim.decimation)
                      if any(output.enabled for output in config.logging.values()) else None)

    class ProjectRunner(OnPolicyRunner):
        # 未登记指标组的提示只打一次，避免每轮刷屏。
        _ungrouped_groups_reported = False

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # 初始化只作用于新建策略的 t=0 权重；恢复流程随后会用检查点覆盖。
            # 测试替身（patch 掉的 OnPolicyRunner）没有 policy 属性，跳过初始化。
            policy = getattr(self, 'policy', None)
            if policy is None:
                return
            from rl_infra.learning.network.initialization import apply_network_init
            apply_network_init(policy, config)

        def _prepare_logging_writer(self):
            if config.logging.tensorboard.enabled:
                return super()._prepare_logging_writer()
            self.logger_type = 'none'
            self.writer = None

        def log(self, locs, *args, **kwargs):
            # No diagnostic reductions, device-to-host copies or formatting when
            # there is no output consumer.
            if not any(output.enabled for output in config.logging.values()):
                return
            target = getattr(self.env,'unwrapped',self.env)
            if not hasattr(target,'metrics'):
                if self.writer is not None:
                    return super().log(locs,*args,**kwargs)
                return
            from rl_infra.infrastructure.logging.output import ScalarFilter, compact_metrics
            from rl_infra.infrastructure.logging import groups as metric_groups
            writer = self.writer
            tensorboard_groups = tuple(config.logging.tensorboard.groups)
            if writer is not None:
                try:
                    # 过滤器同时负责去重与按组过滤：基础 runner 自己写的 loss_dict 与原生标量
                    # 也走同一个 writer，包住它才能对两边一致地按组选择。
                    self.writer = ScalarFilter(writer,tensorboard_groups)
                    super().log(locs,*args,**kwargs)
                finally:
                    self.writer = writer
            import json
            if hasattr(target,'record_rollout_metrics'):
                target.record_rollout_metrics()
            metrics = compact_metrics(target.metrics.drain())
            metrics.update(reward_percent(metrics))
            iteration = locs['it']
            if writer is not None:
                scalars = ScalarFilter(writer,tensorboard_groups)
                for name,value in metrics.items():
                    scalars.add_scalar(name,value,iteration)
            # rsl_rl 原生 loss 键没有前缀，与基础 runner 同一规则归入 Loss 组；
            # PPO/、Disc/ 等自带组名的键原样保留。
            metrics.update({name if '/' in name else 'Loss/'+name:value
                            for name,value in locs['loss_dict'].items()})
            ungrouped = metric_groups.unknown_groups(metrics)
            if ungrouped and not self._ungrouped_groups_reported:
                # 新前缀没登记进 metric_groups.GROUPS 时提示一次：按组选择的档位会整组丢掉它。
                self._ungrouped_groups_reported = True
                print('Warning: 未登记的指标组（按组选择时会被整组丢弃）: '+', '.join(ungrouped))
            if config.logging.jsonl.enabled:
                with (Path(self.log_dir)/'metrics.jsonl').open('a',encoding='utf-8') as stream:
                    row = {'iteration':iteration,
                           **metric_groups.select(metrics,config.logging.jsonl.groups)}
                    stream.write(json.dumps(row,allow_nan=False)+'\n')
            if config.logging.console.enabled:
                selected = list(config.logging.console.metrics)
                if selected:
                    print('Selected metrics: '+', '.join(f'{key}={metrics[key]:.4f}'
                                                         for key in selected if key in metrics))
                if writer is None:
                    print('PPO: '+', '.join(f'{key}={value:.5g}' for key,value in locs['loss_dict'].items()))

        def save(self, path, infos=None):
            from .checkpoints import save_checkpoint
            sampler = getattr(self.env.unwrapped,'adaptive_sampler',None)
            trainer = getattr(self,'amp_trainer',None)
            metadata = {'schema_version': '2.0', 'contract_sha256': contract_hash,
                                     'completed_iterations': self.current_learning_iteration+1,
                                     'rsi_state':sampler.state_dict() if sampler is not None else None,
                                     'amp_state':trainer.state_dict() if trainer is not None else None}
            save_checkpoint(path, lambda staged: super(ProjectRunner, self).save(staged, infos=metadata),
                            config.train.keep_last_checkpoints)
    runner_cfg = runner_config(config)
    if config.algorithm.name == 'amp_ppo':
        # 判别器算法类通过 rsl_rl runner 模块命名空间解析（eval(class_name)）。
        from rl_infra.learning.amp.ppo import register_algorithm
        register_algorithm('AmpPPO')
        runner_cfg['algorithm']['class_name'] = 'AmpPPO'
    runner = ProjectRunner(env, runner_cfg, log_dir=str(directory), device=config.machine.device)
    if config.algorithm.name == 'amp_ppo':
        runner.amp_trainer = _build_amp_runtime(config, env, runner)
    return runner


def _build_amp_runtime(config, env, runner):
    """装配判别器运行时：训练器 + 专家采样器，挂到 runner 与 alg 上。

    对应 MimicKit `AMPModel`（判别器）+ `AMPAgent`（replay/归一化/优化器）的装配。
    """
    from rl_infra.learning.amp.expert import ExpertDiscObservations
    from rl_infra.learning.amp.trainer import DiscriminatorTrainer
    target = getattr(env,'unwrapped',env)
    expert = ExpertDiscObservations(target.amp_motion_clips(),
                                    keybody_names=list(config.task.foot_names),
                                    num_obs_steps=int(config.amp.num_obs_steps),
                                    control_dt=float(config.sim.dt*config.sim.decimation),
                                    duration_time=float(config.amp.duration_time),
                                    device=config.machine.device,
                                    global_obs=bool(config.amp.global_obs),
                                    root_height_obs=bool(config.amp.root_height_obs),
                                    dof_vel_obs=bool(config.amp.dof_vel_obs))
    trainer = DiscriminatorTrainer(config.amp, expert.obs_dim, device=config.machine.device)
    runner.alg.attach_amp(trainer, target.amp_obs_source(), expert)
    return trainer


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
        if sampler is not None and info.get('rsi_state') is None:
            raise ValueError('Full resume requires saved adaptive RSI state')
        if config.algorithm.name == 'amp_ppo' and info.get('amp_state') is None:
            raise ValueError('Full resume requires saved AMP discriminator state')
        runner.load_checkpoint(checkpoint, load_optimizer=True)
        if sampler is not None:
            sampler.load_state_dict(info['rsi_state'])
        if config.algorithm.name == 'amp_ppo':
            runner.amp_trainer.load_state_dict(info['amp_state'])
        # Apply the restored RSI probabilities to fresh episodes; do not
        # continue reset states sampled under the previous configuration.
        runner.env.reset()
        runner.current_learning_iteration = completed
    elif mode == 'finetune':
        # Stage transition: preserve Actor/Critic AND observation statistics;
        # intentionally start a new optimizer and a stage-local iteration clock.
        from rl_infra.learning.action.tensor import validate_interface
        saved = json.loads((Path(path).parent/'policy_interface.json').read_text())
        names = runner.env.unwrapped.motion.arrays['joint_names'].tolist()
        if config.train.finetune_reset_critic:
            if config.train.finetune_load_optimizer:
                raise ValueError('Resetting critic requires a fresh optimizer')
            # Validate all Actor/action semantics using the original critic layout.
            from omegaconf import OmegaConf
            from rl_infra.config.schema import Experiment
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
        # Keep the checkpoint's iteration clock when requested.
        runner.current_learning_iteration = int(checkpoint['iter'])+1
    return runner.current_learning_iteration


def remaining_iterations(config, completed):
    count = config.train.iterations if config.train.iteration_mode == 'additional' else config.train.iterations-completed
    if count <= 0:
        raise ValueError(f'Total iteration target is already reached ({completed})')
    return count
