"""Launch original AMP training without loading or replacing the repository's RSL-RL fork."""

from datetime import datetime, timezone
import copy
import importlib.metadata
import importlib.util
import json
from pathlib import Path

from omegaconf import OmegaConf


def runtime_manifest(c):
    versions = {}
    for name, expected in c.runtime_versions.items():
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise ValueError(f'{name}={actual}; original AMP reproduction requires {expected}')
        versions[name] = actual
    for name in ('torch', 'isaacsim', 'numpy', 'tensordict'):
        versions[name] = importlib.metadata.version(name)
    spec = importlib.util.find_spec('rsl_rl')
    expected_root = Path(
        importlib.metadata.distribution('rsl-rl-lib').locate_file('rsl_rl')
    ).resolve()
    if spec is None or not Path(spec.origin).resolve().is_relative_to(expected_root):
        raise ValueError(
            'Original AMP requires the installed RSL-RL 5 package in a fresh process; native fork already selected'
        )
    return {'runtime': c.runtime, 'versions': versions, 'rsl_rl_path': spec.origin}


def runner_config(c):
    config = OmegaConf.to_container(c.network, resolve=True)
    config.update(
        algorithm=OmegaConf.to_container(c.algorithm, resolve=True),
        seed=c.train.seed,
        device=c.machine.device,
        num_steps_per_env=c.train.steps_per_env,
        max_iterations=c.train.iterations,
        save_interval=c.train.save_interval,
        logger='tensorboard',
        check_for_nan=True,
        clip_actions=None,
        experiment_name=c.name,
        run_name='',
        resume=c.train.resume_mode != 'none',
    )
    return config


def validate_checkpoint(c, path):
    if c.train.resume_mode == 'none':
        return
    import torch

    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    required = {
        'actor_state_dict',
        'critic_state_dict',
        'optimizer_state_dict',
        'disc_state_dict',
        'disc_optimizer_state_dict',
        'disc_obs_norm_state_dict',
        'iter',
    }
    if not required.issubset(checkpoint):
        raise ValueError(
            'Expected an original RSL-RL 5 AMP checkpoint; earlier adapted RSL-RL 3 runs are incompatible'
        )
    # Full resume must not silently use the upstream fallback to a fresh discriminator.
    widths = [49 * c.amp.num_disc_obs_steps, *c.algorithm.disc_hidden_dims]
    expected = {}
    for i, (before, after) in enumerate(zip(widths, widths[1:])):
        expected[f'layers.{2*i}.weight'] = (after, before)
        expected[f'layers.{2*i}.bias'] = (after,)
    expected.update({'logits.weight': (1, widths[-1]), 'logits.bias': (1,)})
    saved = checkpoint['disc_state_dict']
    if set(saved) != set(expected) or any(
        tuple(saved[k].shape) != shape for k, shape in expected.items()
    ):
        raise ValueError('Full resume requires the same discriminator layout and hidden dimensions')


def train(experiment, args):
    c, paths = experiment.config, experiment.paths()
    experiment.resources(strict=True)
    runtime = runtime_manifest(c)
    validate_checkpoint(c, paths['train.checkpoint'])
    config = runner_config(c)
    if args.rerun_url is not None:
        raise ValueError(
            'The original ManagerBased AMP backend does not support native Rerun; use --gui'
        )
    if args.preflight:
        print(
            json.dumps(
                {
                    'status': 'preflight_passed',
                    'simulation_verified': False,
                    'runtime': runtime,
                    'runner_config': config,
                },
                indent=2,
            )
        )
        return 0
    import torch

    if c.machine.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    name = args.run_name or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    if name in ('', '.', '..') or '/' in name or '\\' in name:
        raise ValueError('--run-name must be a directory name')
    directory = experiment.snapshot(Path(paths['machine.runs_dir']) / c.name / name)
    (directory / 'rsl_manifest.json').write_text(json.dumps(runtime, indent=2) + '\n')
    app, env = None, None
    try:
        from isaaclab.app import AppLauncher

        app = AppLauncher(headless=not args.gui, device=c.machine.device).app
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab.utils.io import dump_yaml
        from rsl_rl.runners import OnPolicyRunner
        from rl_infra.backends.isaaclab.multi_turn.environment import (
            AMPManagerBasedRLEnv,
            environment_config,
        )

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
        env_cfg = environment_config(c, paths, directory / 'asset_cache')
        env = RslRlVecEnvWrapper(AMPManagerBasedRLEnv(env_cfg), clip_actions=None)
        from .checkpoints import save_checkpoint

        class CheckpointRunner(OnPolicyRunner):
            def save(self, path, *save_args, **save_kwargs):
                return save_checkpoint(path, lambda staged: super(CheckpointRunner, self).save(staged, *save_args, **save_kwargs),
                                       c.train.keep_last_checkpoints)

        runner = CheckpointRunner(
            env, copy.deepcopy(config), log_dir=str(directory), device=c.machine.device
        )
        if c.train.resume_mode == 'full':
            runner.load(paths['train.checkpoint'], map_location=c.machine.device)
        dump_yaml(str(directory / 'params/env.yaml'), env_cfg)
        dump_yaml(str(directory / 'params/agent.yaml'), config)
        obs = env.get_observations()
        interface = {
            'schema': 'ohmyamp-rsl5-v1',
            'observations': {k: list(v.shape[1:]) for k, v in obs.items()},
            'actor_dimension': sum(obs[k].shape[-1] for k in config['obs_groups']['actor']),
            'critic_dimension': sum(obs[k].shape[-1] for k in config['obs_groups']['critic']),
            'discriminator_dimension': env.unwrapped.amp_disc_obs().shape[-1],
            'joint_names': list(env.unwrapped.scene['robot'].joint_names),
        }
        (directory / 'policy_interface.json').write_text(json.dumps(interface, indent=2) + '\n')
        # Keep upstream's checkpoint iteration semantics, including its resume starting index.
        count = (
            c.train.iterations
            if c.train.iteration_mode == 'additional'
            else max(0, c.train.iterations - runner.current_learning_iteration)
        )
        print(
            json.dumps(
                {'runtime': 'ohmyamp', 'iterations_to_run': count, 'policy_interface': interface},
                indent=2,
            )
        )
        if count:
            runner.learn(
                num_learning_iterations=count,
                init_at_random_ep_len=c.train.randomize_initial_episode_length,
            )
        (directory / 'training_result.json').write_text(
            json.dumps(
                {
                    'status': 'completed',
                    'iterations_run': count,
                    'last_iteration_index': runner.current_learning_iteration,
                },
                indent=2,
            )
            + '\n'
        )
        return 0
    except Exception as exc:
        (directory / 'training_error.json').write_text(
            json.dumps({'error': str(exc)}, indent=2) + '\n'
        )
        raise
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            if app is not None:
                app.close()
