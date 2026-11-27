"""New-project training entrypoint: no legacy task imports and no automatic data selection."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

from rl_infra.config.runtime import compose_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root')
    parser.add_argument('--preflight', action='store_true', help='Check inputs and runner configuration without launching simulation')
    parser.add_argument('--gui', action='store_true', help='Show Isaac Sim (default headless)')
    parser.add_argument('--run-name', help='New run directory name, never overwritten')
    parser.add_argument('--rerun-url', help='Rerun SDK endpoint, for example 127.0.0.1:9876')
    parser.add_argument('--rerun-recording-id', help='Shared recording name for local model rendering')
    parser.add_argument('--rerun-envs', type=int, default=1, help='Number of live training environments to visualize (default: env_0 only)')
    parser.add_argument('--rerun-every', type=int, default=5, help='Log every N control steps')
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_args(argv)
    if args.rerun_envs <= 0 or args.rerun_every <= 0:
        parser.error('--rerun-envs and --rerun-every must be positive')
    started = boundary = time.perf_counter()
    timing = {}
    def mark(name):
        nonlocal boundary
        now = time.perf_counter()
        timing[name] = now-boundary
        boundary = now
    app, env, directory = None, None, None
    try:
        experiment = compose_experiment(args.project_root, args.overrides)
        c, paths = experiment.config, experiment.paths()
        from rl_infra.config.capabilities import is_retired_go2_training_route
        if is_retired_go2_training_route(c):
            raise ValueError(
                'Go2 reference-tracking training must use the registered go2_shared composition; '
                'the parallel RSL/tracking_shared Go2 route has been retired. Select an explicit '
                'go2_shared experiment and configure its observation terms/history/future windows.'
            )
        if c.get('runtime') == 'go2_shared':
            from rl_infra.learning.runtime.go2.runner import train
            return train(experiment, args)
        if c.get('runtime') == 'tracking_shared':
            from rl_infra.learning.runtime.tracking.entrypoint import train
            return train(experiment, args)
        if c.get('runtime') == 'ohmyamp':
            from rl_infra.learning.algorithm.multi_turn_runtime import train
            return train(experiment, args)
        from rl_infra.learning.algorithm.rsl import load_rsl, make_runner, restore, remaining_iterations, runner_config
        fork = load_rsl(paths['machine.rsl_rl_dir'])
        from rl_infra.learning.preflight import preflight
        motion, asset, policy, contract_hash = preflight(experiment)
        mark('configuration_and_preflight_s')
        if args.preflight:
            print(json.dumps({'status': 'preflight_passed', 'simulation_verified': False,
                              'fork': fork, 'policy_interface': policy, 'runner_config': runner_config(c)}, indent=2))
            return 0
        import torch
        if c.machine.device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable; run Isaac Lab training on a configured GPU server')
        run_name = args.run_name or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        if not run_name or run_name in ('.','..') or '/' in run_name or '\\' in run_name:
            raise ValueError('--run-name must be a directory name, not a path')
        directory = experiment.snapshot(Path(paths['machine.runs_dir']) / c.name / run_name)
        (directory/'rsl_manifest.json').write_text(json.dumps(fork, indent=2)+'\n', encoding='utf-8')
        from isaaclab.app import AppLauncher
        mark('snapshot_and_runtime_import_s')
        app = AppLauncher(headless=not args.gui, device=c.machine.device).app
        mark('simulation_app_startup_s')
        # Backend imports must follow SimulationApp startup.
        from rl_infra.backends.isaaclab.joint_env import JointReferenceEnv, environment_config
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        env_cfg = environment_config(c, asset, Path(paths['sim.robot.models.isaaclab.asset_manifest']), motion, directory/'asset_cache')
        rerun_options = None if args.rerun_url is None else {
            'url':args.rerun_url,'count':args.rerun_envs,'every':args.rerun_every,
            'recording_id':args.rerun_recording_id}
        env = RslRlVecEnvWrapper(JointReferenceEnv(env_cfg, c, motion, asset,rerun_options), clip_actions=None)
        mark('environment_creation_s')
        from rl_infra.policy.contract import interface
        from rl_infra.learning.preflight import contract_digest
        topology = {'link_names':list(env.unwrapped.robot.body_names),
                    'shape_count':env.unwrapped.robot.root_physx_view.max_shapes,
                    'shape_order':'PhysX articulation material-property index'}
        policy.update(interface(c,motion.arrays['joint_names'].tolist(),topology))
        contract_hash = contract_digest(c,policy)
        (directory/'policy_interface.json').write_text(json.dumps(policy, indent=2)+'\n', encoding='utf-8')
        runner = make_runner(env, c, directory, contract_hash)
        mark('runner_creation_s')
        completed = restore(runner, c, paths['train.checkpoint'], contract_hash)
        mark('checkpoint_restore_s')
        count = remaining_iterations(c, completed)
        print(json.dumps({'resume_mode': c.train.resume_mode, 'completed_iterations': completed,
                          'iterations_to_run': count, 'learning_rate': runner.alg.learning_rate,
                          'normalization': c.observation.normalization, 'rsl_rl': fork}, indent=2))
        runner.learn(num_learning_iterations=count,
                     init_at_random_ep_len=c.train.randomize_initial_episode_length)
        mark('training_loop_including_checkpoints_s')
        timing['total_before_shutdown_s'] = time.perf_counter()-started
        (directory/'training_result.json').write_text(json.dumps({
            'status': 'completed', 'completed_iterations': runner.current_learning_iteration+1,
            'checkpoint': f'model_{runner.current_learning_iteration}.pt', 'contract_sha256': contract_hash,
            'wall_clock':timing}, indent=2)+'\n')
        return 0
    except Exception as exc:
        print(f'Training error: {exc}', file=sys.stderr)
        if directory is not None:
            (directory/'training_error.json').write_text(json.dumps({'error': str(exc)}, indent=2)+'\n')
        return 1
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            if app is not None:
                app.close()


if __name__ == '__main__':
    raise SystemExit(main())
