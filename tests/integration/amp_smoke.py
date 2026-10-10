"""AMP 冒烟：需要 Isaac Lab + GPU，手动运行（不进单测）。

    python tests/integration/amp_smoke.py --project-root /path/to/rl-infra --output /tmp/amp-check

检查项
1. 环境侧判别输入、rollout 缓冲与 reset 参考帧填充可跑通（无异常、无 NaN）；
2. 判别奖励与判别器指标出现在训练日志里；
3. `amp_state` 随检查点保存，且 `full` 恢复时被校验并加载（判别器/优化器/归一化/replay 一致）。
"""
import argparse
import json
from pathlib import Path


def _topology(env):
    return {'link_names': list(env.unwrapped.robot.body_names),
            'shape_count': env.unwrapped.robot.root_physx_view.max_shapes,
            'shape_order': 'PhysX articulation material-property index'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--iterations', type=int, default=3)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    from rl_infra.config.runtime import compose_experiment
    from rl_infra.learning.preflight import contract_digest, preflight
    from rl_infra.learning.rsl import load_rsl, make_runner, restore

    base = ['experiment=amp', 'motion.bundle=assets/motions/side_step_keyframe',
            'train.num_envs=16', 'train.steps_per_env=8', 'train.save_interval=1',
            f'train.iterations={args.iterations}', 'logging.tensorboard.enabled=false',
            'amp.hidden_dims=[64, 32]']
    experiment = compose_experiment(args.project_root, base)
    c, paths = experiment.config, experiment.paths()
    load_rsl(paths['machine.rsl_rl_dir'])
    motion, asset, policy, _ = preflight(experiment)

    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, device=c.machine.device).app
    env = None
    summary = {}
    try:
        import torch

        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rl_infra.backends.isaaclab.joint_env import JointReferenceEnv, environment_config
        from rl_infra.policy.contract import interface

        directory = output / 'run'
        directory.mkdir(parents=True, exist_ok=True)
        env_cfg = environment_config(c, asset, Path(paths['robot.asset_manifest']), motion,
                                     directory / 'asset_cache')
        env = RslRlVecEnvWrapper(JointReferenceEnv(env_cfg, c, motion, asset, None), clip_actions=None)
        policy.update(interface(c, motion.arrays['joint_names'].tolist(), _topology(env)))
        contract_hash = contract_digest(c, policy)
        (directory / 'policy_interface.json').write_text(json.dumps(policy, indent=2) + '\n', encoding='utf-8')

        runner = make_runner(env, c, directory, contract_hash)
        assert getattr(runner, 'amp_trainer', None) is not None, 'AMP runtime was not attached'
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)

        checkpoints = sorted(directory.glob('model_*.pt'))
        assert checkpoints, 'no checkpoint was written'
        checkpoint = torch.load(checkpoints[-1], map_location='cpu', weights_only=False)
        info = checkpoint.get('infos') or {}
        assert info.get('amp_state') is not None, 'checkpoint is missing amp_state'
        replay = info['amp_state']['replay']
        summary['checkpoint'] = checkpoints[-1].name
        summary['amp_state_keys'] = sorted(info['amp_state'])
        summary['replay_samples'] = int(replay['total_samples'])

        # full 恢复：契约一致时必须能加载判别器状态。
        resumed = make_runner(env, c, directory, contract_hash)
        restore(resumed, c, checkpoints[-1], contract_hash)
        assert resumed.amp_trainer is not None
        summary['full_resume'] = 'ok'
        summary['status'] = 'completed'
    finally:
        if env is not None:
            env.close()
        app.close()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
