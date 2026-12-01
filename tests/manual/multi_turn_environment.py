"""GPU parity audit in separate processes; source and merged receive identical action sequences.

    python tests/manual/multi_turn_environment.py source --source /path/OhMyAMP_MultiTurn --output outputs/amp-sync/env
    python tests/manual/multi_turn_environment.py merged --source /path/OhMyAMP_MultiTurn --output outputs/amp-sync/env
    python tests/manual/multi_turn_environment.py compare --output outputs/amp-sync/env

The source is required for capture and command parity only; production training never imports it.
"""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def command_parity():
    """Exercise curriculum growth, ±2pi integration, completion latch, and jittered holding."""
    import torch
    from omegaconf import OmegaConf
    from ohmyamp.mdp.commands import TurnCommand as Old, TurnCommandCfg as OldCfg
    from rl_infra.backends.isaaclab.multi_turn.commands import (
        TurnCommand as New,
        TurnCommandCfg as NewCfg,
    )
    from rl_infra.config.experiment import compose_experiment

    kwargs = OmegaConf.to_container(
        compose_experiment(ROOT, ['experiment=amp_multi_turn']).config.task.command
    )
    n = 8
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
            joint_vel=torch.zeros(n, 12),
        )
    )
    env = SimpleNamespace(
        scene={'robot': robot},
        num_envs=n,
        device='cpu',
        step_dt=0.02,
        episode_length_buf=torch.zeros(n, dtype=torch.long),
    )
    old, new = Old(OldCfg(**kwargs), env), New(NewCfg(**kwargs), env)
    ids = torch.arange(n)
    for count in [0, 50000, 300000, 599995, 700000]:
        for term in [old, new]:
            term._reset_counter = count
            torch.manual_seed(51)
            term._resample_command(ids)
        torch.testing.assert_close(old.target_yaw, new.target_yaw, rtol=0, atol=0)
        torch.testing.assert_close(old.turn_rate, new.turn_rate, rtol=0, atol=0)
    targets = torch.tensor(
        [2 * torch.pi, -2 * torch.pi, torch.pi, -torch.pi, 0.15, -0.15, 1.0, -1.0]
    )
    for term in [old, new]:
        term.target_yaw[:] = targets
    checked = 0
    for step in range(500):
        angle = torch.sign(targets) * torch.minimum(torch.full((n,), step * 0.03), targets.abs())
        robot.data.root_quat_w[:, 0] = torch.cos(angle * 0.5)
        robot.data.root_quat_w[:, 3] = torch.sin(angle * 0.5)
        robot.data.joint_vel[:] = 0.6 if step % 23 == 0 else 0.0
        env.episode_length_buf[:] = step
        old._update_command()
        new._update_command()
        for name in [
            'command',
            'reference_yaw',
            'accumulated_yaw',
            'reference_rate',
            'yaw_rate',
            'completed',
            'settled',
            'success',
            '_still_frac',
            '_hold_steps',
        ]:
            torch.testing.assert_close(getattr(old, name), getattr(new, name), rtol=0, atol=0)
            checked += 1
    assert bool(
        old.success.all()
    ), 'Probe must reach the stop-check, not merely compare inactive flags'
    return {'steps': 500, 'tensor_comparisons': checked, 'max_error': 0.0, 'all_success': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['source', 'merged', 'compare'])
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=650)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    import numpy as np

    if args.mode == 'compare':
        report = {}
        with np.load(args.output / 'source.npz') as old, np.load(args.output / 'merged.npz') as new:
            assert set(old.files) == set(new.files)
            for key in old:
                np.testing.assert_array_equal(old[key], new[key], err_msg=key)
                report[key] = {'shape': list(old[key].shape), 'max_error': 0.0}
        (args.output / 'parity.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
        return
    if args.source is None:
        parser.error('--source is required for independent capture')
    sys.path.insert(0, str(args.source.resolve()))
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device='cuda:0').app
    env = None
    try:
        import torch
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab.utils.io import dump_yaml
        from rl_infra.config.experiment import compose_experiment

        if args.mode == 'source':
            from ohmyamp.envs.amp_turn_env import AMPTurnEnvCfg, AMPManagerBasedRLEnv

            cfg = AMPTurnEnvCfg()
            cfg.scene.num_envs = 16
            cfg.seed = 42
        else:
            from rl_infra.backends.isaaclab.multi_turn.environment import (
                environment_config,
                AMPManagerBasedRLEnv,
            )

            exp = compose_experiment(ROOT, ['experiment=amp_multi_turn', 'train.num_envs=16'])
            cfg = environment_config(exp.config, exp.paths(), args.output / 'asset_cache')
        env = RslRlVecEnvWrapper(AMPManagerBasedRLEnv(cfg), clip_actions=None)
        dump_yaml(str(args.output / f'{args.mode}-env.yaml'), cfg)
        robot = env.unwrapped.scene['robot']
        command = env.unwrapped.command_manager.get_term('turn')
        arrays = {}
        for name, value in [
            ('masses', robot.root_physx_view.get_masses()),
            ('inertias', robot.root_physx_view.get_inertias()),
            ('coms', robot.root_physx_view.get_coms()),
            ('materials', robot.root_physx_view.get_material_properties()),
            ('stiffness', robot.data.joint_stiffness),
            ('damping', robot.data.joint_damping),
            ('armature', robot.data.joint_armature),
            ('friction', robot.data.joint_friction_coeff),
            ('delays', env.unwrapped._action_delay),
            ('targets', command.target_yaw),
            ('rates', command.turn_rate),
            ('initial_raw', env.unwrapped._raw_robot_state()),
        ]:
            arrays[name] = value.detach().cpu().numpy().copy()
        records = {
            name: []
            for name in [
                'policy',
                'critic',
                'raw',
                'reward',
                'disc',
                'terminated',
                'reward_terms',
                'command',
                'delays_after_step',
            ]
        }
        with torch.no_grad():
            for step in range(args.steps):
                action = 0.15 * torch.sin(
                    torch.arange(16 * 12, device='cuda').reshape(16, 12) * 0.07 + step * 0.11
                )
                if step <= 20:
                    action.zero_()
                obs, reward, done, extra = env.step(action)
                for name, value in [
                    ('policy', obs['policy']),
                    ('critic', obs['critic']),
                    ('raw', env.unwrapped._raw_robot_state()),
                    ('reward', reward),
                    ('disc', extra['disc_obs']),
                    ('terminated', done),
                    ('reward_terms', env.unwrapped.reward_manager._step_reward),
                    ('command', command.command),
                    ('delays_after_step', env.unwrapped._action_delay),
                ]:
                    records[name].append(value.detach().cpu().numpy().copy())
        arrays.update({key: np.stack(value) for key, value in records.items()})
        np.savez_compressed(args.output / f'{args.mode}.npz', **arrays)
        if args.mode == 'merged':
            report = command_parity()
            (args.output / 'command-parity.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f'PARITY_CAPTURE_COMPLETE {args.mode}')
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == '__main__':
    main()
