"""Compare features, demo sampling, normalization and a full PPO/AMP update to the original tree.

Run in a fresh IsaacLab Python process:
    python tests/manual/multi_turn_reference.py --source /path/OhMyAMP_MultiTurn --output outputs/amp-sync/reference.json
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    import torch
    from tensordict import TensorDict
    from ohmyamp.envs.disc_obs import compute_disc_obs as original_features
    from ohmyamp.motion.motion_lib import Go2MotionLib
    from ohmyamp.learning.amp_ppo import AMPPPO as OriginalAlgorithm
    from ohmyamp.learning.normalizer import RunningNormalizer as OriginalNormalizer
    from rl_infra.config.experiment import compose_experiment
    from rl_infra.learning.algorithm.multi_turn_runtime import runner_config, runtime_manifest
    from rl_infra.learning.algorithm.multi_turn import AMPPPO, RunningNormalizer
    from rl_infra.learning.amp.multi_turn import MotionLibrary, compute_disc_obs

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    exp = compose_experiment(
        ROOT, ['experiment=amp_multi_turn', 'train.num_envs=8', f'machine.device={args.device}']
    )
    runtime_manifest(exp.config)
    old_lib = Go2MotionLib(device=args.device, motion_weights=[0.3, 1.0, 1.0])
    new_lib = MotionLibrary(
        Path(exp.paths()['motion.bundle']) / 'motion.npz', [0.3, 1.0, 1.0], device=args.device
    )
    report = {
        'device': args.device,
        'raw_clips': [],
        'max_feature_error': 0.0,
        'weighted_samples': {},
        'normalizer': {},
        'ppo_amp_update': {},
    }
    for old, new in zip(old_lib.raws, new_lib.raws):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
        a, b = original_features(old.unsqueeze(0)), compute_disc_obs(new.unsqueeze(0))
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        report['raw_clips'].append(list(old.shape))
    torch.manual_seed(71)
    a = old_lib.sample_raw_windows(12000, 10)
    torch.manual_seed(71)
    b = new_lib.sample_raw_windows(12000, 10)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    report['weighted_samples'] = {'windows': len(a), 'max_error': float((a - b).abs().max())}
    old_norm = OriginalNormalizer((490,), device=args.device)
    new_norm = RunningNormalizer((490,), device=args.device)
    for n in [8, 7, 129]:
        rows = compute_disc_obs(new_lib.sample_raw_windows(n, 10))
        old_norm.record(rows)
        new_norm.record(rows)
        torch.testing.assert_close(
            old_norm.normalize(rows), new_norm.normalize(rows), rtol=0, atol=0
        )
    report['normalizer'] = {'samples': new_norm.count, 'max_error': 0.0}

    class Environment:
        num_envs, num_actions = 8, 12

        def __init__(self, lib):
            self.unwrapped, self.lib = self, lib

        def amp_disc_obs(self):
            return torch.zeros(8, 490, device=args.device)

        def amp_demo_disc_obs(self, count):
            return compute_disc_obs(self.lib.sample_raw_windows(count, 10))

    def observations(t):
        return TensorDict(
            {
                'policy': torch.sin(
                    torch.arange(8 * 44, device=args.device).reshape(8, 44) * 0.013 + t * 0.1
                ),
                'critic': torch.cos(
                    torch.arange(8 * 19, device=args.device).reshape(8, 19) * 0.017 + t * 0.1
                ),
            },
            [8],
        )

    def update(algorithm, lib, name):
        cfg = runner_config(exp.config)
        cfg['multi_gpu'] = None
        cfg['algorithm']['class_name'] = name
        torch.manual_seed(42)
        alg = algorithm.construct_algorithm(observations(0), Environment(lib), cfg, args.device)
        with torch.inference_mode():
            for t in range(48):
                alg.act(observations(t))
                disc = compute_disc_obs(lib.sample_raw_windows(8, 10))
                alg.process_env_step(
                    observations(t + 1),
                    torch.full((8,), 0.3, device=args.device),
                    torch.zeros(8, dtype=torch.bool, device=args.device),
                    {'disc_obs': disc},
                )
            alg.compute_returns(observations(48))
        losses = alg.update()
        return alg.save(), losses

    old, old_losses = update(OriginalAlgorithm, old_lib, 'ohmyamp.learning.amp_ppo:AMPPPO')
    new, new_losses = update(AMPPPO, new_lib, 'rl_infra.learning.algorithm.multi_turn:AMPPPO')
    tensor_count = 0

    def compare(a, b, path='checkpoint'):
        nonlocal tensor_count
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0, msg=lambda m: f'{path}: {m}')
            tensor_count += 1
        elif isinstance(a, dict):
            assert set(a) == set(b), path
            for key in a:
                compare(a[key], b[key], path + '.' + str(key))
        elif isinstance(a, (list, tuple)):
            assert len(a) == len(b), path
            for i, value in enumerate(a):
                compare(value, b[i], path + f'[{i}]')
        else:
            assert a == b, (path, a, b)

    compare(old, new)
    compare(old_losses, new_losses, 'losses')
    report['ppo_amp_update'] = {
        'rollout_steps': 48,
        'environments': 8,
        'checkpoint_tensors': tensor_count,
        'max_error': 0.0,
        'losses': new_losses,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
