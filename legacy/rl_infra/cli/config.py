"""Compose an experiment without starting Isaac Lab or a training run."""
import argparse
import sys

from omegaconf import OmegaConf
from rl_infra.config.experiment import ConfigurationError, compose_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root')
    parser.add_argument('--snapshot', help='New output directory, relative to project root or absolute')
    parser.add_argument('--check-resources', action='store_true', help='Require and inspect selected asset/motion files')
    parser.add_argument('overrides', nargs='*', help='Hydra overrides, e.g. experiment=stepping train.num_envs=64')
    args = parser.parse_args(argv)
    try:
        result = compose_experiment(args.project_root, args.overrides)
        resources = result.resources(strict=args.check_resources)
        if args.snapshot:
            path = result.snapshot(args.snapshot)
            print(f'Snapshot: {path}', file=sys.stderr)
        print(OmegaConf.to_yaml(result.config, resolve=True), end='')
        for issue in resources['issues']:
            print(f'Unresolved resource: {issue}', file=sys.stderr)
        print('Configuration only; training_ready=false', file=sys.stderr)
        return 0
    except (ConfigurationError, OSError) as exc:
        print(f'Configuration error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
