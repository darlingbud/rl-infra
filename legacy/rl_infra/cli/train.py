"""Train a configured Mimic experiment."""
import argparse
import sys

from rl_infra.config.experiment import compose_experiment
from rl_infra.learning.trainer import TrainingOptions, create_trainer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root')
    parser.add_argument('--preflight', action='store_true', help='Check inputs and runner configuration without launching simulation')
    parser.add_argument('--gui', action='store_true', help='Show Isaac Sim (default headless)')
    parser.add_argument('--run-name', help='New run directory name, never overwritten')
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_args(argv)
    try:
        experiment = compose_experiment(args.project_root, args.overrides)
        options = TrainingOptions(
            preflight=args.preflight, gui=args.gui, run_name=args.run_name,
        )
        trainer = create_trainer(experiment, options)
        return trainer.train()
    except Exception as exc:
        print(f'Training error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
