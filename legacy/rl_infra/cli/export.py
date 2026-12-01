"""Export a downloaded/local training checkpoint; no Isaac Lab or GPU required."""
import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)
    output = args.output or args.checkpoint.parent/f'export_{args.checkpoint.stem}'
    from rl_infra.policy.export import export_checkpoint
    result = export_checkpoint(args.checkpoint, output, args.project_root)
    print(json.dumps({'directory':str(output.resolve()), **result}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
