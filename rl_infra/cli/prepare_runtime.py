"""Prepare a native ONNX export for the single-run Unitree controller."""
import argparse
from pathlib import Path

from rl_infra.validation.deployment.runtime import prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--motion')
    parser.add_argument('--loop-mode', choices=('manifest', 'none', 'repeat'))
    parser.add_argument('--loop-stationary-s', type=float)
    prepare(parser.parse_args(argv))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
