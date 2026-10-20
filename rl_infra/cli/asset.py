"""Create or inspect a Go2 training URDF snapshot."""
import argparse
import json
from pathlib import Path

from rl_infra.environment.robot.robot_asset import resolve_asset, snapshot_go2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    check = subs.add_parser('check')
    check.add_argument('manifest', type=Path)
    mjcf = subs.add_parser('check-mjcf')
    mjcf.add_argument('manifest', type=Path)
    mjcf.add_argument('--load', action='store_true', help='Compile with MuJoCo and check named mappings')
    mjcf.add_argument('--timestep', type=float, default=0.005)
    snapshot = subs.add_parser('snapshot-go2')
    snapshot.add_argument('--package-root', type=Path, required=True)
    snapshot.add_argument('--license', type=Path, required=True)
    snapshot.add_argument('--source-commit', required=True)
    snapshot.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'check':
        m = resolve_asset(args.manifest)
        print(json.dumps({'asset_id': m['id'], 'files_verified': len(m['files']), 'joints': len(m['joints'])}))
    elif args.command == 'check-mjcf':
        from rl_infra.backends.mujoco.model import inspect_model, load_model
        m = inspect_model(args.manifest)
        result = {'asset_id': m['id'], 'files_verified': len(m['files']), 'loaded': False}
        if args.load:
            model, data, mapping = load_model(args.manifest, args.timestep)
            result.update(loaded=True, nq=model.nq, nv=model.nv, nu=model.nu, mapping=mapping)
        print(json.dumps(result))
    else:
        print(snapshot_go2(args.package_root, args.license, args.output, args.source_commit))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
