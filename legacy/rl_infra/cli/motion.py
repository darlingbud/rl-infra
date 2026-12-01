"""Read-only motion package inspection CLI."""

import argparse
import json

from rl_infra.environment.motion.validation import MotionValidationError, inspect_motion


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Inspect motion v1 structure; does not certify training readiness")
    parser.add_argument("directory", help="Directory containing motion.npz and motion_manifest.json")
    parser.add_argument("--asset", help="Verify asset files, mappings and URDF joint limits")
    args = parser.parse_args(argv)
    try:
        inspection = inspect_motion(args.directory)
        report = inspection.report()
        if args.asset:
            from pathlib import Path
            from rl_infra.environment.robot.robot_asset import check_motion_asset
            report = check_motion_asset(inspection, Path(args.asset))
    except MotionValidationError as exc:
        print(json.dumps({"status": "failed", "training_ready": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
