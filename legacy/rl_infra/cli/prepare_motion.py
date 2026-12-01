"""Convert one upstream NPZ into a validated v1 training motion bundle."""

import argparse
import json
from pathlib import Path
import sys

from rl_infra.environment.motion.prepare_npz import prepare_npz
from rl_infra.environment.motion.validation import MotionValidationError


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--adapter", choices=("canonical", "gmr", "human2go2", "keyframe-studio",
                                             "unitree-recording"), required=True)
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--time-grid", choices=("strict", "retime"), default="strict")
    parser.add_argument("--contact-geometry", choices=("points", "collision_spheres"), default="points")
    parser.add_argument("--base-height-offset", type=float, default=0.0)
    parser.add_argument("--trim-start-s", type=float, help="Drop source samples before this elapsed second")
    parser.add_argument("--trim-end-s", type=float, help="Drop source samples after this elapsed second")
    parser.add_argument("--motion-id", required=True)
    parser.add_argument("--revision", default="prepared-v1")
    parser.add_argument("--joint-names", help="Comma-separated source column names; required when NPZ has none")
    parser.add_argument("--quaternion-order", choices=("wxyz", "xyzw"))
    parser.add_argument("--contacts", choices=("preserve", "infer", "unknown"), default="preserve")
    parser.add_argument("--loop", choices=("none", "repeat"), default="none")
    parser.add_argument("--ground-height", type=float, default=0.0)
    parser.add_argument("--world-origin", default="upstream world origin; no recentering")
    args = parser.parse_args(argv)
    names = None if args.joint_names is None else [item.strip() for item in args.joint_names.split(",") if item.strip()]
    try:
        result = prepare_npz(args.source, args.asset, args.output, adapter=args.adapter, fps=args.fps,
            motion_id=args.motion_id, revision=args.revision, joint_names=names,
            quaternion_order=args.quaternion_order, contacts_mode=args.contacts, loop=args.loop,
            ground_height=args.ground_height, world_origin=args.world_origin,
            time_grid=args.time_grid, contact_geometry=args.contact_geometry,
            base_height_offset=args.base_height_offset,
            trim_start_s=args.trim_start_s, trim_end_s=args.trim_end_s)
    except (MotionValidationError, FileNotFoundError, KeyError, TypeError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({"status": "prepared", "output": str(args.output.resolve()), "validation": result},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
