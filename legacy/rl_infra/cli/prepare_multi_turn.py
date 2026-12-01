"""Bake original OhMyAMP reference states once; training needs no external source tree."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument(
        '--output', type=Path, required=True, help='New directory, never overwritten'
    )
    args = parser.parse_args(argv)
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    constants = importlib.import_module('ohmyamp.constants')
    library_type = importlib.import_module('ohmyamp.motion.motion_lib').Go2MotionLib
    library = library_type(device='cpu', motion_weights=(0.3, 1.0, 1.0))
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / 'motion.npz'
    arrays = {f'clip_{i}': raw.numpy() for i, raw in enumerate(library.raws)}
    np.savez_compressed(
        target,
        **arrays,
        joint_names=np.array(constants.MOTION_JOINT_NAMES),
        foot_names=np.array(constants.KEY_BODY_NAMES),
    )
    files = [Path(x) for x in constants.MOTION_FILES_TURN]
    files += sorted((source / 'ohmyamp').rglob('*.py'))
    hash_file = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        'format': 'ohmyamp-raw-state-v1',
        'fps': library.fps,
        'raw_dim': 49,
        'clips': [Path(p).name for p in constants.MOTION_FILES_TURN],
        'frames': [len(raw) for raw in library.raws],
        'total_yaw_deg': library.total_yaw_deg,
        'sha256': hash_file(target),
        'source_files': {str(p.relative_to(source)): hash_file(p) for p in files},
        'urdf_sha256': hash_file(Path(constants.GO2_URDF_PATH)),
    }
    (args.output / 'motion_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(
        json.dumps(
            {
                'output': str(args.output.resolve()),
                'frames': manifest['frames'],
                'sha256': manifest['sha256'],
            },
            indent=2,
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
