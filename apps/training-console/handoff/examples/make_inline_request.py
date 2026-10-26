#!/usr/bin/env python3
"""Build an inline preview JSON from a local file. Does not submit or start training."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

MAX_INLINE_INPUT = 16 * 1024 * 1024


def make_request(file, revision=None, display_name=None, format='keyframe_studio_npz_v1'):
    file = Path(file)
    if not 0 < file.stat().st_size <= MAX_INLINE_INPUT:
        raise ValueError('Inline file must be 1 byte..16 MiB; use download_url for larger files')
    with file.open('rb') as stream:
        raw = stream.read(MAX_INLINE_INPUT + 1)
    if not 0 < len(raw) <= MAX_INLINE_INPUT:
        raise ValueError('File size changed or exceeds inline budget')
    digest = hashlib.sha256(raw).hexdigest()
    return {'display_name': display_name or file.stem,
            'trajectory_revision': revision or digest, 'template_id': 'mimic_action_delivery_v1',
            'trajectory': {'format': format, 'sha256': digest, 'size_bytes': len(raw),
                           'data_base64': base64.b64encode(raw).decode('ascii')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    parser.add_argument('--revision')
    parser.add_argument('--display-name')
    parser.add_argument('--format', choices=['keyframe_studio_npz_v1', 'rl_infra_motion_bundle_zip_v1'], default='keyframe_studio_npz_v1')
    args = parser.parse_args()
    print(json.dumps(make_request(args.file, args.revision, args.display_name, args.format), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    try: main()
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr); sys.exit(1)
