#!/usr/bin/env python3
"""Package only the explicit handoff documents/examples, never local runtime data."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    names = ['README.md', 'animation.md', 'inline-upload.md', 'openapi.json', 'build.py', 'examples/client.py',
             'examples/make_inline_request.py',
             'examples/callback_receiver.py', 'examples/test_client.py',
             'examples/fixtures/motion-bundle.zip', 'examples/fixtures/keyframe-studio.npz',
             'examples/fixtures/preview-bundle.json', 'examples/fixtures/preview-keyframe.json',
             'examples/fixtures/preview-inline-keyframe.json',
             'examples/fixtures/SHA256SUMS']
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checksums = []
    sources = {name: root / name for name in names}
    schema = root / 'epoch-clip.schema.json'
    sources['epoch-clip.schema.json'] = schema if schema.exists() else root.parent / 'contracts/epoch-clip.schema.json'
    with ZipFile(args.out, 'w', compression=ZIP_DEFLATED) as archive:
        for name, source in sources.items():
            raw = source.read_bytes()
            if name == 'openapi.json':
                # Repo references the canonical schema; ZIP keeps it adjacent.
                api = json.loads(raw)
                raw = (json.dumps(api, ensure_ascii=False, indent=2)
                       .replace('../contracts/epoch-clip.schema.json', './epoch-clip.schema.json') + '\n').encode('utf-8')
            checksums.append(hashlib.sha256(raw).hexdigest() + '  ' + name + '\n')
            archive.writestr(name, raw)
        archive.writestr('SHA256SUMS', ''.join(checksums))
    print(str(args.out.resolve()))
    print('SHA256: ' + hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__': main()
