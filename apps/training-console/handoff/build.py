#!/usr/bin/env python3
"""Package only the explicit handoff documents/examples, never local runtime data."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    names = ['README.md', 'openapi.json', 'build.py', 'examples/client.py',
             'examples/callback_receiver.py', 'examples/test_client.py',
             'examples/fixtures/motion-bundle.zip', 'examples/fixtures/keyframe-studio.npz',
             'examples/fixtures/preview-bundle.json', 'examples/fixtures/preview-keyframe.json',
             'examples/fixtures/SHA256SUMS']
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checksums = []
    with ZipFile(args.out, 'w', compression=ZIP_DEFLATED) as archive:
        for name in names:
            raw = (root / name).read_bytes()
            checksums.append(hashlib.sha256(raw).hexdigest() + '  ' + name + '\n')
            archive.writestr(name, raw)
        archive.writestr('SHA256SUMS', ''.join(checksums))
    print(str(args.out.resolve()))
    print('SHA256: ' + hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == '__main__': main()
