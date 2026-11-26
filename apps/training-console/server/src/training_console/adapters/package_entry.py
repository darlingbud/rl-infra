"""Idempotent package retry: reuse verified output, preserve incomplete attempts."""
import argparse
import hashlib
from pathlib import Path
import time
import zipfile


def main():
    from deployment_export.export import main as export
    from deployment_export.package_helpers import verify_integrity
    import sys
    options=argparse.ArgumentParser(add_help=False)
    options.add_argument('source',type=Path);options.add_argument('--output',type=Path,required=True)
    options.add_argument('--contract-dir',type=Path,required=True)
    options.add_argument('--verifier',type=Path,required=True)
    options.add_argument('--action-id',required=True);options.add_argument('--action-version',required=True)
    args,_=options.parse_known_args()
    archive=args.output.parent/(args.action_id+'-'+args.action_version+'.go2pkg.zip')
    sidecar=Path(str(archive)+'.sha256')
    if args.output.exists() and archive.exists() and sidecar.exists():
        verify_integrity(args.output)
        from deployment_export.validation import validate_package
        validate_package(args.output,args.contract_dir,args.verifier)
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=sidecar.read_text().split()[0]:
            raise ValueError('Existing package digest changed')
        with zipfile.ZipFile(archive) as stream:
            if stream.testzip() is not None:raise ValueError('Existing package CRC failed')
        print('Reusing verified package');return 0
    for path in (args.output,archive,sidecar):
        if path.exists():path.rename(path.with_name(path.name+'.incomplete-'+str(time.time_ns())))
    return export(sys.argv[1:])


if __name__=='__main__':raise SystemExit(main())
