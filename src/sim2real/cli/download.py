"""Download a remote checkpoint bundle into local imports; never export or upload."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


REMOTE_ROOT = '/home/ubuntu/work/rl-infra/runs'
REMOTE_PYTHON = '/home/ubuntu/miniconda3/envs/env_isaaclab/bin/python'
SERVERS = {'1': '1', '01': '1', 'server1': '1', '2': '2', '02': '2', 'server2': '2', '9': '9', 'vm-48-9': '9', '15': '15', 'vm-48-15': '15'}

# Read-only remote discovery. Reject a just-written checkpoint instead of copying
# a potentially incomplete save. Hashes are checked again on the local files.
REMOTE_DISCOVER = r'''
import hashlib, json, pathlib, re, sys, time
root = pathlib.Path(sys.argv[1]) / sys.argv[2]
run_name = sys.argv[3]
def checkpoints(run):
    return [p for p in run.glob('model_*.pt') if re.fullmatch(r'model_\d+\.pt', p.name)]
if run_name:
    run = root / run_name
else:
    runs = [p for p in root.iterdir() if p.is_dir() and checkpoints(p)]
    if not runs:
        raise SystemExit('No training runs with checkpoints found: ' + str(root))
    # Config creation time distinguishes new training from an older resumed run.
    run = max(runs, key=lambda p: ((p / 'resolved_config.yaml').stat().st_mtime, p.name))
files = checkpoints(run)
if not files:
    raise SystemExit('No checkpoints found: ' + str(run))
requested = sys.argv[4] if len(sys.argv) > 4 else ''
checkpoint = run / requested if requested else max(files, key=lambda p: int(p.stem.split('_')[1]))
if checkpoint not in files:
    raise SystemExit('Requested checkpoint not found: ' + str(checkpoint))
if time.time() - checkpoint.stat().st_mtime < 5:
    raise SystemExit('Latest checkpoint was just written; retry in 5 seconds.')
hashes = {}
for p in (checkpoint, run / 'resolved_config.yaml', run / 'policy_interface.json'):
    before = p.stat()
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    after = p.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise SystemExit('Remote file changed during reading; retry later: ' + str(p))
    hashes[p.name] = digest
print(json.dumps({'run': run.name, 'checkpoint': checkpoint.name, 'files': hashes}))
'''


def safe_name(value):
    if not re.fullmatch(r'\w[\w.-]*', value):
        raise argparse.ArgumentTypeError('Use a single experiment/run name, not a path.')
    return value


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(server, experiment, run_name, project_root, checkpoint=None):
    if checkpoint is not None and not re.fullmatch(r'model_\d+\.pt', checkpoint):
        raise ValueError('Checkpoint must be named model_<number>.pt')
    if checkpoint is not None and not run_name:
        raise ValueError('An explicit run name is required with --checkpoint')
    number = SERVERS[server]
    host = f'server{number}' if number in ('1', '2') else f'vm-48-{number}'
    remote_root = '/home/xiaoyang/work/rl-infra/runs' if number in ('1', '2') else REMOTE_ROOT
    remote_python = '/home/xiaoyang/miniconda3/envs/env_isaaclab/bin/python' if number in ('1', '2') else REMOTE_PYTHON
    command = shlex.join([remote_python, '-c', REMOTE_DISCOVER,
                          remote_root, experiment, run_name or '', checkpoint or ''])
    result = subprocess.run(['ssh', '-o', 'ConnectTimeout=10', host, command],
                            check=True, capture_output=True, text=True)
    metadata = json.loads(result.stdout)
    if checkpoint is not None and metadata['checkpoint'] != checkpoint:
        raise ValueError('Remote checkpoint differs from requested checkpoint')
    run = safe_name(metadata['run'])
    checkpoint = metadata['checkpoint']
    if not re.fullmatch(r'model_\d+\.pt', checkpoint):
        raise ValueError('Unexpected remote checkpoint name')
    expected = {checkpoint, 'resolved_config.yaml', 'policy_interface.json'}
    if set(metadata['files']) != expected:
        raise ValueError('Unexpected remote bundle contents')
    destination = Path(project_root).resolve() / 'imports' / f'server{number}' / experiment / run / Path(checkpoint).stem
    if destination.exists():
        if all((destination / name).is_file() and file_hash(destination / name) == digest
               for name, digest in metadata['files'].items()):
            print(f'Already downloaded: {destination}')
            return destination
        raise FileExistsError(f'Local files differ; refusing to overwrite: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f'Downloading {host}: {experiment}/{run}/{checkpoint}', flush=True)
    with tempfile.TemporaryDirectory(prefix='.download-', dir=destination.parent) as temporary:
        staging = Path(temporary) / 'bundle'
        staging.mkdir()
        for name, digest in metadata['files'].items():
            remote = f'{host}:{remote_root}/{experiment}/{run}/{name}'
            subprocess.run(['scp', '-q', '-o', 'ConnectTimeout=10', remote, str(staging / name)], check=True)
            if file_hash(staging / name) != digest:
                raise ValueError(f'Checksum mismatch (remote save may have changed); retry: {name}')
        (staging / 'download_manifest.json').write_text(json.dumps(
            {'server': host, 'experiment': experiment, **metadata}, indent=2) + '\n')
        staging.rename(destination)
    print(f'Download complete: {destination}')
    print(f'Checkpoint: {destination / checkpoint}')
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('server', choices=SERVERS)
    parser.add_argument('experiment', type=safe_name)
    parser.add_argument('run_name', nargs='?', type=safe_name)
    parser.add_argument('--checkpoint', help='Exact checkpoint filename, e.g. model_1900.pt; requires run_name')
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args(argv)
    try:
        download(args.server, args.experiment, args.run_name, args.project_root, args.checkpoint)
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f'Download failed: {exc.stderr or exc}\n')
    except (OSError, ValueError, argparse.ArgumentTypeError) as exc:
        parser.exit(1, f'Download failed: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
