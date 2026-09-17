"""Native multi-server Rerun viewer with local-only model recordings."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import uuid

from rerun_compare import SERVERS, connect


def active_recording(processes):
    names = []
    for line in processes.splitlines():
        args = shlex.split(line)
        # Skip shell wrappers and unrelated processes, including this SSH query.
        if not args or not Path(args[0]).name.startswith('python'):
            continue
        if '-m' not in args or args[args.index('-m')+1:args.index('-m')+2] != ['sim2real.cli.train']:
            continue
        if '--rerun-recording-id' in args and '--rerun-url' in args:
            names.append(args[args.index('--rerun-recording-id')+1])
    if len(names) != 1:
        raise ValueError(f'Expected one running training task with Rerun, found {len(names)}')
    return names[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('servers', nargs='+', choices=SERVERS, metavar='SERVER')
    parser.add_argument('--visuals', type=Path, default=Path('outputs/rerun/go2-visuals-20260917'))
    args = parser.parse_args(argv)
    if len(set(args.servers)) != len(args.servers):
        parser.error('Server numbers must be unique')
    root = Path(__file__).resolve().parents[2]
    folder = args.visuals if args.visuals.is_absolute() else root/args.visuals
    if not (folder/'visuals.json').is_file():
        parser.error(f'Prepared local visuals missing: {folder}')
    viewer = Path(sys.executable).parent/'rerun'
    if not viewer.is_file():
        parser.error('Use SIM2REAL_PYTHON pointing to the environment containing rerun-sdk')
    recordings = []
    for server in args.servers:
        host = SERVERS[server][0]
        result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',
                                 host,'ps -eo args='],check=True,capture_output=True,text=True)
        name = active_recording(result.stdout)
        recordings.append((server,name))
        print(f'Server {server}: {name}',flush=True)
    cache = root/'outputs/rerun'
    cache.mkdir(parents=True,exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='local-models-',dir=cache))
    models, urls, tunnels = [], [], []
    try:
        for server,name in recordings:
            model = directory/(str(uuid.uuid5(uuid.NAMESPACE_URL,name))+'.rrd')
            subprocess.run([sys.executable,str(root/'tools/diagnostics/rerun_model.py'),
                'save',str(folder),'--recording',name,'--output',str(model)],check=True)
            models.append(str(model))
            tunnels.append(connect(server))
            urls.append(f'ws://127.0.0.1:{SERVERS[server][2]}')
        print('Model geometry is loaded from local .rrd files. SSH carries live training data only.',flush=True)
        return subprocess.call([str(viewer),*models,*urls,'--memory-limit','2GB'])
    finally:
        for proc in tunnels:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError,subprocess.CalledProcessError) as exc:
        print(f'Rerun error: {exc}',file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        raise SystemExit(130)
