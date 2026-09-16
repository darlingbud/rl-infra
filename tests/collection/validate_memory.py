"""Local-only memory recorder acceptance; never executes a physical controller."""
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--profiles', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    args.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(root/'src'))
    outcomes = {}
    def run(name, command, timeout=600):
        print('START '+name, flush=True)
        with (args.output/(name+'.log')).open('w') as log:
            result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        outcomes[name] = {'argv':command, 'exit_code':result.returncode}
        (args.output/'outcomes.json').write_text(json.dumps(outcomes, indent=2)+'\n')
        print(name+' exit='+str(result.returncode), flush=True)
        if result.returncode:
            raise RuntimeError('Validation failed: '+name)
    run('unit', [sys.executable, '-m', 'pytest', 'tests/collection', '-q', '--ignore=tests/collection/test_real_offline.py'])
    deploy = str(Path.home()/'miniconda3/envs/deploy/bin/python')
    run('real_mock', [deploy, '-m', 'unittest', 'discover', '-s', 'tests/collection', '-p', 'test_real_offline.py', '-q'])
    for case in ('full_1', 'full_2'):
        run('replay_'+case, [str(Path.home()/'miniconda3/envs/m2kdr/bin/python'), '-m',
            'sim2real.collection.verify', str(args.profiles/case/'data'), '--model', str(args.model)+'_onnx', '--project-root', str(root)])
    for case in ('sdk_interrupt', 'isaac_final', 'isaac_interrupt', 'real_offline'):
        run(case, [sys.executable, 'tests/collection/run_integration.py', case,
                   '--model', str(args.model), '--output', str(args.output/case)])


if __name__ == '__main__':
    main()
