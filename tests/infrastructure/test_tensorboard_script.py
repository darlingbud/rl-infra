"""Check script routing without contacting servers or starting TensorBoard."""
import json
import os
from pathlib import Path
import importlib.util
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def mocked_network(tmp_path):
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    capture = tmp_path / 'ssh.jsonl'
    ssh = bindir / 'ssh'
    ssh.write_text(
        '#!/usr/bin/env python3\n'
        'import json, os, sys\n'
        'with open(os.environ["TB_TEST_CAPTURE"], "a") as stream:\n'
        '    stream.write(json.dumps(sys.argv[1:]) + "\\n")\n'
    )
    curl = bindir / 'curl'
    curl.write_text('#!/bin/sh\nexit 0\n')
    ssh.chmod(0o755)
    curl.chmod(0o755)
    env = dict(os.environ, PATH=str(bindir) + ':' + os.environ['PATH'],
               TB_TEST_CAPTURE=str(capture))
    return env, capture


@pytest.mark.parametrize('server,port,suffix', [
    ('server2', '16002', ''),
    ('server3', '16003', 'task-id/attempt-id'),
])
def test_worker_logdir(mocked_network, server, port, suffix):
    env, capture = mocked_network
    args = ['bash', str(ROOT / 'scripts/tensorboard.sh'), server]
    if suffix:
        args.append(suffix)
    result = subprocess.run(args, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in capture.read_text().splitlines()]
    # The script body uses bash $'...' quoting; only parse its positional suffix.
    # Decode bash's ANSI-C quoting with bash itself, without executing the body.
    suffix_args = calls[0][-1].split(' -- ', 1)[1]
    decoded = subprocess.check_output(
        ['bash', '-c', 'printf "%s\\0" ' + suffix_args], env=env,
    )
    remote_args = decoded.decode().rstrip('\0').split('\0')
    assert remote_args[0] == (
        '/home/xiaoyang/.local/share/rl-infra/training-console/worker/jobs'
        + ('/' + suffix if suffix else '')
    )
    assert remote_args[2] == '/home/xiaoyang/work/rl-infra/runs'
    assert 'def build_view' in remote_args[3]
    assert remote_args[4].endswith('/worker/jobs')
    assert 'http://127.0.0.1:' + port in result.stdout


@pytest.mark.parametrize('suffix', ['/tmp/logs', '../other', 'task/../other', 'task/.hidden'])
def test_reject_unsafe_relative_path(mocked_network, suffix):
    env, capture = mocked_network
    result = subprocess.run(
        ['bash', str(ROOT / 'scripts/tensorboard.sh'), 'server2', suffix],
        env=env, text=True, capture_output=True,
    )
    assert result.returncode == 2
    assert not capture.exists()


def test_named_view_preserves_logs_and_separates_attempts(tmp_path):
    spec = importlib.util.spec_from_file_location('tb_runs', ROOT / 'scripts/tensorboard_runs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    jobs = tmp_path / 'worker/jobs'
    for attempt_id in ['attempt1', 'attempt2']:
        attempt = jobs / 'task1' / attempt_id
        events = attempt / 'runs/mimic' / attempt_id
        events.mkdir(parents=True)
        (events / 'events.out.tfevents.test').write_bytes(b'original event bytes')
        (attempt / 'assignment.json').write_text(json.dumps({
            'preview': {'display_name': '1028_右空翻一圈'},
        }))
    view = module.build_view(jobs, jobs)
    links = sorted(view.iterdir())
    assert len(links) == 2
    assert all(p.name.startswith('1028_右空翻一圈__训练记录_') for p in links)
    assert all(p.is_symlink() for p in links)
    assert len({p.resolve() for p in links}) == 2
    assert all((p / 'events.out.tfevents.test').read_bytes() == b'original event bytes' for p in links)
    assert module.build_view(jobs, jobs) == view
    assert len(list(view.iterdir())) == 2
    filtered = module.build_view(jobs / 'task1/attempt1', jobs)
    assert len(list(filtered.iterdir())) == 1
    with pytest.raises(ValueError):
        module.build_view(tmp_path, jobs)
