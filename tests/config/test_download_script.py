import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from sim2real.cli.download import REMOTE_DISCOVER, download, safe_name


class DownloadTests(unittest.TestCase):
    def test_server2_uses_xiaoyang_root(self):
        for alias in ('2', '02', 'server2'):
            with self.subTest(alias=alias), patch('subprocess.run') as remote:
                remote.side_effect = subprocess.CalledProcessError(1, 'ssh')
                with self.assertRaises(subprocess.CalledProcessError):
                    download(alias, 'default', 'run', '.')
                command = remote.call_args.args[0]
                self.assertEqual(command[-2], 'server2')
                self.assertIn('/home/xiaoyang/work/rl-infra/runs', command[-1])
                self.assertIn('/home/xiaoyang/miniconda3/', command[-1])

    def test_explicit_checkpoint_requires_safe_filename_and_run(self):
        with patch('subprocess.run') as remote:
            for name in ('../model_1.pt', 'model_1.pt;id', 'latest'):
                with self.assertRaises(ValueError):
                    download('15', 'experiment', 'run', '.', name)
            with self.assertRaises(ValueError):
                download('15', 'experiment', None, '.', 'model_1.pt')
            remote.assert_not_called()

    def test_names_reject_paths_and_shell_syntax(self):
        for value in ('../run', '/tmp/run', 'a/b', 'a;touch x', '-option'):
            with self.assertRaises(argparse.ArgumentTypeError):
                safe_name(value)
        self.assertEqual(safe_name('jumping_jack_boss'), 'jumping_jack_boss')

    def test_download_checksums_skip_existing_and_no_overwrite(self):
        contents = {'model_100.pt': b'checkpoint', 'resolved_config.yaml': b'config',
                    'policy_interface.json': b'{}'}
        metadata = {'run': 'run-001', 'checkpoint': 'model_100.pt', 'files': {
            name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}}
        def remote(args, **kwargs):
            if args[0] == 'ssh':
                return subprocess.CompletedProcess(args, 0, json.dumps(metadata))
            self.assertEqual(args[0], 'scp')
            self.assertTrue(args[-2].startswith('server1:/home/xiaoyang/work/rl-infra/runs/'))
            target = Path(args[-1])
            target.write_bytes(contents[target.name])
            return subprocess.CompletedProcess(args, 0)
        with tempfile.TemporaryDirectory() as root, patch('subprocess.run', side_effect=remote) as run:
            target = download('1', 'default', None, root)
            self.assertEqual(target, Path(root) / 'imports/server1/default/run-001/model_100')
            self.assertEqual(run.call_count, 4)
            download('1', 'default', None, root)
            self.assertEqual(run.call_count, 5)  # No repeated transfer.
            (target / 'model_100.pt').write_bytes(b'changed locally')
            with self.assertRaises(FileExistsError):
                download('1', 'default', None, root)

    def test_checksum_failure_never_publishes_bundle(self):
        metadata = {'run': 'run', 'checkpoint': 'model_1.pt', 'files': {
            name: 'bad-hash' for name in ('model_1.pt', 'resolved_config.yaml', 'policy_interface.json')}}
        def remote(args, **kwargs):
            if args[0] == 'ssh':
                return subprocess.CompletedProcess(args, 0, json.dumps(metadata))
            Path(args[-1]).write_bytes(b'incomplete')
            return subprocess.CompletedProcess(args, 0)
        with tempfile.TemporaryDirectory() as root, patch('subprocess.run', side_effect=remote):
            with self.assertRaisesRegex(ValueError, 'Checksum mismatch'):
                download('2', 'boss', 'run', root)
            self.assertEqual(list((Path(root) / 'imports/server2/boss/run').iterdir()), [])

    def test_server3_uses_xiaoyang_account_and_path(self):
        # 3 号与 1/2 号同构（server3 别名、xiaoyang 账号、~/work/rl-infra/runs），
        # 这里锁住解析结果，避免以后悄悄退回 ubuntu/vm-48-* 那套已下线的写法。
        contents = {'model_100.pt': b'checkpoint', 'resolved_config.yaml': b'config',
                    'policy_interface.json': b'{}'}
        metadata = {'run': 'run-001', 'checkpoint': 'model_100.pt', 'files': {
            name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}}
        def remote(args, **kwargs):
            if args[0] == 'ssh':
                self.assertIn('server3', args)
                self.assertTrue(any('/home/xiaoyang/miniconda3/envs/env_isaaclab/bin/python'
                                    in arg for arg in args))
                return subprocess.CompletedProcess(args, 0, json.dumps(metadata))
            self.assertTrue(args[-2].startswith('server3:/home/xiaoyang/work/rl-infra/runs/'))
            Path(args[-1]).write_bytes(contents[Path(args[-1]).name])
            return subprocess.CompletedProcess(args, 0)
        with tempfile.TemporaryDirectory() as root, patch('subprocess.run', side_effect=remote):
            target = download('server3', 'default', None, root)
            self.assertEqual(target, Path(root) / 'imports/server3/default/run-001/model_100')

    def test_remote_selects_numeric_latest_and_explicit_run(self):
        import os
        import sys
        import time
        with tempfile.TemporaryDirectory() as root:
            run = Path(root) / 'experiment/run'
            run.mkdir(parents=True)
            for name in ('model_9.pt', 'model_100.pt', 'resolved_config.yaml', 'policy_interface.json'):
                path = run / name
                path.write_text('test')
                os.utime(path, (time.time() - 10, time.time() - 10))
            for selection in ('', 'run'):
                result = subprocess.run([sys.executable, '-c', REMOTE_DISCOVER, root, 'experiment', selection],
                                        check=True, capture_output=True, text=True)
                self.assertEqual(json.loads(result.stdout)['checkpoint'], 'model_100.pt')
            (run / 'model_101.pt').write_text('saving')
            selected = subprocess.run([sys.executable, '-c', REMOTE_DISCOVER, root, 'experiment', 'run', 'model_9.pt'],
                                      check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(selected.stdout)['checkpoint'], 'model_9.pt')
            missing = subprocess.run([sys.executable, '-c', REMOTE_DISCOVER, root, 'experiment', 'run', 'model_50.pt'],
                                     capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            result = subprocess.run([sys.executable, '-c', REMOTE_DISCOVER, root, 'experiment', 'run'],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('retry in 5 seconds', result.stderr)
