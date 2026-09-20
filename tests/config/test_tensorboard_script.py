import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2]/'scripts/tensorboard.sh'


class TensorboardScriptTests(unittest.TestCase):
    def test_fixed_port_mapping_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            ssh = Path(tmp)/'ssh'
            ssh.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            ssh.chmod(0o755)
            curl = Path(tmp)/'curl'
            curl.write_text('#!/bin/bash\nexit 0\n')
            curl.chmod(0o755)
            for name,port in [('1',16001),('server1',16001),('sever1',16001),
                              ('2',16002),('server2',16002),('sever2',16002),
                              ('9',16009),('vm-48-9',16009),('15',16015),('vm-48-15',16015)]:
                result = subprocess.run(['bash',str(SCRIPT),name],capture_output=True,text=True,
                                        env={**os.environ,'PATH':f'{tmp}:/usr/bin:/bin'})
                self.assertEqual(result.returncode,0,result.stderr)
                # A developer may already have the fixed port open while the
                # test runs.  In that case the script correctly reuses it and
                # does not invoke the mocked forwarding command.
                self.assertIn(f'http://127.0.0.1:{port}',result.stdout)
                if 'Local port' not in result.stdout:
                    self.assertIn(f'127.0.0.1:{port}:127.0.0.1:6006',result.stdout)
                account = 'xiaoyang' if port in (16001,16002) else 'ubuntu'
                self.assertIn(f'/home/{account}/miniconda3/envs/env_isaaclab/bin/python',result.stdout)
                self.assertIn(f'/home/{account}/work/rl-infra/runs',result.stdout)
                self.assertNotIn('/sim2real/refactor/runs',result.stdout)
                self.assertNotIn('/sim2real-v2-smoke/refactor/runs',result.stdout)
                if port == 16001:
                    self.assertIn('\nserver1\n',result.stdout)
                if port == 16002:
                    self.assertIn('\nserver2\n',result.stdout)

    def test_failed_http_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, body in [('ssh', 'exit 0'), ('curl', 'exit 22'), ('sleep', 'exit 0')]:
                tool = Path(tmp)/name
                tool.write_text('#!/bin/bash\n' + body + '\n')
                tool.chmod(0o755)
            result = subprocess.run(['bash', str(SCRIPT), '15'], capture_output=True, text=True,
                                    env={**os.environ, 'PATH': f'{tmp}:/usr/bin:/bin'})
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn('Open http://', result.stdout)
            self.assertIn('HTTP check failed', result.stderr)

    def test_transient_ssh_failure_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            ssh = Path(tmp)/'ssh'
            ssh.write_text('#!/bin/bash\nif [ ! -f "$TB_TEST_MARK" ]; then touch "$TB_TEST_MARK"; exit 255; fi\nexit 0\n')
            ssh.chmod(0o755)
            for name in ['curl', 'sleep']:
                tool = Path(tmp)/name
                tool.write_text('#!/bin/bash\nexit 0\n')
                tool.chmod(0o755)
            result = subprocess.run(['bash', str(SCRIPT), '15'], capture_output=True, text=True,
                                    env={**os.environ, 'TB_TEST_MARK': str(Path(tmp)/'attempt'), 'PATH': f'{tmp}:/usr/bin:/bin'})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('SSH attempt 1/3 failed', result.stderr)
            self.assertIn('Open http://', result.stdout)
