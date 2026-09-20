"""Test routing with stub backends only: no simulator, DDS, or robot."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class PlayTaskTests(unittest.TestCase):
    def test_backends_and_arguments(self):
        source = Path(__file__).resolve().parents[2] / 'scripts/play_task.sh'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'scripts').mkdir()
            script = root / 'scripts/play_task.sh'
            shutil.copyfile(source, script)
            run = root / 'imports/server1/default/kaihetiao-wbto-contactzero-std0015-pd50-2-jvel-env4096-7000-20260917'
            for number in (9, 100):
                export = run / f'model_{number}/export'
                export.mkdir(parents=True)
                (export / 'export_manifest.json').write_text('{}')
            for name in ('play.sh', 'onnxplay.sh', 'onnxreal.sh'):
                stub = root / 'scripts' / name
                stub.write_text('#!/bin/bash\nprintf "%s\\n" "$0" "$@"\n')
                stub.chmod(0o755)
            for backend, name, args in (
                ('isaaclab', 'play.sh', ['--duration', '50']),
                ('sdk', 'onnxplay.sh', ['--duration', '50']),
                ('real', 'onnxreal.sh', ['enp12s0', '--dry-run']),
            ):
                result = subprocess.run(['bash', str(script), 'kaihetiao_wbto', '--backend', backend, *args],
                                        capture_output=True, text=True, check=True)
                lines = result.stdout.splitlines()
                self.assertEqual(lines[1], str(root / 'scripts' / name))
                self.assertEqual(lines[2], str(run / 'model_100/export'))
                self.assertEqual(lines[3:], args)
                self.assertNotIn('--execute', lines)
            for args in (['--backend', 'unknown'], ['--backend', 'real'], ['--backend']):
                result = subprocess.run(['bash', str(script), 'kaihetiao_wbto', *args], capture_output=True)
                self.assertEqual(result.returncode, 2)
