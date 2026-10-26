"""Safety checks plus optional CPU end-to-end conversion using the existing converter env."""
import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
import unittest
from zipfile import ZipFile

from training_console.adapters.motions import MotionIntake, check_npz
from training_console.control import ControlStore
from training_console.settings import Settings
from training_console.preview.protocol import Problem


class NpzSafetyTests(unittest.TestCase):
    def test_declared_shape_cannot_force_unbounded_allocation(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'bad.npz'
            header = b"{'descr': '<f8', 'fortran_order': False, 'shape': (999999999999999,)}\n"
            with ZipFile(target, 'w') as archive:
                archive.writestr('qpos.npy', b'\x93NUMPY\x01\x00' + struct.pack('<H', len(header)) + header)
            with self.assertRaises(Problem): check_npz(target)

    def test_objects_and_paths_are_rejected(self):
        for name, dtype in [('qpos.npy', '|O'), ('../qpos.npy', '<f8')]:
            with tempfile.TemporaryDirectory() as folder:
                target = Path(folder) / 'bad.npz'
                header = repr({'descr': dtype, 'fortran_order': False, 'shape': (0,)}).encode() + b'\n'
                with ZipFile(target, 'w') as archive:
                    archive.writestr(name, b'\x93NUMPY\x01\x00' + struct.pack('<H', len(header)) + header)
                with self.assertRaises(Problem): check_npz(target)


@unittest.skipUnless(os.environ.get('TRAINING_CONSOLE_CONVERSION_PYTHON'), 'Set converter interpreter for CPU motion integration tests')
class ConversionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(__file__).resolve().parents[4]
        self.work = Path(self.directory.name)
        self.data = self.work / 'data'; self.data.mkdir()
        class Handler(SimpleHTTPRequestHandler):
            def log_message(self, *args): pass
        self.http = ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, directory=str(self.work)))
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True); self.thread.start()
        self.settings = Settings(motion_assets_dir=str(self.work / 'motions'), repository_root=str(self.root), converter_python=os.environ['TRAINING_CONSOLE_CONVERSION_PYTHON'],
                                 allowed_asset_hosts=['127.0.0.1'])
        self.control = ControlStore(self.data, self.settings)
        self.intake = MotionIntake(self.data, self.settings, self.control)

    def tearDown(self):
        self.http.shutdown(); self.thread.join(); self.http.server_close(); self.control.close(); self.directory.cleanup()

    def prepare(self, path, format):
        raw = path.read_bytes()
        return self.intake.prepare('board', 'step-action', {'display_name': 'step', 'trajectory_revision': 'rev1',
            'template_id': 'mimic_action_delivery_v1', 'trajectory': {'format': format,
            'download_url': f'http://127.0.0.1:{self.http.server_port}/{path.name}',
            'size_bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}})

    def test_standard_bundle_freezes_then_creates_exactly_one_api_job(self):
        source = self.root / 'assets/motions/step/go2_step_yaw_p010'
        target = self.work / 'motion.zip'
        with ZipFile(target, 'w') as archive:
            for name in ('motion_manifest.json', 'motion.npz'): archive.write(source / name, name)
        preview = self.prepare(target, 'rl_infra_motion_bundle_zip_v1')
        self.assertTrue(preview['compatible'])
        self.assertFalse((self.work / 'motions').exists())
        self.assertEqual(preview['resolved_config']['motion']['loop_mode'], 'manifest')
        self.assertEqual(preview['summary']['iterations'], 7000)
        self.assertTrue(preview['resolved_config']['task']['terminate_at_motion_end'])
        self.assertLessEqual(preview['motion_duration_s'],preview['resolved_config']['task']['episode_length_s'])
        self.assertAlmostEqual(preview['resolved_config']['task']['episode_length_s']-preview['motion_duration_s'],.02)
        self.assertTrue(preview['resolved_config']['motion']['bundle'].startswith('sha256:'))
        job = self.control.create_job('board', 'step-action', {'preview_id': preview['preview_id']}, 'key', 'http://gateway')
        self.assertEqual(job['status'], 'queued')
        asset = self.work / 'motions' / job['motion_asset']['relative_path']
        self.assertEqual((asset / 'motion.npz').read_bytes(), (source / 'motion.npz').read_bytes())
        self.assertEqual(self.control.servers('board')['global_counts']['total'], 1)

    def test_keyframe_npz_converts_and_preserves_original_digest(self):
        source = self.root / 'assets/motions/step/go2_step_yaw_p010/motion.npz'
        target = self.work / 'keyframe.npz'
        script = '''import numpy as np,sys
with np.load(sys.argv[1],allow_pickle=False) as a:
    names=a['body_names'].tolist(); base=names.index('base')
    qpos=np.concatenate([a['body_pos_w'][:,base],a['body_quat_w'][:,base],a['joint_pos']],axis=1)
    np.savez_compressed(sys.argv[2],qpos=qpos,time=a['timestamps'],dof_names=a['joint_names'])
'''
        subprocess.run([self.settings.converter_python, '-c', script, str(source), str(target)], check=True)
        preview = self.prepare(target, 'keyframe_studio_npz_v1')
        self.assertEqual(preview['conversion']['source_sha256'], hashlib.sha256(target.read_bytes()).hexdigest())
        self.assertEqual(preview['conversion']['source_format'], 'keyframe_studio_npz_v1')
        bundle = self.data / 'inputs' / preview['input_id'] / 'bundle'
        manifest = json.loads((bundle / 'motion_manifest.json').read_text())
        self.assertEqual(manifest['profile'], 'training')
        self.assertEqual(manifest['sampling']['fps'], 50)
        self.assertEqual(manifest['loop']['mode'], 'none')
