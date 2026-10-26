"""Submission-time library publication and failure atomicity without a GPU."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from training_console.control import ControlStore
from training_console.preview.protocol import Problem
from training_console.settings import Settings


class MotionAssetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.library = self.root / 'assets/motions'
        self.control = ControlStore(self.root, Settings(repository_root=str(self.root)))
        self.source = Path(__file__).resolve().parents[4] / 'assets/motions/step/go2_step_yaw_p010'
        self.action = '../external/action'

    def tearDown(self):
        self.control.close()
        self.temp.cleanup()

    def preview(self, revision='v1'):
        input_id = str(uuid4())
        bundle = self.root / 'inputs' / input_id / 'bundle'
        shutil.copytree(self.source, bundle)
        digest = hashlib.sha256((bundle/'motion_manifest.json').read_bytes() + (bundle/'motion.npz').read_bytes()).hexdigest()
        payload = dict(input_id=input_id, trajectory_sha256='a'*64, config_hash='unchanged',
                       conversion={'training_bundle_sha256':digest}, resolved_config={}, summary={})
        return self.control.save_preview('board', self.action, revision, 'a'*64, payload)

    def submit(self, preview, key='one'):
        return self.control.create_job('board', self.action, {'preview_id':preview['preview_id']}, key, 'http://gateway')

    def test_precheck_does_not_publish_and_submission_preserves_exact_bundle(self):
        preview = self.preview()
        self.assertFalse(self.library.exists())
        job = self.submit(preview)
        asset = self.library / job['motion_asset']['relative_path']
        self.assertEqual(asset.parent, self.library/'imported')
        for name in ('motion_manifest.json', 'motion.npz', 'validation.json'):
            if (self.source/name).exists():
                self.assertEqual((asset/name).read_bytes(), (self.source/name).read_bytes())
        origin = json.loads((asset/'origin.json').read_text())
        self.assertEqual(origin['action_id'], self.action)
        self.assertEqual(job['config_hash'], 'unchanged')
        self.assertEqual(self.submit(preview)['motion_asset'], job['motion_asset'])
        self.assertEqual(self.submit(self.preview(), 'two')['job_id'], job['job_id'])
        self.assertEqual(len(list((self.library/'imported').iterdir())), 1)

    def test_versions_do_not_overwrite(self):
        first = self.submit(self.preview())['motion_asset']
        second = self.submit(self.preview('v2'), 'two')['motion_asset']
        self.assertNotEqual(first['asset_id'], second['asset_id'])

    def test_corrupt_frozen_input_does_not_create_job(self):
        preview = self.preview()
        (self.root/'inputs'/preview['input_id']/'bundle/motion.npz').write_bytes(b'bad')
        with self.assertRaises(Problem) as error:
            self.submit(preview)
        self.assertEqual(error.exception.code, 'MOTION_ASSET_ARCHIVE_FAILED')
        self.assertEqual(self.control.db.execute('SELECT count(*) FROM jobs').fetchone()[0], 0)

    def test_storage_failure_rolls_back_job_and_can_retry(self):
        preview = self.preview()
        with patch('training_console.motion_assets.shutil.copyfile', side_effect=OSError('disk full')):
            with self.assertRaises(Problem): self.submit(preview)
        self.assertEqual(list((self.library/'imported').iterdir()), [])
        self.assertEqual(self.control.db.execute('SELECT count(*) FROM idempotency').fetchone()[0], 0)
        self.assertEqual(self.submit(preview)['status'], 'queued')

    def test_existing_corrupt_asset_is_not_overwritten(self):
        preview = self.preview()
        job = self.submit(preview)
        asset = self.library/job['motion_asset']['relative_path']
        (asset/'motion.npz').write_bytes(b'corrupt')
        self.control.db.execute("UPDATE jobs SET status='canceled'")
        self.control.db.commit()
        with self.assertRaises(Problem): self.submit(preview, 'new')
        self.assertEqual((asset/'motion.npz').read_bytes(), b'corrupt')

    def test_input_path_traversal_and_symlinks_rejected(self):
        for invalid in ('../outside', str(uuid4())):
            preview = self.preview()
            frozen = dict(preview, input_id=invalid)
            if invalid != '../outside':
                (self.root/'inputs'/invalid).symlink_to(self.source, target_is_directory=True)
            self.control.db.execute('UPDATE previews SET payload=? WHERE preview_id=?', (json.dumps(frozen), preview['preview_id']))
            self.control.db.commit()
            with self.assertRaises(Problem): self.submit(preview)


if __name__ == '__main__': unittest.main()
