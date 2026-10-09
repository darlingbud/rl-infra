"""Asset corruption, portability and lossless import regression tests."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from rl_infra.artifacts.robot_asset import check_motion_asset, resolve_asset, sha256, snapshot_go2
from rl_infra.motions.import_human2go2 import convert
from rl_infra.motions.validation import MotionValidationError, inspect_motion
from test_validation import fixture


def make_inputs(root):
    package = root / 'package'
    (package / 'urdf').mkdir(parents=True)
    parts = ['<robot name="test"><link name="base"/>']
    for leg in ('FL', 'FR', 'RL', 'RR'):
        parent = 'base'
        for joint in ('hip', 'thigh', 'calf', 'foot'):
            body = f'{leg}_{joint}'
            kind = 'fixed' if joint == 'foot' else 'revolute'
            parts.append(f'<link name="{body}"/><joint name="{body}_joint" type="{kind}">'
                         f'<parent link="{parent}"/><child link="{body}"/>'
                         f'<axis xyz="{"1 0 0" if joint == "hip" else "0 1 0"}"/>'
                         '<limit lower="-3" upper="3" velocity="30" effort="20"/></joint>')
            parent = body
    parts.append('</robot>')
    (package / 'urdf/go2_description.urdf').write_text(''.join(parts))
    license_file = root / 'LICENSE'
    license_file.write_text('Synthetic test fixture; not a real robot asset.')
    manifest = snapshot_go2(package, license_file, root / 'snapshot', 'test-commit')
    a, m = fixture()
    source = root / 'legacy.npz'
    np.savez(source, timestamps=a['timestamps'], robot_joint_names=a['joint_names'],
             joint_angles=a['joint_pos'], base_positions=a['base_pos_w'],
             base_rotations=a['base_quat_w'], contacts=a['contact_state'].astype(float),
             custom_extra=np.array([1.,2.,3.]))
    config = root / 'config.json'
    config.write_text(json.dumps({k: m[k] for k in ('motion_id','revision','coordinates','environment','sampling','loop')}))
    return manifest, source, config


class AssetImportTests(unittest.TestCase):
    def test_import_is_lossless_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset, source, config = make_inputs(root)
            before = sha256(source)
            report = convert(source, asset, config, root / 'motion')
            self.assertEqual(before, sha256(source))
            self.assertEqual(report['checks']['asset_resolution'], 'passed')
            self.assertFalse(report['training_ready'])
            self.assertTrue(all(v['values_identical'] for v in report['conversion']['fields'].values()))
            np.testing.assert_array_equal(inspect_motion(root / 'motion').arrays['ext_legacy_custom_extra'], [1,2,3])
            old_hash = sha256(root / 'motion/motion.npz')
            with self.assertRaises(FileExistsError):
                convert(source, asset, config, root / 'motion')
            self.assertEqual(old_hash, sha256(root / 'motion/motion.npz'))

    def test_relocated_snapshot_and_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset, source, config = make_inputs(root)
            convert(source, asset, config, root / 'motion')
            moved = root / 'different-machine-layout'
            moved.mkdir()
            shutil.move(str(asset.parent), moved / 'asset')
            shutil.move(str(root / 'motion'), moved / 'motion')
            report = check_motion_asset(inspect_motion(moved / 'motion'), moved / 'asset/asset_manifest.json')
            self.assertEqual(report['checks']['asset_resolution'], 'passed')

    def test_corrupted_or_missing_asset_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            asset, _, _ = make_inputs(Path(tmp))
            urdf = asset.parent / 'urdf/go2_description.urdf'
            with urdf.open('a') as stream:
                stream.write(' ')
            with self.assertRaisesRegex(MotionValidationError, 'checksum mismatch'):
                resolve_asset(asset)
            urdf.unlink()
            with self.assertRaises(MotionValidationError):
                resolve_asset(asset)

    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            asset, _, _ = make_inputs(Path(tmp))
            m = json.loads(asset.read_text())
            m['files']['../outside'] = '0'*64
            asset.write_text(json.dumps(m))
            with self.assertRaisesRegex(MotionValidationError, 'escapes asset root'):
                resolve_asset(asset)

    def test_motion_asset_hash_is_provenance_not_a_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset, source, config = make_inputs(root)
            convert(source, asset, config, root / 'motion')
            asset.write_text(asset.read_text()+'\n')
            report = check_motion_asset(inspect_motion(root / 'motion'), asset)
            self.assertNotEqual(report['asset_manifest_sha256'], report['source_asset_manifest_sha256'])
            self.assertEqual(report['checks']['asset_resolution'], 'passed')

    def test_asset_names_must_match_urdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            asset, _, _ = make_inputs(Path(tmp))
            m = json.loads(asset.read_text())
            m['joints']['FL_hip_joint']['upper'] = 9
            asset.write_text(json.dumps(m))
            with self.assertRaisesRegex(MotionValidationError, 'differs from URDF'):
                resolve_asset(asset)

    def test_joint_limit_exceeded_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset, source, config = make_inputs(root)
            with np.load(source, allow_pickle=False) as archive:
                data = dict(archive)
            data['joint_angles'][0,0] = 4
            np.savez(source, **data)
            with self.assertRaisesRegex(MotionValidationError, 'position limit exceeded'):
                convert(source, asset, config, root / 'motion')
            self.assertFalse((root / 'motion').exists())

    def test_missing_contacts_become_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset, source, config = make_inputs(root)
            with np.load(source, allow_pickle=False) as archive:
                data = {k: archive[k] for k in archive.files if k != 'contacts'}
            np.savez(source, **data)
            convert(source, asset, config, root / 'motion')
            result = inspect_motion(root / 'motion')
            self.assertEqual(result.manifest['contacts']['unknown_count'], 16)
            self.assertTrue((result.arrays['contact_state'] == -1).all())


if __name__ == '__main__':
    unittest.main()
