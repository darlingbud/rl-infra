"""v3 metadata boundary and compatibility with already exported v2 jobs."""
import zipfile

import pytest

from deployment_export.package_helpers import (
    archive_package, freeze_manifest, freeze_motion, read_json, sha,
    verify_integrity, write_json,
)


@pytest.fixture
def package(tmp_path):
    root = tmp_path / 'package'
    root.mkdir()
    write_json(root / 'motion.json', {
        'schema_version': 'go2.policy.motion.v1',
        'identity': {'action_id': 'test', 'action_version': 'v1'},
    })
    write_json(root / 'runtime.json', {'schema_version': 'go2.policy.runtime.v1'})
    (root / 'policy.onnx').write_bytes(b'test model, not executable')
    return root


def test_legacy_integrity_and_archive_remain_readable(package, tmp_path):
    freeze_manifest(package)
    assert verify_integrity(package)['package_format'] == 'go2.policy.package.v2'
    archive_package(package, tmp_path / 'old.zip')
    with zipfile.ZipFile(tmp_path / 'old.zip') as archive:
        assert 'test/v1/manifest.json' in archive.namelist()
    (package / 'policy.onnx').write_bytes(b'changed')
    with pytest.raises(ValueError, match='inventory or digest'):
        verify_integrity(package)


def test_v3_metadata_and_archive(package, tmp_path):
    digest = freeze_motion(package)
    motion = verify_integrity(package)
    assert digest == sha(package / 'motion.json')
    assert [f['path'] for f in motion['files']] == ['runtime.json']
    assert not (package / 'manifest.json').exists()
    archive_package(package, tmp_path / 'new.zip')
    with zipfile.ZipFile(tmp_path / 'new.zip') as archive:
        assert 'test/v1/manifest.json' not in archive.namelist()
        assert archive.read('test/v1/motion.json') == (package / 'motion.json').read_bytes()
    with pytest.raises(FileExistsError):
        freeze_motion(package)
    with pytest.raises(FileExistsError):
        archive_package(package, tmp_path / 'new.zip')


def test_v3_only_binds_runtime_json(package):
    freeze_motion(package)
    (package / 'policy.onnx').unlink()
    verify_integrity(package)  # Not a deployment-readiness validator.
    write_json(package / 'runtime.json', {'schema_version': 'go2.policy.runtime.v1', 'changed': True})
    with pytest.raises(ValueError, match='inventory or digest'):
        verify_integrity(package)


def test_v3_metadata_symlink_and_self_inventory_rejected(package):
    freeze_motion(package)
    motion = read_json(package / 'motion.json')
    motion['files'].append({'path': 'motion.json', 'size_bytes': 1, 'sha256': '0' * 64})
    write_json(package / 'motion.json', motion)
    with pytest.raises(ValueError, match='inventory itself'):
        verify_integrity(package)
    motion['files'].pop()
    write_json(package / 'motion.json', motion)
    actual = package / 'actual-runtime.json'
    (package / 'runtime.json').rename(actual)
    (package / 'runtime.json').symlink_to(actual)
    with pytest.raises(ValueError, match='symlink'):
        verify_integrity(package)


def test_reject_duplicate_json_and_obsolete_manifest(package):
    freeze_manifest(package)
    with pytest.raises(ValueError, match='migration'):
        freeze_motion(package)
    (package / 'motion.json').write_text('{"schema_version":1,"schema_version":2}')
    with pytest.raises(ValueError, match='Duplicate JSON key'):
        verify_integrity(package)


def test_reject_archive_inside_package(package):
    freeze_motion(package)
    with pytest.raises(ValueError, match='outside package'):
        archive_package(package, package / 'recursive.zip')
