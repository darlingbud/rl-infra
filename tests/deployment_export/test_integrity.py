"""Current v4 package metadata boundary."""
import zipfile

import pytest

from deployment_export.package_helpers import (
    archive_package, freeze_motion, read_json, sha,
    verify_integrity, write_json,
)


@pytest.fixture
def package(tmp_path):
    root=tmp_path/'package';root.mkdir()
    identity={'action_id':'test','action_version':'v1','role':'motion'}
    write_json(root/'motion.json',{'schema_version':'go2.policy.motion.v3',
        'package_format':'go2.policy.package.v4','identity':identity})
    write_json(root/'runtime.json',{'schema_version':'go2.policy.runtime.v2','identity':identity})
    (root/'policy.onnx').write_bytes(b'test model, not executable')
    return root


def test_v4_metadata_and_archive(package, tmp_path):
    digest = freeze_motion(package)
    motion = verify_integrity(package)
    assert digest == sha(package / 'motion.json')
    assert [f['path'] for f in motion['files']] == ['policy.onnx', 'runtime.json']
    assert not (package / 'manifest.json').exists()
    archive_package(package, tmp_path / 'new.zip')
    with zipfile.ZipFile(tmp_path / 'new.zip') as archive:
        assert 'test/v1/manifest.json' not in archive.namelist()
        assert archive.read('test/v1/motion.json') == (package / 'motion.json').read_bytes()
    with pytest.raises(FileExistsError):
        freeze_motion(package)
    with pytest.raises(FileExistsError):
        archive_package(package, tmp_path / 'new.zip')


def test_v4_inventories_every_resource(package):
    freeze_motion(package)
    (package / 'policy.onnx').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='inventory or digest'):
        verify_integrity(package)
    (package / 'policy.onnx').write_bytes(b'test model, not executable')
    runtime = read_json(package/'runtime.json')
    runtime['changed'] = True
    write_json(package/'runtime.json', runtime)
    with pytest.raises(ValueError, match='inventory or digest'):
        verify_integrity(package)


def test_v4_metadata_symlink_and_self_inventory_rejected(package):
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


def test_reject_duplicate_json(package):
    (package/'motion.json').write_text('{"schema_version":1,"schema_version":2}')
    with pytest.raises(ValueError,match='Duplicate JSON key'):
        verify_integrity(package)


@pytest.mark.parametrize('schema,format',[
    ('go2.policy.motion.v1','go2.policy.package.v2'),
    ('go2.policy.motion.v2','go2.policy.package.v3')])
def test_obsolete_package_formats_are_rejected(package,schema,format):
    motion=read_json(package/'motion.json');motion.update(schema_version=schema,package_format=format)
    write_json(package/'motion.json',motion)
    with pytest.raises(ValueError,match='v4 required'):
        verify_integrity(package)


def test_reject_archive_inside_package(package):
    freeze_motion(package)
    with pytest.raises(ValueError, match='outside package'):
        archive_package(package, package / 'recursive.zip')


def test_v4_rejects_identity_mismatch_before_sealing(package):
    runtime = read_json(package/'runtime.json')
    runtime['identity']['action_version'] = 'other'
    write_json(package/'runtime.json', runtime)
    with pytest.raises(ValueError, match='identity mismatch'):
        freeze_motion(package)
    assert 'files' not in read_json(package/'motion.json')


def test_v4_rejects_legacy_execution_and_schema_mix(package):
    motion = read_json(package/'motion.json')
    motion['execution'] = {'kind':'finite'}
    write_json(package/'motion.json', motion)
    with pytest.raises(ValueError, match='execution belongs'):
        freeze_motion(package)
    motion.pop('execution')
    write_json(package/'motion.json', motion)
    runtime = read_json(package/'runtime.json')
    runtime['schema_version'] = 'go2.policy.runtime.v1'
    write_json(package/'runtime.json', runtime)
    with pytest.raises(ValueError, match='runtime format'):
        freeze_motion(package)
