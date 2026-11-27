"""Current v1 package metadata boundary."""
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
    write_json(root/'motion.json',{'schema_version':'go2.action-package.motion.v1',
        'identity':identity})
    write_json(root/'runtime.json',{'schema_version':'go2.policy.runtime.v2','identity':identity})
    (root/'policy.onnx').write_bytes(b'test model, not executable')
    return root


def test_v1_metadata_and_archive(package, tmp_path):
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


def test_v1_inventories_every_resource(package):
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


def test_v1_metadata_symlink_and_self_inventory_rejected(package):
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
    with pytest.raises(ValueError,match='Only action-package v1'):
        verify_integrity(package)


def test_reject_archive_inside_package(package):
    freeze_motion(package)
    with pytest.raises(ValueError, match='outside package'):
        archive_package(package, package / 'recursive.zip')


def test_reject_archive_from_another_frozen_package(package, tmp_path):
    from deployment_export.package_helpers import verify_archive
    freeze_motion(package)
    archive = tmp_path / 'old.zip'
    archive_package(package, archive)
    (package / 'policy.onnx').write_bytes(b'new model')
    motion = read_json(package / 'motion.json')
    del motion['files']
    write_json(package / 'motion.json', motion)
    freeze_motion(package)
    with pytest.raises(ValueError, match='differs|digest mismatch'):
        verify_archive(package, archive)


def test_reject_extra_archive_entries(package, tmp_path):
    from deployment_export.package_helpers import verify_archive
    freeze_motion(package)
    archive = tmp_path / 'extra.zip'
    archive_package(package, archive)
    with zipfile.ZipFile(archive, 'a') as stream:
        stream.writestr('test/v1/unlisted', b'extra')
    with pytest.raises(ValueError, match='inventory differs'):
        verify_archive(package, archive)


def test_failed_qualification_never_archives(package, monkeypatch):
    from deployment_export import publication
    def reject(*args):
        raise ValueError('qualification failed')
    monkeypatch.setattr(publication, 'validate_package', reject)
    with pytest.raises(ValueError, match='qualification failed'):
        publication.publish_package(package, contract_dir='unused', verifier='unused')
    assert 'files' in read_json(package / 'motion.json')
    assert not publication.package_archive(package, 'test', 'v1').exists()


def test_publication_and_reuse_both_qualify(package, monkeypatch):
    from deployment_export import publication
    calls = []
    def qualify(*args):
        calls.append(args)
        return {'status': 'passed'}
    monkeypatch.setattr(publication, 'validate_package', qualify)
    first = publication.publish_package(package, contract_dir='contract', verifier='verifier')
    second = publication.publish_package(package, contract_dir='contract', verifier='verifier', reuse=True)
    assert second == first
    assert len(calls) == 2
