"""One publication sequence shared by initial exports and verified retries."""
from pathlib import Path

from deployment_export.package_helpers import (
    archive_package, freeze_motion, identity_part, read_json, sha,
    verify_archive, verify_integrity,
)
from deployment_export.validation import validate_package


def package_archive(root, action_id, version):
    return Path(root).parent / f'{identity_part(action_id)}-{identity_part(version)}.go2pkg.zip'


def publish_package(root, *, contract_dir, verifier, reuse=False):
    """Qualify frozen bytes before creating or reusing a delivery archive.

    New output must be unfrozen. Reuse requires both archive and digest sidecar;
    neither path repairs or silently replaces an existing delivery.
    """
    root = Path(root)
    motion = read_json(root / 'motion.json')
    identity = motion['identity']
    archive = package_archive(root, identity['action_id'], identity['action_version'])
    sidecar = Path(str(archive) + '.sha256')
    if reuse:
        verify_integrity(root)
        expected = sha(archive) + '  ' + archive.name
        if sidecar.read_text().strip() != expected:
            raise ValueError('Existing package digest changed')
        verify_archive(root, archive)
    else:
        if archive.exists() or sidecar.exists():
            raise FileExistsError(archive)
        freeze_motion(root)
    report = validate_package(root, contract_dir, verifier)
    if not reuse:
        archive_package(root, archive)
    return {'package': str(archive), 'directory': str(root),
            'format': 'go2.action-package/1.0.0', 'validation': report}
