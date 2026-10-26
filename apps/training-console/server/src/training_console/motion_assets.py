"""Publish frozen training bundles to the gateway's persistent motion library."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from uuid import UUID

from .preview.protocol import Problem

FILES = {'motion_manifest.json': 4 * 1024**2,
         'motion.npz': 512 * 1024**2, 'validation.json': 4 * 1024**2}


def file_digest(path, maximum, hasher=None):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError('Missing, unsafe or oversized asset file')
    digest = hasher if hasher is not None else hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            if size > maximum:
                raise ValueError('Asset exceeds size limit')
            digest.update(chunk)
    return digest.hexdigest()


def verify_bundle(directory, expected):
    if directory.is_symlink():
        raise ValueError('Asset directory cannot be a symlink')
    digest = hashlib.sha256()
    file_digest(directory / 'motion_manifest.json', FILES['motion_manifest.json'], digest)
    npz_digest = file_digest(directory / 'motion.npz', FILES['motion.npz'])
    file_digest(directory / 'motion.npz', FILES['motion.npz'], digest)
    manifest = json.loads((directory / 'motion_manifest.json').read_text())
    if digest.hexdigest() != expected or manifest['files']['motion.npz']['sha256'] != npz_digest:
        raise ValueError('Frozen motion bundle digest mismatch')


def archive_motion(data_directory, settings, source, action, revision, frozen):
    # Unconfigured local demos have no real conversion inputs. Production intake
    # requires repository_root, so every real submission takes the archive path.
    if not settings.repository_root and not settings.motion_assets_dir:
        return None
    temporary = None
    try:
        input_id = frozen['input_id']
        if str(UUID(input_id)) != input_id:
            raise ValueError('Invalid frozen input identifier')
        inputs = Path(data_directory) / 'inputs'
        bundle = inputs / input_id / 'bundle'
        if bundle.resolve() != inputs.resolve() / input_id / 'bundle':
            raise ValueError('Frozen input escapes input directory')
        expected = frozen['conversion']['training_bundle_sha256']
        verify_bundle(bundle, expected)
        identity = dict(source_id=source, action_id=action, trajectory_revision=revision,
                        source_sha256=frozen['trajectory_sha256'], training_bundle_sha256=expected)
        asset_id = 'api-' + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        relative = 'imported/' + asset_id
        root = Path(settings.motion_assets_dir) if settings.motion_assets_dir else Path(settings.repository_root) / 'assets/motions'
        parent = root / 'imported'
        parent.mkdir(parents=True, exist_ok=True)
        destination = root / relative
        if not destination.exists():
            temporary = Path(tempfile.mkdtemp(prefix='.import-', dir=parent))
            for name, maximum in FILES.items():
                path = bundle / name
                if name == 'validation.json' and not path.exists():
                    continue
                file_digest(path, maximum)
                shutil.copyfile(path, temporary / name)
            origin = dict(identity, asset_id=asset_id, input_id=input_id,
                          display_name=frozen.get('display_name', action))
            (temporary / 'origin.json').write_text(json.dumps(origin, ensure_ascii=False, indent=2) + '\n')
            verify_bundle(temporary, expected)
            # All readers see either no directory or a complete immutable bundle.
            try:
                os.rename(temporary, destination)
                temporary = None
            except OSError:
                if not destination.exists():
                    raise
        verify_bundle(destination, expected)
        origin_path = destination / 'origin.json'
        file_digest(origin_path, 4 * 1024**2)
        origin = json.loads(origin_path.read_text())
        if any(origin.get(key) != value for key, value in identity.items()) or origin.get('asset_id') != asset_id:
            raise ValueError('Existing motion asset provenance mismatch')
        return dict(asset_id=asset_id, relative_path=relative, bundle_sha256=expected,
                    source_sha256=identity['source_sha256'])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Problem(503, 'MOTION_ASSET_ARCHIVE_FAILED',
                      'Motion asset could not be archived; no new training job was created') from exc
    finally:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
