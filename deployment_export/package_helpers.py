"""package.v4 metadata/ZIP helpers.

This is integrity validation, not a complete runtime JSON Schema validator.
"""
import hashlib
import json
from pathlib import Path
import re
import zipfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_json(path):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def invalid_constant(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs, parse_constant=invalid_constant)


def identity_part(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', value):
        raise ValueError('Invalid action ID or version path component')
    return value


def package_inventory(root):
    """Inventory every deployable resource; motion.json is the metadata root and cannot hash itself."""
    root = Path(root)
    if root.is_symlink() or any((root / name).is_symlink() for name in ('motion.json', 'runtime.json')):
        raise ValueError('JSON/package symlink not permitted')
    entries = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Package symlink not permitted')
        if not path.is_file():
            continue
        name = path.relative_to(root).as_posix()
        if name in ('motion.json', 'manifest.json', 'signature.json'):
            continue
        entries.append({'path': name, 'size_bytes': path.stat().st_size, 'sha256': sha(path)})
    return entries


def verify_integrity(root):
    """Verify v4 metadata integrity, not model validity or numerical parity."""
    root=Path(root)
    motion=read_json(root/'motion.json')
    if (root/'manifest.json').exists():
        raise ValueError('Merged package must not contain manifest.json')
    if (motion['schema_version'],motion.get('package_format')) != ('go2.policy.motion.v3','go2.policy.package.v4'):
        raise ValueError('Unsupported package format; v4 required')
    for key in ('action_id','action_version'):
        identity_part(motion['identity'][key])
    runtime=read_json(root/'runtime.json')
    if runtime['schema_version'] not in ('go2.policy.runtime.v2','go2.policy.runtime.v3'):
        raise ValueError('Unsupported runtime format')
    if runtime.get('identity') != {key:motion['identity'][key] for key in ('action_id','action_version','role')}:
        raise ValueError('Motion/runtime identity mismatch')
    if 'execution' in motion:
        raise ValueError('v4 execution belongs in runtime.json')
    if not isinstance(motion['files'], list):
        raise ValueError('Expected integrity entry array')
    if any(f['path'] in ('motion.json', 'manifest.json') for f in motion['files']):
        raise ValueError('Metadata cannot inventory itself')
    entries = [f for f in motion['files'] if f['path'] == 'runtime.json']
    if entries != [e for e in package_inventory(root) if e['path'] == 'runtime.json']:
        raise ValueError('runtime.json inventory or digest mismatch')
    if motion['files'] != package_inventory(root):
        raise ValueError('Package inventory or digest mismatch')
    return motion


def freeze_motion(root):
    root = Path(root)
    if (root / 'manifest.json').exists() or (root / 'signature.json').exists():
        raise ValueError('Obsolete manifest/signature is unsupported')
    motion = read_json(root / 'motion.json')
    if 'files' in motion:
        raise FileExistsError('Refusing to replace frozen motion.json')
    if motion['schema_version'] != 'go2.policy.motion.v3' or motion.get('package_format') != 'go2.policy.package.v4':
        raise ValueError('Unsupported source motion format')
    for key in ('action_id', 'action_version'):
        identity_part(motion['identity'][key])
    runtime = read_json(root / 'runtime.json')
    if runtime['schema_version'] not in ('go2.policy.runtime.v2','go2.policy.runtime.v3'):
        raise ValueError('Unsupported runtime format')
    if runtime.get('identity') != {key: motion['identity'][key] for key in ('action_id', 'action_version', 'role')}:
        raise ValueError('Motion/runtime identity mismatch')
    if 'execution' in motion:
        raise ValueError('v4 execution belongs in runtime.json')
    files = package_inventory(root)
    motion['files'] = files
    write_json(root / 'motion.json', motion)
    verify_integrity(root)
    return sha(root / 'motion.json')


def archive_package(root, archive):
    root, archive = Path(root), Path(archive)
    if root.resolve() in archive.resolve().parents:
        raise ValueError('Archive must be outside package directory')
    manifest = verify_integrity(root)
    sidecar = Path(str(archive) + '.sha256')
    if archive.exists() or sidecar.exists():
        raise FileExistsError(archive)
    identity = read_json(root / 'motion.json')['identity']
    prefix = identity_part(identity['action_id']) + '/' + identity_part(identity['action_version'])
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as stream:
        for path in sorted(root.rglob('*')):
            if path.is_symlink():
                raise ValueError('Cannot archive package symlink')
            if path.is_file():
                stream.write(path, prefix + '/' + path.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip() is not None:
            raise ValueError('Archive CRC validation failed')
        metadata = 'motion.json'
        if hashlib.sha256(stream.read(prefix + '/' + metadata)).hexdigest() != sha(root / metadata):
            raise ValueError('Archived metadata differs from source')
        for item in manifest['files']:
            data = stream.read(prefix + '/' + item['path'])
            if len(data) != item['size_bytes'] or hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError('Archived package digest mismatch')
    with sidecar.open('x') as stream:
        stream.write(sha(archive) + '  ' + archive.name + '\n')
    return sha(archive)
