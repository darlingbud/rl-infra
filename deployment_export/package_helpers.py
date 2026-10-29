"""package.v4 metadata/ZIP helpers, with read compatibility for legacy v2/v3.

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


def covered_files(root):
    root = Path(root)
    result = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Package symlink not permitted')
        if not path.is_file():
            continue
        name = path.relative_to(root).as_posix()
        if name in {'manifest.json', 'signature.json'} or name.startswith('validation/reports/'):
            continue
        result.append({'path': name, 'size_bytes': path.stat().st_size, 'sha256': sha(path)})
    return result


def freeze_manifest(root):
    root = Path(root)
    if (root / 'manifest.json').exists():
        raise FileExistsError('Refusing to replace a frozen manifest')
    motion = read_json(root / 'motion.json')
    identity = motion['identity']
    manifest = {'schema_version': 'go2.policy.manifest.v1', 'package_format': 'go2.policy.package.v2',
                'action_id': identity_part(identity['action_id']),
                'action_version': identity_part(identity['action_version']), 'files': covered_files(root)}
    write_json(root / 'manifest.json', manifest)
    verify_integrity(root)
    return sha(root / 'manifest.json')


def _verify_legacy_integrity(root):
    root = Path(root)
    manifest = read_json(root / 'manifest.json')
    if manifest['schema_version'] != 'go2.policy.manifest.v1' or manifest['package_format'] != 'go2.policy.package.v2':
        raise ValueError('Unsupported manifest format')
    motion = read_json(root / 'motion.json')
    runtime = read_json(root / 'runtime.json')
    if motion['schema_version'] != 'go2.policy.motion.v1' or runtime['schema_version'] != 'go2.policy.runtime.v1':
        raise ValueError('Unsupported split JSON format')
    for field in ('action_id', 'action_version'):
        if identity_part(manifest[field]) != identity_part(motion['identity'][field]):
            raise ValueError('Manifest identity mismatch')
    if manifest['files'] != covered_files(root):
        raise ValueError('Manifest file inventory or digest mismatch')
    required = {'motion.json', 'runtime.json', 'policy.onnx'}
    if not required.issubset({f['path'] for f in manifest['files']}):
        raise ValueError('Missing required package file')
    return manifest


def runtime_inventory(root):
    root = Path(root)
    if root.is_symlink() or any((root / name).is_symlink() for name in ('motion.json', 'runtime.json')):
        raise ValueError('JSON/package symlink not permitted')
    path = root / 'runtime.json'
    return [{'path': 'runtime.json', 'size_bytes': path.stat().st_size, 'sha256': sha(path)}]


def verify_integrity(root):
    """Verify metadata integrity, not model validity or numerical parity.

    v2 remains readable so a retry can reuse an already delivered legacy ZIP.
    v3/v4 bind runtime.json only. Legacy reuse does not migrate old resources
    or imply compatibility with the new runtime loader.
    """
    root = Path(root)
    motion = read_json(root / 'motion.json')
    if motion['schema_version'] == 'go2.policy.motion.v1':
        return _verify_legacy_integrity(root)
    if (root / 'manifest.json').exists():
        raise ValueError('Merged package must not contain manifest.json')
    versions = {('go2.policy.motion.v2', 'go2.policy.package.v3'): 'go2.policy.runtime.v1',
                ('go2.policy.motion.v3', 'go2.policy.package.v4'): 'go2.policy.runtime.v2'}
    expected_runtime = versions.get((motion['schema_version'], motion['package_format']))
    if expected_runtime is None:
        raise ValueError('Unsupported merged format')
    for key in ('action_id', 'action_version'):
        identity_part(motion['identity'][key])
    runtime = read_json(root / 'runtime.json')
    if runtime['schema_version'] != expected_runtime:
        raise ValueError('Unsupported runtime format')
    if expected_runtime == 'go2.policy.runtime.v2':
        if runtime.get('identity') != {key: motion['identity'][key] for key in ('action_id', 'action_version', 'role')}:
            raise ValueError('Motion/runtime identity mismatch')
        if 'execution' in motion:
            raise ValueError('v4 execution belongs in runtime.json')
    if not isinstance(motion['files'], list):
        raise ValueError('Expected integrity entry array')
    if any(f['path'] in ('motion.json', 'manifest.json') for f in motion['files']):
        raise ValueError('Metadata cannot inventory itself')
    entries = [f for f in motion['files'] if f['path'] == 'runtime.json']
    if entries != runtime_inventory(root):
        raise ValueError('runtime.json inventory or digest mismatch')
    return motion


def freeze_motion(root):
    root = Path(root)
    if (root / 'manifest.json').exists() or (root / 'signature.json').exists():
        raise ValueError('Obsolete manifest/signature requires verified offline migration')
    motion = read_json(root / 'motion.json')
    if 'files' in motion:
        raise FileExistsError('Refusing to replace frozen motion.json')
    if motion['schema_version'] != 'go2.policy.motion.v3' or motion.get('package_format') != 'go2.policy.package.v4':
        raise ValueError('Unsupported source motion format')
    for key in ('action_id', 'action_version'):
        identity_part(motion['identity'][key])
    runtime = read_json(root / 'runtime.json')
    if runtime['schema_version'] != 'go2.policy.runtime.v2':
        raise ValueError('Unsupported runtime format')
    if runtime.get('identity') != {key: motion['identity'][key] for key in ('action_id', 'action_version', 'role')}:
        raise ValueError('Motion/runtime identity mismatch')
    if 'execution' in motion:
        raise ValueError('v4 execution belongs in runtime.json')
    files = runtime_inventory(root)
    motion['files'] = files
    write_json(root / 'motion.json', motion)
    verify_integrity(root)
    return sha(root / 'motion.json')


def archive_package(root, archive):
    root, archive = Path(root), Path(archive)
    if root.resolve() in archive.resolve().parents:
        raise ValueError('Archive must be outside package directory')
    manifest = verify_integrity(root)
    merged = manifest['package_format'] in ('go2.policy.package.v3', 'go2.policy.package.v4')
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
        metadata = 'motion.json' if merged else 'manifest.json'
        if hashlib.sha256(stream.read(prefix + '/' + metadata)).hexdigest() != sha(root / metadata):
            raise ValueError('Archived metadata differs from source')
        for item in manifest['files']:
            if merged and item['path'] != 'runtime.json':
                continue
            data = stream.read(prefix + '/' + item['path'])
            if len(data) != item['size_bytes'] or hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError('Archived package digest mismatch')
    with sidecar.open('x') as stream:
        stream.write(sha(archive) + '  ' + archive.name + '\n')
    return sha(archive)
