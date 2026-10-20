"""File manifest and archive helpers for the current split-JSON package.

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


def verify_integrity(root):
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


def archive_package(root, archive):
    root, archive = Path(root), Path(archive)
    manifest = verify_integrity(root)
    sidecar = Path(str(archive) + '.sha256')
    if archive.exists() or sidecar.exists():
        raise FileExistsError(archive)
    identity = read_json(root / 'motion.json')['identity']
    prefix = identity_part(identity['action_id']) + '/' + identity_part(identity['action_version'])
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as stream:
        for path in sorted(root.rglob('*')):
            if path.is_file():
                stream.write(path, prefix + '/' + path.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip() is not None:
            raise ValueError('Archive CRC validation failed')
        if hashlib.sha256(stream.read(prefix + '/manifest.json')).hexdigest() != sha(root / 'manifest.json'):
            raise ValueError('Archived manifest differs from source')
        for item in manifest['files']:
            data = stream.read(prefix + '/' + item['path'])
            if len(data) != item['size_bytes'] or hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError('Archived package digest mismatch')
    with sidecar.open('x') as stream:
        stream.write(sha(archive) + '  ' + archive.name + '\n')
    return sha(archive)
