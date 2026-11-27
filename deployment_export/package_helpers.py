"""Action-package v1 inventory and ZIP helpers.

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
    """Verify v1 metadata integrity, not model validity or numerical parity."""
    root=Path(root)
    motion=read_json(root/'motion.json')
    if (root/'manifest.json').exists():
        raise ValueError('Merged package must not contain manifest.json')
    if motion['schema_version'] != 'go2.action-package.motion.v1':
        raise ValueError('Only action-package v1 is supported')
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


# 一个执行槽位只能有一个来源：包内固定值，或外部参数绑定。
SLOT_LITERALS = {
    'reference.playback.start_frame': ('reference', 'playback', 'start_frame'),
    'reference.playback.end_frame': ('reference', 'playback', 'end_frame'),
    'reference.playback.repeat_count': ('reference', 'playback', 'repeat_count'),
    'execution.duration_s': ('execution', 'duration_s'),
}


def check_slot_sources(runtime):
    """Reject a document that declares one slot both literally and by binding.

    The runtime refuses such a package with PACKAGE_INVALID (2004) before it can
    run, so the exporter must fail here instead of shipping it to the board.
    """
    for binding in runtime.get('parameter_bindings') or []:
        path = SLOT_LITERALS.get(binding['target'])
        if not path:
            continue
        node = runtime
        for part in path[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict) and path[-1] in node:
            raise ValueError(f"Slot {binding['target']} is declared both literally and by binding: {binding['name']}")
    return runtime


# reference.alignment=start_pose 会让 runtime 在首步把整条参考绕世界 z 轴旋转，
# 因此发给模型的参考观测只能是“相对量”，绝对世界位姿会随实机初始朝向漂移。
WORLD_REFERENCE_FIELDS = ('reference.body_pos_w', 'reference.body_quat_w',
                          'reference.body_lin_vel_w', 'reference.body_ang_vel_w')
HEADING_OPS = ('reference_heading_position_delta', 'reference_heading_rotation_6d')


def _observation_terms(runtime):
    """Yield (term, 所属观测组) for both layout shapes (v2 扁平 / v3 多输入)。"""
    observation = runtime.get('observation') or {}
    if isinstance(observation.get('terms'), list):
        for term in observation['terms']:
            yield term
    for group in observation.get('inputs') or []:
        for term in group.get('terms') or []:
            yield term


def _is_frame_invariant(term):
    """与全局朝向无关的三种情况：头变换、旋到参考本体、只取 z 分量。

    ``start_pose`` 只绕世界 z 轴旋转，所以纯 z 观测（例如参考高度
    ``reference_base_height``）本身不变；xy 分量与四元数分量都会变。
    """
    operations = term.get('operations') or []
    if any(op.get('op_id') in HEADING_OPS for op in operations):
        return True
    width = 4 if term.get('source') == 'reference.body_quat_w' else 3
    alive = list(range(width))
    for op in operations:
        name, params = op.get('op_id'), op.get('params') or {}
        if name == 'select':
            indices = params.get('indices') or []
            alive = [alive[i] for i in indices if 0 <= i < len(alive)]
        elif name in ('rotate_vector', 'quaternion_decode'):
            if name == 'rotate_vector' and params.get('from_frame') == 'world' \
                    and params.get('to_frame') in ('ref_base', 'base'):
                return True
            alive = list(range(width))
        # affine / clip 逐分量作用，不改变分量来源。
    return width == 3 and bool(alive) and all(index == 2 for index in alive)


def check_alignment_consistency(runtime):
    """Reject ``alignment=start_pose`` packages whose Actor sees absolute reference pose.

    ``start_pose`` 把参考轨迹整体旋到实机初始朝向。任何直接消费
    ``reference.body_*_w`` 的观测项都会因此改变数值：训练侧若按资产世界系喂
    Actor，部署侧就对不上。导出器必须在这里失败，而不是把不一致的包发到板端。
    """
    alignment = (runtime.get('reference') or {}).get('alignment', 'none')
    if alignment == 'none':
        return runtime
    if alignment != 'start_pose':
        raise ValueError(f'Unsupported reference.alignment: {alignment}')
    offenders = [term.get('id', '?') for term in _observation_terms(runtime)
                 if term.get('source') in WORLD_REFERENCE_FIELDS
                 and not _is_frame_invariant(term)]
    if offenders:
        raise ValueError(
            'reference.alignment=start_pose requires frame-invariant reference observations; '
            'these terms consume absolute world pose: ' + ', '.join(offenders))
    return runtime


def freeze_motion(root):
    root = Path(root)
    if (root / 'manifest.json').exists() or (root / 'signature.json').exists():
        raise ValueError('Obsolete manifest/signature is unsupported')
    motion = read_json(root / 'motion.json')
    if 'files' in motion:
        raise FileExistsError('Refusing to replace frozen motion.json')
    files = package_inventory(root)
    motion['files'] = files
    write_json(root / 'motion.json', motion)
    verify_integrity(root)
    return sha(root / 'motion.json')


def archive_package(root, archive):
    root, archive = Path(root), Path(archive)
    if root.resolve() in archive.resolve().parents:
        raise ValueError('Archive must be outside package directory')
    verify_integrity(root)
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
    verify_archive(root, archive)
    with sidecar.open('x') as stream:
        stream.write(sha(archive) + '  ' + archive.name + '\n')
    return sha(archive)


def verify_archive(root, archive):
    """Match every archived byte and path to the frozen package, not just its CRC."""
    root, archive = Path(root), Path(archive)
    manifest = verify_integrity(root)
    identity = manifest['identity']
    prefix = identity_part(identity['action_id']) + '/' + identity_part(identity['action_version'])
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip() is not None:
            raise ValueError('Archive CRC validation failed')
        expected = {prefix + '/motion.json', *(prefix + '/' + item['path'] for item in manifest['files'])}
        names = stream.namelist()
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError('Archive inventory differs from package')
        metadata = 'motion.json'
        if hashlib.sha256(stream.read(prefix + '/' + metadata)).hexdigest() != sha(root / metadata):
            raise ValueError('Archived metadata differs from source')
        for item in manifest['files']:
            data = stream.read(prefix + '/' + item['path'])
            if len(data) != item['size_bytes'] or hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError('Archived package digest mismatch')


def motion_parameters(frame_count):
    """Emit the four finite-duration task parameters defined by contract v1."""
    if type(frame_count) is not int or frame_count < 1:
        raise ValueError("frame_count must be positive")
    definitions = [
        ('start', 'integer', 'frame', 0, 0, frame_count - 1, 'reference.playback.start_frame'),
        ('end', 'integer', 'frame', frame_count, 1, frame_count, 'reference.playback.end_frame'),
        ('duration', 'number', 's', 0, 0, 3600, 'execution.duration_s'),
        ('loop', 'integer', '1', 1, 1, 10000, 'reference.playback.repeat_count'),
    ]
    parameters = [dict(name=name, type=kind, unit=unit, default=default,
                       range=dict(minimum=minimum, maximum=maximum))
                  for name, kind, unit, default, minimum, maximum, target in definitions]
    bindings = [dict(name=name, type=2 if kind == 'integer' else 3, target=target)
                for name, kind, unit, default, minimum, maximum, target in definitions]
    return parameters, bindings
