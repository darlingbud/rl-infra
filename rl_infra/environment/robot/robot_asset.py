"""Portable, hash-verified URDF snapshots without simulator imports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from rl_infra.environment.motion.validation import MotionValidationError, fields, require


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def contained(root: Path, relative: str) -> Path:
    require(isinstance(relative, str) and bool(relative), 'asset.path', 'expected relative path')
    path = (root / relative).resolve()
    resolved_root = root.resolve()
    # `Path.is_relative_to` is Python 3.9+; the Go2 Jetson runtime is Python 3.8.
    require(not Path(relative).is_absolute()
            and (path == resolved_root or resolved_root in path.parents),
            'asset.path', f'path escapes asset root: {relative}')
    return path


def urdf_interface(path: Path) -> dict:
    robot = ET.parse(path).getroot()
    require(robot.tag == 'robot', 'asset.urdf', 'expected robot root')
    bodies = [node.attrib['name'] for node in robot.findall('link')]
    require(len(set(bodies)) == len(bodies), 'asset.bodies', 'duplicate links')
    joints = {}
    children = set()
    for node in robot.findall('joint'):
        parent, child = node.find('parent').attrib['link'], node.find('child').attrib['link']
        require(parent in bodies and child in bodies, 'asset.joint', 'unknown parent/child')
        require(child not in children, 'asset.joint', 'multiple parents')
        children.add(child)
        if node.attrib['type'] == 'fixed':
            continue
        require(node.attrib['type'] == 'revolute', 'asset.joint', 'only fixed/revolute supported in v1')
        limit = node.find('limit')
        require(limit is not None, 'asset.joint.limit', 'missing limits')
        name = node.attrib['name']
        require(name not in joints, 'asset.joints', 'duplicate joint name')
        joints[name] = {key: float(limit.attrib[key]) for key in ('lower', 'upper', 'velocity', 'effort')}
        require(joints[name]['lower'] < joints[name]['upper'] and joints[name]['velocity'] > 0
                and joints[name]['effort'] > 0, f'asset.joints.{name}', 'invalid limits')
    roots = set(bodies) - children
    require(len(roots) == 1, 'asset.base', 'expected one root link')
    return {'base_body_name': roots.pop(), 'body_names': bodies, 'joints': joints}


def mesh_paths(urdf: Path, package: str) -> list[str]:
    result = set()
    prefix = f'package://{package}/'
    for mesh in ET.parse(urdf).getroot().iter('mesh'):
        uri = mesh.attrib['filename']
        require(uri.startswith(prefix), 'asset.mesh', f'unsupported URI {uri}')
        result.add(uri[len(prefix):])
    return sorted(result)


def snapshot_go2(package_root: Path, license_path: Path, output: Path, source_commit: str) -> Path:
    """Copy exact source bytes to a new directory; never overwrite an asset."""
    urdf_relative = 'urdf/go2_description.urdf'
    urdf = contained(package_root, urdf_relative)
    interface = urdf_interface(urdf)
    legs = ('FL', 'FR', 'RL', 'RR')
    expected = {f'{leg}_{joint}_joint' for leg in legs for joint in ('hip', 'thigh', 'calf')}
    require(set(interface['joints']) == expected and interface['base_body_name'] == 'base',
            'asset.interface', 'not the supported Go2 joint interface')
    paths = [urdf_relative, *mesh_paths(urdf, 'go2_description')]
    for relative in paths:
        source = contained(package_root, relative)
        require(source.is_file(), 'asset.file', f'missing {source}')
        if source.suffix == '.dae':
            # This snapshotter handles embedded geometry only, not external textures.
            for node in ET.parse(source).getroot().iter():
                require(node.tag.split('}')[-1] != 'init_from', 'asset.dae',
                        'external/resource references require a dedicated dependency resolver')
    require(license_path.is_file(), 'asset.license', 'license missing')
    output.mkdir(parents=True, exist_ok=False)
    for relative in paths:
        dest = output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(contained(package_root, relative), dest)
    shutil.copyfile(license_path, output / 'LICENSE')
    manifest = {
        'schema_version': '1.0', 'id': 'go2-training-urdf', 'version': 'baseline-20260907',
        'robot_interface_id': 'go2-12dof-v1', 'format': 'urdf', 'entrypoint': urdf_relative,
        'package_name': 'go2_description', **interface,
        'joint_sdk_names': [f'{leg}_{joint}_joint' for leg in ('FR','FL','RR','RL')
                            for joint in ('hip','thigh','calf')],
        'contacts': [{'name': f'{leg}_foot', 'body_name': f'{leg}_foot', 'local_position_m': [0,0,0]}
                     for leg in legs],
        'contact_point_semantics': 'Foot frame origin used for reference tracking, not collision surface.',
        'files': {p: sha256(output / p) for p in [*paths, 'LICENSE']},
        'provenance': {'source_package': str(package_root.resolve()), 'source_commit': source_commit,
                       'note': 'Snapshot of working-tree bytes; hashes include any uncommitted changes.'},
        'runtime_configuration': 'URDF limits only; simulator actuators, PD and USD conversion settings are not migrated.',
    }
    target = output / 'asset_manifest.json'
    target.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    resolve_asset(target)
    return target


def resolve_asset(path: Path, expected_hash: str | None = None) -> dict:
    """Verify bytes, URI dependencies and parsed names/limits, independent of cwd."""
    try:
        if expected_hash is not None:
            require(sha256(path) == expected_hash, 'asset.manifest_sha256', 'checksum mismatch')
        m = json.loads(path.read_text(encoding='utf-8'))
        require(m.get('format') == 'urdf', 'asset.format',
                f"training asset resolver supports urdf only, got {m.get('format')!r}; model storage does not imply backend support")
        fields(m, 'asset', 'schema_version id version robot_interface_id format entrypoint package_name '
               'base_body_name body_names joints joint_sdk_names contacts files')
        require(m['schema_version'] == '1.0' and m['format'] == 'urdf', 'asset.schema', 'unsupported schema/format')
        require(isinstance(m['files'], dict), 'asset.files', 'expected checksums object')
        root = path.parent
        for relative, expected in m['files'].items():
            require(sha256(contained(root, relative)) == expected, f'asset.files.{relative}', 'checksum mismatch')
        urdf = contained(root, m['entrypoint'])
        required = {m['entrypoint'], 'LICENSE', *mesh_paths(urdf, m['package_name'])}
        require(required <= m['files'].keys(), 'asset.files', 'untracked URDF, license or mesh dependency')
        parsed = urdf_interface(urdf)
        if m['robot_interface_id'] == 'go2-12dof-v1':
            from rl_infra.environment.robot.kinematics import validate_go2_urdf
            validate_go2_urdf(urdf)
        for key, value in parsed.items():
            require(m[key] == value, f'asset.{key}', 'differs from URDF')
        require(len(m['joint_sdk_names']) == len(m['joints'])
                and set(m['joint_sdk_names']) == set(m['joints']), 'asset.joint_sdk_names', 'invalid permutation')
        for point in m['contacts']:
            require(point['body_name'] in m['body_names'], 'asset.contacts', 'unknown body')
        return m
    except MotionValidationError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ET.ParseError) as exc:
        raise MotionValidationError(f'asset {path}: {exc}') from exc


def check_motion_asset(inspection, asset_path: Path) -> dict:
    import numpy as np

    m, a = inspection.manifest, inspection.arrays
    asset = resolve_asset(asset_path)
    require(m['robot_interface_id'] == asset['robot_interface_id'], 'robot_interface_id', 'mismatch')
    require(m['base_body_name'] == asset['base_body_name'], 'base_body_name', 'mismatch')
    names = a['joint_names'].tolist()
    require(set(names) == set(asset['joints']), 'joint_names', 'missing or extra asset joints')
    require(set(a['contact_names'].tolist()) == {p['name'] for p in asset['contacts']},
            'contacts.names', 'contact interface mismatch')
    if 'body_names' in a:
        require(set(a['body_names'].tolist()) <= set(asset['body_names']), 'body_names', 'unknown asset bodies')
    for column, name in enumerate(names):
        limit = asset['joints'][name]
        q = a['joint_pos'][:, column]
        require(bool(((q >= limit['lower']) & (q <= limit['upper'])).all()),
                f'joint_pos.{name}', 'URDF position limit exceeded')
        if 'joint_vel' in a:
            require(bool((np.abs(a['joint_vel'][:, column]) <= limit['velocity']).all()),
                    f'joint_vel.{name}', 'URDF velocity limit exceeded')
    report = inspection.report()
    report['checks']['asset_resolution'] = 'passed'
    report['checks']['joint_position_limits'] = 'passed'
    report['checks']['joint_velocity_limits'] = 'passed' if 'joint_vel' in a else 'not_run'
    report['asset_manifest_sha256'] = sha256(asset_path)
    report['source_asset_manifest_sha256'] = m['asset']['manifest_sha256']
    report['contact_mapping_matches'] = m['contacts']['points'] == asset['contacts']
    return report
