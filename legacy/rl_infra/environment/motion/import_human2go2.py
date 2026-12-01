"""Lossless field adaptation into source v1; no resampling, FK or derivatives."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from rl_infra.environment.robot.robot_asset import check_motion_asset, resolve_asset, sha256
from rl_infra.environment.motion.validation import MotionInspection, inspect_motion, require, validate_arrays


MAPPING = {'timestamps': 'timestamps', 'robot_joint_names': 'joint_names',
           'joint_angles': 'joint_pos', 'base_positions': 'base_pos_w', 'base_rotations': 'base_quat_w'}


def convert(source: Path, asset_path: Path, config_path: Path, output: Path) -> dict:
    asset = resolve_asset(asset_path)
    config_raw = config_path.read_bytes()
    config = json.loads(config_raw)
    # One immutable byte image for both hashing and numerical comparison.
    raw = source.read_bytes()
    source_hash = hashlib.sha256(raw).hexdigest()
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        original = {key: archive[key] for key in archive.files}
    require(set(MAPPING) <= original.keys(), 'source', 'missing Human2Go2 fields')
    arrays = {new: original[old].copy() for old, new in MAPPING.items()}
    arrays['contact_names'] = np.array([p['name'] for p in asset['contacts']])
    if 'contacts' in original:
        require(bool(np.isin(original['contacts'], (-1, 0, 1)).all()), 'contacts', 'expected -1/0/1 labels')
        arrays['contact_state'] = original['contacts'].astype(np.int8)
    else:
        arrays['contact_state'] = np.full((len(arrays['timestamps']), len(asset['contacts'])), -1, np.int8)
    for key in original.keys() - MAPPING.keys() - {'contacts'}:
        arrays[f'ext_legacy_{key}'] = original[key].copy()
    sampling = config['sampling']
    m = {
        'schema_version': '1.0', 'profile': 'source', 'motion_id': config['motion_id'],
        'revision': config['revision'], 'robot_interface_id': asset['robot_interface_id'],
        'asset': {'id': asset['id'], 'version': asset['version'], 'manifest_sha256': sha256(asset_path)},
        'base_body_name': asset['base_body_name'], 'coordinates': config['coordinates'],
        'environment': config['environment'], 'sampling': sampling, 'loop': config['loop'],
        'contacts': {'points': asset['contacts'], 'source': 'legacy contacts field' if 'contacts' in original else 'unknown',
                     'method': 'preserved labels; no contact inference', 'parameters': {},
                     'unknown_count': int((arrays['contact_state'] == -1).sum())},
        'provenance': {'inputs': [{'path': source.name, 'sha256': source_hash},
                                 {'path': config_path.name, 'sha256': hashlib.sha256(config_raw).hexdigest()}],
                       'generator': {'name': 'sim2real-human2go2-import', 'version': '0.1.0'},
                       'parameters': config, 'seed': None, 'parent': None},
        'processing': [{'operation': 'field_mapping', 'tool': 'sim2real-human2go2-import', 'version': '0.1.0',
                        'parameters': {'mapping': MAPPING, 'contact_cast': 'int8',
                                       'legacy_extras': 'ext_legacy_ prefix', 'resampling': False},
                        'input_sampling': sampling, 'output_sampling': sampling}],
        'arrays': {key: {'shape': list(value.shape), 'dtype': str(value.dtype),
                         **({'description': 'Unmodified legacy field '+key.removeprefix('ext_legacy_')+
                            '; source-specific semantics, not used as canonical reference.'} if key.startswith('ext_') else {})}
                   for key, value in arrays.items()},
        'files': {'motion.npz': {'sha256': '0'*64}},
    }
    validate_arrays(arrays, m)
    check_motion_asset(MotionInspection(arrays, m, {}), asset_path)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / 'motion.npz', **arrays)
    m['files']['motion.npz']['sha256'] = sha256(output / 'motion.npz')
    (output / 'motion_manifest.json').write_text(json.dumps(m, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    inspection = inspect_motion(output)
    report = check_motion_asset(inspection, asset_path)
    comparison = {}
    for old, new in MAPPING.items():
        left, right = original[old], inspection.arrays[new]
        equal = bool(np.array_equal(left, right)) and left.dtype == right.dtype
        require(equal, f'conversion.{old}', 'values or dtype changed')
        comparison[old] = {'target': new, 'values_identical': equal, 'dtype_preserved': True}
    if 'contacts' in original:
        require(np.array_equal(original['contacts'], inspection.arrays['contact_state']), 'conversion.contacts', 'labels changed')
        comparison['contacts'] = {'target': 'contact_state', 'values_identical': True, 'dtype_preserved': False}
    report['conversion'] = {'source_sha256': source_hash, 'fields': comparison,
                            'legacy_extra_fields_preserved': sorted(set(original) - set(MAPPING) - {'contacts'}),
                            'note': 'Asset selected from current training configuration; original generator asset identity is unproven.'}
    (output / 'validation.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--asset', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(convert(args.source, args.asset, args.config, args.output), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
