"""Offline package export against small synthetic ONNX fixtures; no robot IO."""
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from omegaconf import OmegaConf
import pytest

from deployment_export.export_rl_infra_v2 import export_package, target_bounds, validate_static_standby
from deployment_export.package_helpers import identity_part, read_json, sha, verify_integrity, write_json
from rl_infra.config.runtime import compose_experiment
from rl_infra.environment.motion.validation import inspect_motion
from rl_infra.policy.contract import interface

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def source_factory(tmp_path):
    def create(*, standby=False, overrides=()):
        onnx = pytest.importorskip('onnx')
        pytest.importorskip('onnxruntime')
        bundle = 'go2_stand_10s' if standby else 'panda_walk_sway_standard'
        motion = inspect_motion(ROOT / 'assets/motions' / bundle)
        duration = (float(motion.manifest['loop']['period_s']) if standby else
                    len(motion.arrays['joint_pos']) / float(motion.arrays['fps']))
        experiment = compose_experiment(ROOT, [
            'experiment=mimic', f'motion.bundle=assets/motions/{bundle}',
            'motion.loop_mode=manifest', f'task.episode_length_s={duration}',
            f'task.terminate_at_motion_end={str(not standby).lower()}', *overrides])
        config = experiment.config
        names = motion.arrays['joint_names'].tolist()
        metadata = interface(config, names, {'link_names': ['base'], 'shape_count': 1,
                             'shape_order': 'PhysX articulation material-property index'})
        metadata.update(motion_hashes=motion.hashes, asset_manifest_sha256=sha(ROOT / config.sim.robot.models.isaaclab.asset_manifest))
        source = tmp_path / 'source'
        source.mkdir()
        OmegaConf.save(config, source / 'resolved_config.yaml')
        write_json(source / 'policy_interface.json', metadata)
        weight = onnx.numpy_helper.from_array(np.zeros((64, 12), np.float32), name='weight')
        graph = onnx.helper.make_graph([
            onnx.helper.make_node('MatMul', ['observation_history', 'weight'], ['raw_action_mean'])],
            'synthetic_zero_policy',
            [onnx.helper.make_tensor_value_info('observation_history', onnx.TensorProto.FLOAT, [1, 64])],
            [onnx.helper.make_tensor_value_info('raw_action_mean', onnx.TensorProto.FLOAT, [1, 12])],
            [weight])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid('', 17)])
        model.ir_version = 9
        onnx.save(model, source / 'policy.onnx')
        np.savez(source / 'parity_samples.npz', observations=np.ones((2, 64), np.float32),
                 actions=np.zeros((2, 12), np.float32))
        write_json(source / 'export_manifest.json', dict(format='onnx',
                   files={p.name: sha(p) for p in source.iterdir()}))
        return SimpleNamespace(source=source, project_root=ROOT, output=tmp_path / 'package',
                               action_id='test_motion', action_version='v1', display_name='测试动作',
                               static_standby=standby)
    return create


@pytest.mark.parametrize('standby', [False, True])
def test_export_package_and_archive(source_factory, standby):
    args = source_factory(standby=standby)
    result = export_package(args)
    manifest = verify_integrity(args.output)
    runtime = read_json(args.output / 'runtime.json')
    motion = read_json(args.output / 'motion.json')
    assert manifest['package_format'] == 'go2.policy.package.v4'
    assert motion['schema_version'] == 'go2.policy.motion.v3'
    assert runtime['schema_version'] == 'go2.policy.runtime.v2'
    assert runtime['identity'] == {k: motion['identity'][k] for k in ('action_id','action_version','role')}
    assert 'execution' not in motion
    expected_files = sorted(path.relative_to(args.output).as_posix()
                            for path in args.output.rglob('*')
                            if path.is_file() and path.name != 'motion.json')
    assert [entry['path'] for entry in motion['files']] == expected_files
    assert result['motion_sha256'] == sha(args.output / 'motion.json')
    assert not (args.output / 'manifest.json').exists()
    assert result['source_model_parity'] == 'passed'
    assert result['cpp_runtime_parity'] == result['hardware'] == 'not_run'
    assert motion['identity']['role'] == ('standby' if standby else 'motion')
    assert runtime['model']['input']['shape'] == [1, 64]
    if standby:
        assert motion['parameters'] == runtime['parameter_bindings'] == []
        assert runtime['execution']['duration_s'] == 0
        assert 'policy_type' not in runtime
        assert 'playback' not in runtime['reference']
        assert runtime['execution']['kind'] == 'continuous'
        assert runtime['execution']['end_condition'] == 'none'
        assert runtime['reference']['clock'] == {'kind': 'hold', 'time_s': 0.}
        assert len(runtime['startup_pose']['q']) == 12
    else:
        assert runtime['policy_type'] == 'mimic'
        assert runtime['execution']['kind'] == 'finite'
        assert runtime['execution']['end_condition'] == 'reference_or_duration'
        assert 'playback' not in runtime['reference']
        assert 'duration_s' not in runtime['execution']
        frames = len(np.load(args.output / 'assets/joint_pos.npy', allow_pickle=False))
        assert motion['reference'] == {'fps': runtime['reference']['time']['fps'], 'frame_count': frames}
        declarations = {p['name']: p for p in motion['parameters']}
        expected = {'start': (2, 'integer_value', 0, 'reference.playback.start_frame'),
                    'end': (2, 'integer_value', frames, 'reference.playback.end_frame'),
                    'duration': (3, 'double_value', 0.0, 'execution.duration_s'),
                    'loop': (2, 'integer_value', 1, 'reference.playback.repeat_count')}
        assert set(declarations) == set(expected)
        assert runtime['parameter_bindings'] == [
            {'name': name, 'type': kind, 'target': target}
            for name, (kind, _, _, target) in expected.items()]
        for name, (kind, value_key, default, _) in expected.items():
            declaration = declarations[name]
            assert declaration['required'] is False and declaration['has_default'] is True
            assert declaration['default_value'] == {'type': kind, value_key: default}
            bounds = declaration['integer_range' if kind == 2 else 'floating_point_range']
            assert bounds['from_value'] <= default <= bounds['to_value']
        assert declarations['start']['integer_range']['to_value'] == frames - 1
        assert declarations['end']['integer_range']['to_value'] == frames
        assert frames / motion['reference']['fps'] == pytest.approx(runtime['reference']['time']['duration_s'])
    with zipfile.ZipFile(result['archive']) as archive:
        assert archive.testzip() is None
        assert 'test_motion/v1/manifest.json' not in archive.namelist()
        assert archive.read('test_motion/v1/policy.onnx') == (args.output / 'policy.onnx').read_bytes()
    with pytest.raises(FileExistsError):
        export_package(args)
    (args.output / 'policy.onnx').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='inventory or digest'):
        verify_integrity(args.output)
    runtime['annotations']['review_change'] = True
    write_json(args.output / 'runtime.json', runtime)
    with pytest.raises(ValueError, match='inventory or digest'):
        verify_integrity(args.output)


def test_reject_tampered_source(source_factory):
    args = source_factory()
    (args.source / 'policy.onnx').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='inventory mismatch'):
        export_package(args)
    assert not args.output.exists()


def test_standby_matches_historical_runtime_schemas(source_factory):
    # The upstream removed JSON schemas after 5ed1958. These frozen schemas
    # predate frame selection and motion.reference; they only cover standby.
    jsonschema = pytest.importorskip('jsonschema')
    args = source_factory(standby=True)
    export_package(args)
    for name in ('motion', 'runtime'):
        schema = read_json(Path(__file__).parent / 'schemas' / (name + '.schema.json'))
        jsonschema.Draft7Validator(schema).validate(read_json(args.output / (name + '.json')))


def test_reject_wrong_source_model_actions(source_factory):
    args = source_factory()
    np.savez(args.source / 'parity_samples.npz', observations=np.ones((1, 64), np.float32),
             actions=np.ones((1, 12), np.float32))
    manifest = read_json(args.source / 'export_manifest.json')
    manifest['files']['parity_samples.npz'] = sha(args.source / 'parity_samples.npz')
    write_json(args.source / 'export_manifest.json', manifest)
    with pytest.raises(AssertionError):
        export_package(args)
    assert not args.output.exists()


def test_reject_repeated_motion_without_changing_semantics(source_factory):
    args = source_factory(standby=True, overrides=['task.terminate_at_motion_end=true'])
    args.static_standby = False
    with pytest.raises(ValueError, match='outside supported'):
        export_package(args)
    assert not args.output.exists()


def test_reject_duration_outside_native_reference_range(source_factory):
    args = source_factory(overrides=['task.episode_length_s=1.0'])
    with pytest.raises(ValueError, match='training timing'):
        export_package(args)


def test_preserve_soft_target_limits_and_grouped_scale(source_factory):
    args = source_factory(overrides=['action.clip_target_to_limits=true',
                          'action.scale={hip_joint:0.1,thigh_joint:0.2,calf_joint:0.3}'])
    export_package(args)
    runtime = read_json(args.output / 'runtime.json')
    config = OmegaConf.load(args.source / 'resolved_config.yaml')
    robot = read_json(ROOT / config.sim.robot.models.isaaclab.asset_manifest)
    lower, upper = target_bounds(robot, runtime['action']['joint_names'], config.robot.soft_joint_limit_factor)
    np.testing.assert_allclose(runtime['action']['lower'], lower)
    np.testing.assert_allclose(runtime['action']['upper'], upper)
    np.testing.assert_allclose(runtime['action']['scale'], [.1, .2, .3] * 4)
    assert runtime['action']['target_limit_behavior'] == 'clip'


@pytest.mark.parametrize('value', ['../escape', '', '.', 'a/b'])
def test_reject_unsafe_identity(value):
    with pytest.raises(ValueError):
        identity_part(value)


def test_reject_duplicate_json_keys(tmp_path):
    path = tmp_path / 'bad.json'
    path.write_text('{"name":1,"name":2}')
    with pytest.raises(ValueError, match='Duplicate'):
        read_json(path)


def test_reject_moving_standby():
    arrays = {name: np.zeros((2, 3)) for name in
              ('body_pos_w', 'body_quat_w', 'joint_pos', 'body_lin_vel_w', 'body_ang_vel_w', 'joint_vel')}
    arrays['joint_pos'][1, 0] = .1
    with pytest.raises(ValueError, match='moving'):
        validate_static_standby(arrays, {'mode': 'none'}, False)
