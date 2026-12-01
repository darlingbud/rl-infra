"""Offline package export against small synthetic ONNX fixtures; no robot IO."""
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from omegaconf import OmegaConf
import pytest

from deployment_export.export import export,validate_runtime_layout
from deployment_export.package_helpers import identity_part, read_json, sha, verify_integrity, write_json
from rl_infra.config.experiment import compose_experiment
from rl_infra.environment.motion.validation import inspect_motion
from rl_infra.policy.contract import interface

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('observation,match',[
    ({'actor_terms':['joint_pos','future_reference'],'actor_history_terms':[]},'future_reference'),
    ({'actor_terms':['joint_pos'],'actor_history_terms':['joint_pos']},'history'),
])
def test_runtime_export_explicitly_rejects_unrepresented_actor_layouts(observation,match):
    with pytest.raises(ValueError,match=match):
        validate_runtime_layout('schema 2.0',observation)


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
        width = metadata['observations']['actor']['dimension']
        weight = onnx.numpy_helper.from_array(np.zeros((width, 12), np.float32), name='weight')
        graph = onnx.helper.make_graph([
            onnx.helper.make_node('MatMul', ['observation_history', 'weight'], ['raw_action_mean'])],
            'synthetic_zero_policy',
            [onnx.helper.make_tensor_value_info('observation_history', onnx.TensorProto.FLOAT, [1, width])],
            [onnx.helper.make_tensor_value_info('raw_action_mean', onnx.TensorProto.FLOAT, [1, 12])],
            [weight])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid('', 17)])
        model.ir_version = 9
        onnx.save(model, source / 'policy.onnx')
        np.savez(source / 'parity_samples.npz', observations=np.ones((2, width), np.float32),
                 actions=np.zeros((2, 12), np.float32))
        write_json(source / 'export_manifest.json', dict(format='onnx',
                   files={p.name: sha(p) for p in source.iterdir()}))
        return SimpleNamespace(source=source, project_root=ROOT, output=tmp_path / 'package',
                               action_id='test_motion', action_version='v1', display_name='测试动作',
                               static_standby=standby)
    return create


@pytest.mark.parametrize('offsets', [False, True])
def test_export_v1_passes_runtime_verifier(source_factory, offsets):
    args = source_factory(overrides=['model/observation@observation=mimic_offsets'] if offsets else [])
    runtime_root = ROOT.parent/'lowlevel-runtime'
    result = export(args.source, args.output, ROOT, args.action_id, args.action_version, args.display_name,
                    contract_dir=runtime_root/'contracts/action-package/v1',
                    verifier=runtime_root/'output/rlinfra-v1-verifier/motion_policy_check')
    assert result['validation']['status'] == 'passed'
    motion = verify_integrity(args.output)
    assert motion['schema_version'] == 'go2.action-package.motion.v1'
    assert {item['path'] for item in motion['files']} == {'runtime.json', 'policy.onnx', 'reference.npz'}
    assert read_json(args.output/'runtime.json')['policy_type'] == 'finite_duration'
