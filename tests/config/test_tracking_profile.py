"""Hydra ownership, strict combinations and no-simulation configuration checks."""
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest
from omegaconf import OmegaConf

from rl_infra.config.experiment import ConfigurationError, compose_experiment
from rl_infra.config.tracking.resolve import compare_shared, shared_digest
from rl_infra.config.tracking.validate import resolved_contract

ROOT = Path(__file__).resolve().parents[2]


def compose(name='supermimic_g1_reference', *overrides):
    return compose_experiment(ROOT, ['experiment='+name, *overrides])


def test_algorithms_share_one_task_recipe():
    sm, ppo = compose(), compose('ppo_g1_reference')
    assert compare_shared(sm.config, ppo.config) == []
    assert shared_digest(sm.config) == shared_digest(ppo.config)
    assert sm.config.algorithm.name == 'supermimic'
    assert ppo.config.algorithm.name == 'reference_ppo'
    assert resolved_contract(sm.config)['critic_statistics_source'] == 'real_start_and_imagined'
    assert resolved_contract(ppo.config)['actor_statistics_boundary'] == 'rollout_boundary'
    assert resolved_contract(sm.config)['goal_dim'] == 730
    assert OmegaConf.is_readonly(sm.config)


def test_algorithm_group_can_be_switched_without_changing_task():
    original = compose()
    switched = compose('supermimic_g1_reference', 'algorithm=reference_ppo')
    assert switched.config.algorithm.name == 'reference_ppo'
    assert not compare_shared(original.config, switched.config)


def test_changes_to_shared_fields_are_not_hidden():
    changed = compose('supermimic_g1_reference', 'reward.body_pos_std=0.2')
    differences = compare_shared(compose().config, changed.config)
    assert differences == [{'field': 'reward.body_pos_std', 'left': 0.3, 'right': 0.2}]


@pytest.mark.parametrize('override', [
    'sim.physics_dt=0', 'sim.control_substeps=2', 'motion.fps=30',
    'robot.name=go2', 'algorithm.name=unknown', 'train.num_envs=0',
    'network.encoder_hidden=[32,0]', 'algorithm.schedule.updates_per_vector_step=nan',
    'algorithm.replay.capacity_vector_steps=2', 'algorithm.world_model.rollout_window=0',
    'algorithm.imagination.height_temperature=0', 'algorithm.schedule.warmup_vector_steps=1',
    'execution.policy_microbatch=8192', 'train.resume_mode=full',
    'train.checkpoint=/tmp/model.pt', 'normalization.critic_source=real_only',
    'normalization.epsilon=.nan', 'reward.body_ori_std=.inf',
    'initialization.return_temperature=.inf',
    '+algorithm.typo=1', '+task.python_target=bad.module',
    'algorithm.ppo={rollout_steps:24,epochs:5,minibatches:4,clip:0.2,entropy_coefficient:0.005}',
])
def test_invalid_combinations_rejected(override):
    with pytest.raises(ConfigurationError):
        compose('supermimic_g1_reference', override)


def test_unknown_robot_order_is_rejected():
    c = compose().config
    names = list(c.robot.joint_names)
    names[0], names[1] = names[1], names[0]
    with pytest.raises(ConfigurationError, match='SDK order'):
        compose('supermimic_g1_reference', 'robot.joint_names='+json.dumps(names))


def fixture_resources(tmp_path):
    c = compose().config
    robot = ET.Element('robot', name='fixture')
    for name in c.robot.tracked_bodies:
        ET.SubElement(robot, 'link', name=name)
    for name in c.robot.joint_names:
        ET.SubElement(robot, 'joint', name=name, type='revolute')
    urdf = tmp_path/'sim.robot.urdf'
    urdf.write_text(ET.tostring(robot, encoding='unicode'))
    (tmp_path/'motion.h5').write_bytes(b'metadata-only fixture, not a physical preflight')
    manifest = {'dof_names': list(c.robot.joint_names), 'root_quaternion_order': 'xyzw',
                'motion_fps': 50, 'clips': {'fixture': {'length': 64, 'start': 0, 'shard': 0, 'motion_fps': 50}},
                'hdf5_shards': [{'file': 'motion.h5'}]}
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps(manifest))
    return urdf, path, manifest


def test_resource_metadata_and_snapshot_do_not_claim_training_ready(tmp_path):
    urdf, manifest, _ = fixture_resources(tmp_path)
    experiment = compose('supermimic_g1_reference', 'sim.robot.urdf='+str(urdf), 'motion.manifest='+str(manifest))
    report = experiment.resources(strict=True)
    assert report['issues'] == [] and report['training_ready'] is False
    saved = experiment.snapshot(tmp_path/'snapshot')
    metadata = json.loads((saved/'config_manifest.json').read_text())
    assert metadata['resources']['training_ready'] is False
    assert metadata['resolved_paths']['sim.robot.urdf'] == str(urdf)
    with pytest.raises(FileExistsError):
        experiment.snapshot(saved)


def test_g1_preflight_is_explicitly_metadata_only(tmp_path):
    urdf, manifest, _ = fixture_resources(tmp_path)
    result = subprocess.run([sys.executable, '-m', 'rl_infra.cli.train', '--preflight',
        'experiment=supermimic_g1_reference', 'sim.robot.urdf='+str(urdf), 'motion.manifest='+str(manifest)],
        cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['status'] == 'preflight_passed'
    assert report['scope'] == 'resource_metadata_and_configuration'
    assert not report['simulation_verified'] and not report['runtime_verified']
    assert not report['training_quality_verified']


def test_g1_physx_never_falls_back(tmp_path):
    urdf, manifest, _ = fixture_resources(tmp_path)
    result = subprocess.run([sys.executable, '-m', 'rl_infra.cli.train', '--preflight',
        'experiment=supermimic_g1_reference', 'sim=isaaclab/reference',
        'sim.robot.urdf='+str(urdf), 'motion.manifest='+str(manifest)],
        cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 1
    assert 'No backend fallback' in result.stderr


def test_config_composition_does_not_import_physics_or_torch():
    code = ('import sys; from rl_infra.config.experiment import compose_experiment; '
            'compose_experiment(overrides=["experiment=ppo_g1_reference"]); '
            'assert not any(n in sys.modules for n in ["torch","mujoco","warp","isaaclab"])')
    subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)
