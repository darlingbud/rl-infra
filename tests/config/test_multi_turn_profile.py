"""The source reproduction is isolated from native experiment composition."""

import json
from pathlib import Path
import shutil

import pytest

from rl_infra.config.experiment import ConfigurationError, compose_experiment

ROOT = Path(__file__).resolve().parents[2]


def test_original_profile_has_source_learning_contract():
    exp = compose_experiment(ROOT, ['experiment=amp_multi_turn'])
    c = exp.config
    assert c.runtime == 'ohmyamp'
    assert c.sim.dt * c.sim.decimation == 0.02
    assert c.train.randomize_initial_episode_length
    assert c.train.num_envs == 4096
    assert c.task.command.curriculum and c.task.command.curriculum_resets == 600000
    assert c.network.obs_groups.actor == ['policy']
    assert c.network.obs_groups.critic == ['policy', 'critic']
    assert list(c.observation.policy.terms) == [
        'turn_command',
        'base_ang_vel',
        'projected_gravity',
        'joint_pos_rel',
        'joint_vel_rel',
        'last_action',
    ]
    assert len(c.reward) == 14
    assert c.reward.joint_torque.weight == -1e-5
    assert c.reward.success_bonus.weight == 100
    assert c.algorithm.disc_batch_size == 4096
    assert c.algorithm.disc_reward_weight == 0.2
    assert c.motion.sampling_weights == [0.3, 1.0, 1.0]
    assert c.amp.action_delay_steps == 2
    assert exp.resources(strict=True)['issues'] == []


def test_native_experiments_do_not_select_original_runtime():
    for name in ['mimic', 'amp_yaw_turn', 'mimic_stand_robust']:
        c = compose_experiment(ROOT, [f'experiment={name}']).config
        assert c.get('runtime') is None
        assert c.machine.rsl_rl_dir == 'third_party/rsl_rl'
        assert c.train.randomize_initial_episode_length is True


@pytest.mark.parametrize(
    'override',
    [
        'train.num_envs=0',
        'train.iterations=-1',
        'sim.dt=.nan',
        'amp.action_delay_steps=-1',
        'motion.sampling_weights=[0,1,1]',
        'task.command.curriculum_resets=0',
        'train.resume_mode=full',
        'train.resume_mode=finetune',
        'collection.enabled=true',
        'algorithm.disc_batch_size=0',
    ],
)
def test_invalid_source_settings_fail_before_simulation(override):
    with pytest.raises(ConfigurationError):
        compose_experiment(ROOT, ['experiment=amp_multi_turn', override])


def test_reference_time_grid_cannot_be_silently_resampled():
    exp = compose_experiment(ROOT, ['experiment=amp_multi_turn', 'sim.dt=.004'])
    with pytest.raises(ConfigurationError, match='one reference frame'):
        exp.resources(strict=True)


def test_corrupt_reference_fails_before_simulation(tmp_path):
    target = tmp_path / 'motion'
    shutil.copytree(ROOT / 'assets/motions/amp_multi_turn', target)
    (target / 'motion.npz').write_bytes(b'corrupt')
    exp = compose_experiment(ROOT, ['experiment=amp_multi_turn', f'motion.bundle={target}'])
    with pytest.raises(ConfigurationError, match='checksum mismatch'):
        exp.resources(strict=True)


def test_source_snapshot_uses_common_manifest_without_overwriting(tmp_path):
    exp = compose_experiment(ROOT, ['experiment=amp_multi_turn'])
    target = exp.snapshot(tmp_path / 'snapshot')
    manifest = json.loads((target / 'config_manifest.json').read_text())
    assert manifest['resources']['issues'] == []
    assert 'configs/experiment/amp_multi_turn.yaml' in manifest['config_sources']
    with pytest.raises(FileExistsError):
        exp.snapshot(target)
