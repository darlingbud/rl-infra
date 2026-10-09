"""Configuration composition tests without simulator imports or training."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from omegaconf import OmegaConf

from rl_infra.cli.config import main
from rl_infra.config.runtime import ConfigurationError, compose_experiment


ROOT = Path(__file__).resolve().parents[2]


class ConfigTests(unittest.TestCase):
    def test_default_experiment_and_no_old_asset_binding(self):
        result = compose_experiment(ROOT)
        self.assertEqual(result.config.task.name, 'joint_tracking')
        self.assertEqual(result.config.train.num_envs, 4096)
        self.assertEqual(result.config.robot.asset_manifest,'assets/robots/go2/isaaclab/asset_manifest.json')
        self.assertIsNone(result.config.motion.bundle)
        self.assertFalse(result.resources()['training_ready'])
        self.assertEqual(len(result.resources()['issues']), 1)
        self.assertTrue(OmegaConf.is_readonly(result.config))

    def test_overrides_do_not_leak_between_compositions(self):
        self.assertEqual(compose_experiment(ROOT, ['train.num_envs=64']).config.train.num_envs, 64)
        self.assertEqual(compose_experiment(ROOT).config.train.num_envs, 4096)

    def test_default_declares_shared_model(self):
        result = compose_experiment(ROOT)
        self.assertEqual(result.paths()['robot.asset_manifest'],
                         str(ROOT / 'assets/robots/go2/isaaclab/asset_manifest.json'))
        self.assertEqual(result.paths()['robot.models.mujoco.asset_manifest'],
                         str(ROOT / 'assets/robots/go2/mujoco_grounded/asset_manifest.json'))
        self.assertIsNone(result.config.motion.bundle)
        self.assertEqual(result.config.reward.kind, 'zest')
        self.assertTrue(result.config.robot.models.isaaclab.merge_fixed_joints)
        with self.assertRaisesRegex(ConfigurationError,'fixed-joint merging'):
            compose_experiment(ROOT,['robot.models.isaaclab.merge_fixed_joints=false'])
        override = compose_experiment(ROOT, ['robot.asset_manifest=assets/robots/go2/other/asset_manifest.json'])
        self.assertEqual(override.paths()['robot.asset_manifest'],
                         str(ROOT / 'assets/robots/go2/other/asset_manifest.json'))

    def test_unknown_fields_and_bad_types_rejected(self):
        for override in ('train.num_env=32', '+train.typo=1', 'train.num_envs=abc', 'train.num_envs=2.5',
                         'algorithm.gamma=2', 'sim.dt=0', 'randomization.level=0.1',
                         'curriculum.enabled=true', 'network.actor_hidden_dims=[0]',
                         'observation.actor_terms=[unknown]', 'action.scale=.nan'):
            with self.subTest(override=override), self.assertRaises(ConfigurationError):
                compose_experiment(ROOT, [override])

    def test_removed_reward_and_observation_contracts_are_rejected(self):
        for override in ('+reward.twist_mimic={}', '+reward.zest.keybody_position_sigma_start=0.2',
                         '+observation.joint_position_offsets={}'):
            with self.subTest(override=override), self.assertRaises(ConfigurationError):
                compose_experiment(ROOT,[override])

    def test_only_current_training_profiles_remain_selectable(self):
        expected = {
            'experiment':{'default','loose_reward'},'learning/reward':{'default'},
            'learning/observation':{'default','history10_future10'},
            'learning/dr/randomization':{'default'},'learning/dr/curriculum':{'default'},
            'environment/task':{'mimic'},
        }
        for group,names in expected.items():
            with self.subTest(group=group):
                self.assertEqual({p.stem for p in (ROOT/'configs'/group).glob('*.yaml')},names)

    def test_current_termination_requires_thresholds_and_rejects_history_switch(self):
        for override in ('task.base_roll_pitch_rad=null','task.base_speed_m_s=null',
                         'task.base_roll_pitch_rad=0','task.base_speed_m_s=.nan',
                         'task.base_orientation_error_rad=null','task.base_orientation_error_rad=0',
                         'task.base_orientation_error_rad=.nan',
                         '+task.base_contact_use_history=true',
                         '+task.base_position_error_m=0.2','+task.base_orientation_error_rad=0.5',
                         '+task.base_gravity_z_error=0.8','+task.foot_height_error_m=0.1'):
            with self.subTest(override=override), self.assertRaises(ConfigurationError):
                compose_experiment(ROOT,[override])

    def test_control_frequency_consistency(self):
        with self.assertRaisesRegex(ConfigurationError, 'control_dt'):
            compose_experiment(ROOT, ['sim.decimation=2'])
        c = compose_experiment(ROOT, ['sim.decimation=2', 'deployment.control_dt=0.008'])
        self.assertEqual(c.config.sim.decimation, 2)

    def test_resume_modes_are_explicit(self):
        with self.assertRaisesRegex(ConfigurationError, 'train.checkpoint'):
            compose_experiment(ROOT, ['train.resume_mode=full'])
        with self.assertRaisesRegex(ConfigurationError, 'train.checkpoint'):
            compose_experiment(ROOT, ['train.checkpoint=models/new.pt'])
        c = compose_experiment(ROOT, ['train.resume_mode=weights_only', 'train.checkpoint=runs/model.pt'])
        self.assertEqual(c.paths()['train.checkpoint'], str(ROOT / 'runs/model.pt'))

    def test_finetune_flags_cannot_be_silently_ignored(self):
        with self.assertRaisesRegex(ConfigurationError,'finetune options'):
            compose_experiment(ROOT,['train.finetune_keep_iteration=true'])
        base = ['train.resume_mode=finetune','train.checkpoint=runs/model.pt']
        for overrides,message in (
            (['train.finetune_reset_critic=true','train.finetune_load_optimizer=true'],'fresh optimizer'),
            (['train.finetune_override_learning_rate=true'],'requires finetune_load_optimizer'),
            (['train.finetune_load_curriculum=true','randomization.enabled=false'],'enabled DR'),
            (['train.finetune_load_curriculum=true','randomization.capability.enabled=false'],'enabled DR')):
            with self.subTest(overrides=overrides),self.assertRaisesRegex(ConfigurationError,message):
                compose_experiment(ROOT,base+overrides)

    def test_missing_configuration_field_has_no_python_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / 'configs', root / 'configs')
            shutil.copyfile(ROOT / 'pyproject.toml', root / 'pyproject.toml')
            path = root / 'configs/learning/train/default.yaml'
            config = OmegaConf.load(path)
            del config['seed']
            OmegaConf.save(config, path)
            with self.assertRaises(ConfigurationError):
                compose_experiment(root)

    def test_paths_do_not_depend_on_cwd(self):
        before = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.chdir(tmp)
                c = compose_experiment(ROOT, ['motion.bundle=assets/motions/new'])
                self.assertEqual(c.paths()['motion.bundle'], str(ROOT / 'assets/motions/new'))
        finally:
            os.chdir(before)

    def test_snapshot_roundtrip_checksum_and_no_overwrite(self):
        c = compose_experiment(ROOT, ['train.num_envs=64'])
        with tempfile.TemporaryDirectory() as tmp:
            destination = c.snapshot(Path(tmp) / 'snapshot')
            payload = (destination / 'resolved_config.yaml').read_bytes()
            metadata = json.loads((destination / 'config_manifest.json').read_text())
            self.assertEqual(metadata['config_sha256'], hashlib.sha256(payload).hexdigest())
            self.assertEqual(OmegaConf.load(destination / 'resolved_config.yaml'), c.config)
            self.assertEqual(metadata['overrides'], ['train.num_envs=64'])
            self.assertIn('configs/experiment/default.yaml', metadata['config_sources'])
            with self.assertRaises(FileExistsError):
                c.snapshot(destination)
            self.assertEqual(payload, (destination / 'resolved_config.yaml').read_bytes())

    def test_strict_resources_fail_without_creating_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'must-not-exist'
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = main(['--project-root', str(ROOT), '--check-resources', '--snapshot', str(target)])
            self.assertEqual(code, 1)
            self.assertFalse(target.exists())

    def test_composition_does_not_import_backends(self):
        subprocess.run([sys.executable, '-B', '-c',
                        'import sys; from rl_infra.config.runtime import compose_experiment; '
                        f'compose_experiment({str(ROOT)!r}); '
                        "assert not set(sys.modules).intersection({'torch','isaaclab','isaacsim','mujoco','unitree_sdk2py'})"], check=True)


if __name__ == '__main__':
    unittest.main()
