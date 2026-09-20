"""Playback configuration and export integrity checks without Isaac Lab."""
import json
from pathlib import Path
import tempfile
import unittest

from omegaconf import OmegaConf
import torch

from sim2real.config.runtime import compose_experiment
from sim2real.learning.preflight import preflight
from sim2real.policy.export import build_policy, export_checkpoint
from sim2real.policy.playback import prepare_playback
from sim2real.policy.contract import interface

ROOT = Path(__file__).resolve().parents[2]


class PolicyPlaybackTests(unittest.TestCase):
    def prepare(self, root, overrides=None):
        experiment = compose_experiment(ROOT,overrides or ['motion.bundle=assets/motions/kaihe0915'])
        _,_,metadata,contract = preflight(experiment)
        metadata.update(interface(experiment.config,metadata['joint_names'],
            {'link_names':['base','FL','FR','RL','RR'],'shape_count':5,
             'shape_order':'PhysX articulation material-property index'}))
        policy = build_policy(experiment.config,metadata,ROOT)
        OmegaConf.save(experiment.config,root/'resolved_config.yaml')
        (root/'policy_interface.json').write_text(json.dumps(metadata))
        checkpoint = root/'model_0.pt'
        torch.save({'model_state_dict':policy.state_dict(),'iter':0,
                    'infos':{'completed_iterations':1,'contract_sha256':contract}},checkpoint)
        export_checkpoint(checkpoint,root/'export',ROOT)
        return root/'export'

    def test_remote_mimic_export_disables_external_force_and_uses_local_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.prepare(Path(tmp), ['motion.bundle=assets/motions/kaihe0915',
                'machine.runs_dir=/home/ubuntu/work/sim2real/refactor/runs'])
            before = (folder/'resolved_config.yaml').read_bytes()
            saved = OmegaConf.load(folder/'resolved_config.yaml')
            for collection in (False, True):
                experiment,_,_,_,_ = prepare_playback(folder,ROOT,device='cpu',collection=collection)
                c = experiment.config
                self.assertFalse(c.randomization.enabled)
                self.assertTrue(c.randomization.foot_force.enabled)  # Total DR switch gates execution.
                self.assertFalse(c.randomization.capability.enabled)
                self.assertEqual(experiment.paths()['machine.runs_dir'],str(ROOT/'outputs'/'isaaclab'))
                self.assertEqual((c.robot.stiffness,c.robot.damping),(saved.robot.stiffness,saved.robot.damping))
                self.assertEqual(c.reward.kind,'zest')
            self.assertEqual(before,(folder/'resolved_config.yaml').read_bytes())

    def test_saved_config_and_evaluation_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self.prepare(root)
            before = (folder/'resolved_config.yaml').read_bytes()
            experiment,_,_,model,_ = prepare_playback(folder,ROOT,device='cpu')
            c = experiment.config
            saved = OmegaConf.load(folder/'resolved_config.yaml')
            self.assertEqual(c.train.num_envs,1)
            self.assertEqual(c.rsi.start_mode,'first')
            self.assertFalse(c.randomization.enabled)
            self.assertFalse(c.randomization.capability.enabled)
            self.assertEqual(c.task.episode_length_s,10.)
            self.assertEqual(c.reward.terms.keybody_position.parameters.sigma,saved.reward.terms.keybody_position.parameters.sigma)
            self.assertEqual(c.reward.terms.keybody_position.parameters.aggregation,'power_mean_4')
            self.assertEqual(c.action.scale,saved.action.scale)
            self.assertEqual(c.observation.normalization,'running')
            self.assertEqual(model,folder/'policy.pt')
            self.assertEqual(before,(folder/'resolved_config.yaml').read_bytes())
            with self.assertRaisesRegex(ValueError,'joint_names'):
                prepare_playback(model,ROOT,2,'cpu','side_step_keyframe_opposite','random')
            alternate,_,_,_,_ = prepare_playback(model,ROOT,2,'cpu','kaihe0915','random')
            self.assertEqual(alternate.config.train.num_envs,2)
            self.assertEqual(alternate.config.rsi.start_mode,'random')

    def test_playback_never_applies_training_assistance(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.prepare(Path(tmp),['motion.bundle=assets/motions/kaihe0915',
                                              'assistive_wrench.enabled=true'])
            for collection in (False,True):
                experiment,*_ = prepare_playback(folder,ROOT,device='cpu',collection=collection)
                self.assertFalse(experiment.config.assistive_wrench.enabled)
            self.assertTrue(OmegaConf.load(folder/'resolved_config.yaml').assistive_wrench.enabled)

    def test_tampering_and_unsafe_motion_path_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.prepare(Path(tmp))
            with self.assertRaisesRegex(ValueError,'directory name'):
                prepare_playback(folder,ROOT,motion_name='../bad')
            (folder/'policy.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                prepare_playback(folder,ROOT)


if __name__ == '__main__':
    unittest.main()
