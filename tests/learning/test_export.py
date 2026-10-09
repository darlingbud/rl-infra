"""Offline export parity, normalization preservation and validation failures."""
import json
from pathlib import Path
import tempfile
import unittest

from omegaconf import OmegaConf
import torch

from rl_infra.config.runtime import compose_experiment
from rl_infra.policy.export import build_policy, export_checkpoint
from rl_infra.policy.tensor import interface

ROOT = Path(__file__).resolve().parents[2]


class ExportTests(unittest.TestCase):
    def prepare(self, path):
        config = compose_experiment(ROOT,['observation.normalization=running']).config
        metadata = interface(config,[str(i) for i in range(12)],
            {'link_names':['base','FL','FR','RL','RR'],'shape_count':5,
             'shape_order':'PhysX articulation material-property index'})
        policy = build_policy(config,metadata,ROOT)
        policy.actor_obs_normalizer._mean.fill_(.7)
        policy.actor_obs_normalizer._std.fill_(1.3)
        OmegaConf.save(config,path/'resolved_config.yaml')
        (path/'policy_interface.json').write_text(json.dumps(metadata))
        checkpoint = path/'model_12.pt'
        torch.save({'model_state_dict':policy.state_dict(),'iter':12,
                    'infos':{'completed_iterations':13,'contract_sha256':'test-contract'}},checkpoint)
        return checkpoint,policy

    def test_export_parity_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, policy = self.prepare(root)
            result = export_checkpoint(checkpoint,root/'export',ROOT)
            exported = torch.jit.load(str(root/'export/policy.pt')).eval()
            obs = torch.randn(5,64)
            with torch.inference_mode():
                torch.testing.assert_close(exported(obs),policy.act_inference({'policy':obs}))
                torch.testing.assert_close(exported(obs),exported(obs))
            self.assertEqual(result['completed_iterations'],13)
            self.assertEqual(result['input']['shape'],['batch',64])
            self.assertEqual(result['output']['shape'],['batch',12])
            self.assertEqual((root/'export/model_12.pt').read_bytes(),checkpoint.read_bytes())
            with self.assertRaises(FileExistsError):
                export_checkpoint(checkpoint,root/'export',ROOT)

    def test_invalid_checkpoint_and_interface(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint,_ = self.prepare(root)
            data = torch.load(checkpoint,weights_only=True)
            data['model_state_dict']['actor.0.weight'][0,0] = float('nan')
            torch.save(data,checkpoint)
            with self.assertRaisesRegex(ValueError,'Non-finite'):
                export_checkpoint(checkpoint,root/'export',ROOT)
            self.assertFalse((root/'export').exists())
            checkpoint,_ = self.prepare(root)
            metadata = json.loads((root/'policy_interface.json').read_text())
            metadata['action']['scale'] = .1
            (root/'policy_interface.json').write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError,'interface/config mismatch'):
                export_checkpoint(checkpoint,root/'export',ROOT)


if __name__ == '__main__':
    unittest.main()
