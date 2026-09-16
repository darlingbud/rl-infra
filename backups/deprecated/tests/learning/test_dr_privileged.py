# Archived historical reward/observation contract; not part of active runtime.
"""Validate asymmetric observations and real checkpoint Actor preservation."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import torch
from omegaconf import OmegaConf
from sim2real.config.runtime import compose_experiment, ConfigurationError
from sim2real.policy.tensor import interface
from sim2real.policy.export import build_policy
from sim2real.learning.rsl import restore

ROOT = Path(__file__).resolve().parents[2]

class PrivilegedTests(unittest.TestCase):
    def test_layout_and_actor_exclusion(self):
        old = compose_experiment(ROOT,['experiment=kaihetiao_wbto_dr_grouped','train.checkpoint=/tmp/source.pt']).config
        new = compose_experiment(ROOT,['experiment=bst_cross_leg_wbto_dr_privileged','train.checkpoint=/tmp/source.pt']).config
        names = list(new.observation.joint_position_offsets)
        a,b = interface(old,names),interface(new,names)
        self.assertEqual(a['observations']['actor'],b['observations']['actor'])
        self.assertEqual(b['observations']['critic']['dimension']-a['observations']['critic']['dimension'],106)
        self.assertFalse(any(t['name'].startswith('dr_') for t in b['observations']['critic']['history_terms']))
        with self.assertRaises(ConfigurationError):
            compose_experiment(ROOT,['experiment=bst_cross_leg_wbto_dr_privileged',
                                     'observation.actor_terms=[dr_mass]'])

    def test_real_checkpoint_actor_survives_critic_resize(self):
        folder=ROOT/'imports/server15/bst_cross_leg_wbto/bst-cross-leg-wbto-phase1-nodr-env10240-10000-20260914/model_1400'
        if not (folder/'model_1400.pt').exists():
            self.skipTest('Local baseline checkpoint unavailable')
        from sim2real.config.schema import Experiment
        old=OmegaConf.merge(OmegaConf.structured(Experiment),OmegaConf.load(folder/'resolved_config.yaml'))
        meta=json.loads((folder/'policy_interface.json').read_text())
        old_policy=build_policy(old,meta,ROOT)
        old_policy.load_state_dict(torch.load(folder/'model_1400.pt',weights_only=True,map_location='cpu')['model_state_dict'])
        new=compose_experiment(ROOT,['experiment=bst_cross_leg_wbto_dr_privileged','train.checkpoint='+str(folder/'model_1400.pt')]).config
        policy=build_policy(new,interface(new,meta['joint_names']),ROOT)
        critic_before=policy.critic[0].weight.detach().clone()
        runner=NS(device='cpu',alg=NS(policy=policy),current_learning_iteration=0)
        restore(runner,new,folder/'model_1400.pt','unused-for-finetune')
        obs=torch.randn(4,meta['observations']['actor']['dimension'])
        with torch.no_grad():
            torch.testing.assert_close(policy.act_inference({'policy':obs}),old_policy.act_inference({'policy':obs}),rtol=0,atol=0)
        torch.testing.assert_close(policy.critic[0].weight,critic_before)
