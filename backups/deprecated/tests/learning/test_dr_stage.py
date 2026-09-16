# Archived: retired grouped/initialization DR contract.
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import torch
from sim2real.config.runtime import compose_experiment
from sim2real.tasks.domain_randomization import ramp_factor
from sim2real.learning.rsl import restore
from sim2real.policy.tensor import interface


class DRStageTests(unittest.TestCase):
    def test_dr_initial_rate_overrides_restored_optimizer(self):
        root=Path(__file__).resolve().parents[2]
        c=compose_experiment(root,['experiment=kuabu_freebase_stepping_dr_grouped',
                                   'train.checkpoint=/tmp/source.pt']).config
        self.assertEqual(c.algorithm.learning_rate,1e-5)
        source=torch.nn.Linear(2,2)
        optimizer=torch.optim.Adam(source.parameters(),lr=.001)
        source(torch.ones(1,2)).sum().backward(); optimizer.step()
        target=torch.nn.Linear(2,2)
        target_optimizer=torch.optim.Adam(target.parameters(),lr=1e-5)
        runner=SimpleNamespace(alg=SimpleNamespace(policy=target,optimizer=target_optimizer,
                              schedule='adaptive',learning_rate=1e-5),device='cpu')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model_2999.pt'
            torch.save({'model_state_dict':source.state_dict(),
                        'optimizer_state_dict':optimizer.state_dict()},p)
            (p.parent/'policy_interface.json').write_text(json.dumps(interface(c,list(c.observation.joint_position_offsets))))
            restore(runner,c,p,'new-stage')
        self.assertEqual(runner.alg.learning_rate,1e-5)
        self.assertEqual(target_optimizer.param_groups[0]['lr'],1e-5)
        self.assertTrue(target_optimizer.state)

    def config(self):
        root=Path(__file__).resolve().parents[2]
        return compose_experiment(root,['experiment=jumping_jack_boss_dr','train.checkpoint=/tmp/source.pt']).config

    def test_ramp(self):
        c=self.config()
        self.assertTrue(c.randomization.enabled)
        self.assertFalse(c.curriculum.enabled)
        for iteration,expected in [(0,0),(100,0),(1050,.5),(2000,1),(3000,1)]:
            self.assertEqual(ramp_factor(c.randomization,iteration),expected)

    def test_finetune_retains_normalizer(self):
        c=self.config()
        names=list(c.observation.joint_position_offsets)
        def policy():
            return torch.nn.ModuleDict({'actor':torch.nn.Linear(2,2),
                                        'actor_obs_normalizer':torch.nn.BatchNorm1d(2)})
        source=policy()
        source['actor_obs_normalizer'].running_mean.fill_(7)
        target=policy()
        runner=SimpleNamespace(alg=SimpleNamespace(policy=target),device='cpu',current_learning_iteration=99)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model_10.pt'
            torch.save({'model_state_dict':source.state_dict()},p)
            (p.parent/'policy_interface.json').write_text(json.dumps(interface(c,names)))
            self.assertEqual(restore(runner,c,p,'new-stage'),0)
            for key,value in source.state_dict().items():
                torch.testing.assert_close(target.state_dict()[key],value)
