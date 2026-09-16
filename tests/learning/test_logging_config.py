from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from omegaconf import OmegaConf
from sim2real.config.schema import Experiment
from sim2real.learning.rsl import runner_config, make_runner


ROOT = Path(__file__).resolve().parents[2]


class LoggingTests(unittest.TestCase):
    def config(self):
        c = OmegaConf.structured(Experiment)
        for name,path in {
            'logging':'infrastructure/logging/default', 'algorithm':'learning/algorithm/ppo',
            'network':'learning/network/default','train':'learning/train/default',
            'observation':'learning/observation/default'}.items():
            # Observation contract is undergoing migration; only its normalization
            # is used by runner_config in these logging tests.
            data = OmegaConf.load(ROOT/f'configs/{path}.yaml')
            if name == 'observation':
                c.observation.normalization = data.normalization
            else:
                c = OmegaConf.merge(c,{name:data})
        c.machine.device = 'cpu'
        c.randomization.enabled = False
        return c

    def test_switches_independent(self):
        c = self.config()
        self.assertEqual(runner_config(c)['logger'],'tensorboard')
        c.logging.tensorboard.enabled = False
        cfg = runner_config(c)
        self.assertEqual(cfg['logger'],'none')
        self.assertFalse(cfg['collect_episode_logs'])
        self.assertTrue(c.logging.jsonl.enabled)
        self.assertTrue(cfg['console_logging'])
        c.logging.console.enabled = False
        self.assertFalse(runner_config(c)['console_logging'])

    def test_disabled_writer_keeps_checkpoint_directory(self):
        c = self.config()
        c.logging.tensorboard.enabled = False
        class FakeRunner:
            def __init__(self,env,cfg,log_dir,device):
                self.env,self.cfg,self.log_dir,self.device = env,cfg,log_dir,device
                self.writer = None
                self.current_learning_iteration = 0
            def _prepare_logging_writer(self):
                raise AssertionError('Disabled TensorBoard must not create a writer')
            def save(self,path,infos):
                self.saved = (path,infos)
        with patch.dict('sys.modules',{'rsl_rl.runners':NS(OnPolicyRunner=FakeRunner)}):
            runner = make_runner(NS(unwrapped=NS()),c,'/tmp/not-created-logging-test','contract')
            runner._prepare_logging_writer()
            self.assertIsNone(runner.writer)
            self.assertEqual(runner.log_dir,'/tmp/not-created-logging-test')
            runner.save('checkpoint.pt')
            self.assertEqual(runner.saved[1]['contract_sha256'],'contract')

    def test_all_disabled_skips_metric_computation(self):
        c = self.config()
        for output in c.logging.values():
            output.enabled = False
        class ForbiddenEnvironment:
            @property
            def unwrapped(self):
                raise AssertionError('Disabled logging must not access diagnostics')
        class FakeRunner:
            def __init__(self, env, cfg, log_dir, device):
                self.env = env
        with patch.dict('sys.modules', {'rsl_rl.runners': NS(OnPolicyRunner=FakeRunner)}):
            runner = make_runner(ForbiddenEnvironment(), c, '/tmp/not-created-logging-test', 'contract')
            runner.log({'it': 0})

    def test_jsonl_receives_ppo_without_tensorboard(self):
        import tempfile
        import json
        c = self.config()
        c.logging.tensorboard.enabled = False
        c.logging.console.enabled = False
        class FakeRunner:
            def __init__(self,env,cfg,log_dir,device):
                self.env,self.log_dir,self.writer = env,log_dir,None
        env = NS(unwrapped=NS(metrics=NS(drain=lambda:{'Episode/return':2.})))
        with tempfile.TemporaryDirectory() as folder, \
             patch.dict('sys.modules',{'rsl_rl.runners':NS(OnPolicyRunner=FakeRunner)}):
            runner = make_runner(env,c,folder,'contract')
            runner.log({'it':3,'loss_dict':{'value_function':.2,'PPO/approx_kl':.01}})
            row = json.loads((Path(folder)/'metrics.jsonl').read_text())
            self.assertEqual(row['Loss/value_function'],.2)
            self.assertEqual(row['PPO/approx_kl'],.01)
            self.assertEqual(row['Episode/return'],2.)

    def test_algorithm_diagnostics_follow_any_output(self):
        c = self.config()
        for output in c.logging.values():
            output.enabled = False
        self.assertFalse(runner_config(c)['algorithm']['diagnostics_enabled'])
        for name in c.logging:
            c.logging[name].enabled = True
            self.assertTrue(runner_config(c)['algorithm']['diagnostics_enabled'])
            c.logging[name].enabled = False
