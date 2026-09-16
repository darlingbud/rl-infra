"""Diagnostic switches change work performed, not PPO learning semantics."""
import contextlib
import io
from pathlib import Path
from unittest.mock import patch
import torch
from sim2real.config.runtime import compose_experiment
from sim2real.learning.rsl import load_rsl,make_runner
from test_minimal_training import FakeEnv


ROOT = Path(__file__).resolve().parents[2]


def test_logging_off_skips_diagnostics_but_preserves_updates(tmp_path):
    torch.set_num_threads(1)
    load_rsl(ROOT/'third_party/rsl_rl')
    from rsl_rl.algorithms.ppo import PPO
    from rsl_rl.utils.finite_checks import assert_finite
    outcomes = []
    for enabled in (True,False):
        config = compose_experiment(ROOT,['machine.device=cpu','randomization.enabled=false',
            'train.steps_per_env=4','algorithm.num_mini_batches=2','algorithm.num_learning_epochs=2',
            'network.actor_hidden_dims=[8]','network.critic_hidden_dims=[8]',
            'logging.tensorboard.enabled=false','logging.jsonl.enabled=false',
            f'logging.console.enabled={str(enabled).lower()}']).config
        torch.manual_seed(123)
        (tmp_path/str(enabled)).mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            runner = make_runner(FakeEnv(),config,tmp_path/str(enabled),'test-contract')
            checks = []
            def record(name,value,**kwargs):
                checks.append(name)
                return assert_finite(name,value,**kwargs)
            if enabled:
                runner.learn(2)
            else:
                variance = torch.var
                def required_variance(*args,**kwargs):
                    # Running observation normalization still needs variance;
                    # explained variance instead flattens the whole rollout.
                    assert 'dim' in kwargs, 'unneeded explained variance'
                    return variance(*args,**kwargs)
                with patch.object(PPO,'_gradient_norm',side_effect=AssertionError('unneeded gradient reduction')), \
                     patch('torch.var',side_effect=required_variance), \
                     patch('rsl_rl.algorithms.ppo.assert_finite',side_effect=record):
                    runner.learn(2)
                assert 'ppo.approx_kl' not in checks
                assert 'ppo.clip_fraction' not in checks
                assert 'ppo.loss' in checks and 'policy.gradient' in checks and 'policy.parameter' in checks
                assert not list((tmp_path/str(enabled)).glob('events*'))
            assert (tmp_path/str(enabled)/'model_1.pt').is_file()
            outcomes.append((runner.alg.policy.state_dict(),runner.alg.optimizer.state_dict(),runner.alg.learning_rate))
    torch.testing.assert_close(outcomes[0],outcomes[1],rtol=0,atol=0)
