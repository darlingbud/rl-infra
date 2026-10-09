"""Incomplete full resumes must fail before changing weights or physics."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import pytest
from rl_infra.config.runtime import compose_experiment
from rl_infra.learning.rsl import restore


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('missing,message',[
    ('schema_version','schema 2.0'),
    ('capability_curriculum_state_dict','saved DR curriculum state'),
    ('rsi_state','saved adaptive RSI state'),
])
def test_full_resume_requires_algorithmic_state(missing,message):
    config = compose_experiment(ROOT,['train.resume_mode=full','train.checkpoint=unused.pt',
                                      'randomization.capability.enabled=true']).config
    data = dict(iter=2,infos=dict(schema_version='2.0',contract_sha256='same',
        completed_iterations=3,rsi_state={'present':True}),capability_curriculum_state_dict={'present':True})
    if missing == 'capability_curriculum_state_dict':
        del data[missing]
    else:
        del data['infos'][missing]
    runner = NS(device='cpu',load_checkpoint=Mock(),
                env=NS(unwrapped=NS(adaptive_sampler=Mock()),reset=Mock()))
    with patch('torch.load',return_value=data) as read:
        with pytest.raises(ValueError,match=message):
            restore(runner,config,'unused.pt','same')
    assert read.call_count == 1
    runner.load_checkpoint.assert_not_called()
    runner.env.reset.assert_not_called()
