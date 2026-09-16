"""Keep numeric failures explicit without per-parameter host synchronization."""
from pathlib import Path
from unittest.mock import patch
import pytest
import torch
from sim2real.learning.rsl import load_rsl

load_rsl(Path(__file__).resolve().parents[2]/'third_party/rsl_rl')
from rsl_rl.utils.finite_checks import assert_finite


def test_valid_mapping_does_not_check_individual_tensors_on_host():
    data = {'actor':{'weight':torch.ones(4,3),'bias':torch.zeros(4)},
            'critic':torch.ones(3), 'unused':None, 'empty':torch.empty(0)}
    with patch('rsl_rl.utils.finite_checks._assert_tensor',side_effect=AssertionError('per-tensor host check')):
        assert_finite('policy',data)
        assert_finite('empty',{})


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-float('inf')])
def test_mapping_failure_keeps_context_and_tensor_name(value):
    data = {'good':torch.ones(2),'nested':{'bad':torch.tensor([1.,value])}}
    with pytest.raises(FloatingPointError,match="policy.nested.bad.*after backward.*1/2.*first_index=\\(1,\\)"):
        assert_finite('policy',data,context='after backward')


def test_scalar_failure():
    with pytest.raises(FloatingPointError,match='loss'):
        assert_finite('loss',torch.tensor(float('nan')))
