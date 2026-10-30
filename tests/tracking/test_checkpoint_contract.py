"""Recovery rejects incompatible or nonfinite policy state before mutation."""
import copy

import pytest
import torch

from rl_infra.learning.runtime.tracking.checkpoints import restore
from rl_infra.learning.runtime.tracking.factory import make_learner,make_task
from tests.tracking.test_factory import config
from tests.tracking.test_source_reference import fixture_motion


@pytest.mark.parametrize('mismatch',['task','nan','shape','valid'])
def test_policy_only_recovery_requires_compatible_finite_state(mismatch):
    c = config('ppo_g1_reference')
    kin,motion = fixture_motion()
    learner = make_learner(c,motion,make_task(c,kin,motion,device='cpu'),device='cpu')
    contract = {'shared_configuration':{'history':3},'input_sha256':{'motion':'abc'}}
    saved = copy.deepcopy(learner.pi.state_dict())
    saved['dec.2.bias'].fill_(.1)
    bundle = {'format':'tracking_learning_state_v1','contract':copy.deepcopy(contract),'pi':saved}
    if mismatch == 'task': bundle['contract']['shared_configuration']['history'] = 4
    if mismatch == 'nan': saved['dec.2.bias'][0] = float('nan')
    if mismatch == 'shape': saved['dec.2.bias'] = torch.zeros(2)
    before = copy.deepcopy(learner.pi.state_dict())
    if mismatch == 'valid':
        assert restore(bundle,contract,learner,None,None,mode='weights_only') is None
        torch.testing.assert_close(learner.pi.dec[-1].bias,saved['dec.2.bias'])
    else:
        with pytest.raises(ValueError): restore(bundle,contract,learner,None,None,mode='weights_only')
        for key,value in learner.pi.state_dict().items(): torch.testing.assert_close(value,before[key],rtol=0,atol=0)
