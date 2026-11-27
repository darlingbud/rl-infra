"""G1 history/goal inference remains distinct from the Go2 deployment ABI."""
import json

import pytest
import torch

from rl_infra.policy.reference_tracking import export_policy
from rl_infra.learning.runtime.tracking.factory import make_learner,make_task
from tests.support.reference import config
from tests.support.reference import fixture_motion


@pytest.mark.parametrize('name',['supermimic_g1_reference','ppo_g1_reference'])
def test_reference_inference_export_is_frozen_and_has_two_inputs(tmp_path,name):
    c = config(name)
    kin,motion = fixture_motion()
    learner = make_learner(c,motion,make_task(c,kin,motion,device='cpu'),device='cpu')
    learner.pi.obs_norm.update(torch.randn(4,93))
    before = {key:value.clone() for key,value in learner.pi.state_dict().items()}
    result = export_policy(learner.pi,c,tmp_path/'export')
    assert result['format'] == 'tracking_torchscript'
    assert result['parity_max_abs_error'] < 1e-6
    interface = json.loads((tmp_path/'export/policy_interface.json').read_text())
    assert not interface['lowlevel_runtime_compatible']
    assert interface['history']['shape'] == [None,3,93]
    assert interface['goal']['shape'] == [None,146]
    policy = torch.jit.load(str(tmp_path/'export/policy.pt'))
    assert policy(torch.zeros(5,3,93),torch.zeros(5,146)).shape == (5,29)
    for key,value in learner.pi.state_dict().items():
        torch.testing.assert_close(value,before[key],rtol=0,atol=0)
    with pytest.raises(FileExistsError): export_policy(learner.pi,c,tmp_path/'export')


def test_export_reconstructs_eager_actor_and_preserves_rng(tmp_path):
    c = config('ppo_g1_reference')
    kin,motion = fixture_motion()
    learner = make_learner(c,motion,make_task(c,kin,motion,device='cpu'),device='cpu')
    learner.pi.forward = torch.compile(learner.pi.forward,backend='eager')
    before = torch.random.get_rng_state().clone()
    export_policy(learner.pi,c,tmp_path/'export')
    assert torch.equal(torch.random.get_rng_state(),before)


def test_legacy_go2_exporter_explicitly_rejects_tracking_checkpoint(tmp_path):
    from omegaconf import OmegaConf
    from rl_infra.policy.export import export_checkpoint
    c = config('ppo_g1_reference')
    OmegaConf.save(c,tmp_path/'resolved_config.yaml')
    directory = tmp_path/'checkpoints'
    directory.mkdir()
    checkpoint = directory/'final.pt'
    checkpoint.write_bytes(b'not opened: reject by saved runtime before tensor loading')
    with pytest.raises(ValueError,match='two-input history/goal'):
        export_checkpoint(checkpoint,tmp_path/'export',tmp_path)


def test_legacy_go2_tracking_checkpoint_reports_incompatible_observation_interface(tmp_path):
    from omegaconf import OmegaConf
    from rl_infra.policy.export import export_checkpoint

    OmegaConf.save(OmegaConf.create({
        'runtime': 'tracking_shared',
        'robot': {'name': 'go2_12dof_reference'},
    }), tmp_path/'resolved_config.yaml')
    checkpoint = tmp_path/'checkpoint_1.pt'
    checkpoint.write_bytes(b'not opened: reject by saved runtime before tensor loading')

    with pytest.raises(ValueError, match='incompatible two-input history/goal policy'):
        export_checkpoint(checkpoint, tmp_path/'export', tmp_path)
