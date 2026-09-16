"""Reject inexpensive resume errors without deserializing checkpoint tensors."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from sim2real.config.runtime import compose_experiment
from sim2real.learning.preflight import check_resume_files, preflight
from sim2real.policy.contract import interface

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('mode',['full','finetune','weights_only'])
def test_missing_checkpoint_fails_before_motion_or_physics(tmp_path,mode):
    experiment = compose_experiment(ROOT,[f'train.resume_mode={mode}',
        f'train.checkpoint={tmp_path / "missing.pt"}'])
    with patch('sim2real.learning.preflight.inspect_motion',side_effect=AssertionError('too late')):
        with pytest.raises(ValueError,match='checkpoint file not found'):
            preflight(experiment)


def test_empty_checkpoint_rejected(tmp_path):
    path = tmp_path/'model.pt'
    path.touch()
    c = compose_experiment(ROOT,['train.resume_mode=full',f'train.checkpoint={path}']).config
    with pytest.raises(ValueError,match='empty'):
        check_resume_files(c,path)


def test_finetune_requires_current_interface_without_loading_tensors(tmp_path):
    path = tmp_path/'model.pt'
    path.write_bytes(b'not read by cheap preflight')
    c = compose_experiment(ROOT,['train.resume_mode=finetune',f'train.checkpoint={path}']).config
    with pytest.raises(ValueError,match='missing finetune interface'):
        check_resume_files(c,path)
    metadata = interface(c,[f'joint_{i}' for i in range(12)],{
        'link_names':['base'],'shape_count':1,'shape_order':'PhysX articulation material-property index'})
    (tmp_path/'policy_interface.json').write_text(json.dumps(metadata))
    with patch('torch.load',side_effect=AssertionError('must only load tensors during restore')):
        check_resume_files(c,path)
    metadata['schema_version'] = '1.0'
    (tmp_path/'policy_interface.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='schema 2.0'):
        check_resume_files(c,path)


def test_reset_critic_needs_saved_config(tmp_path):
    path = tmp_path/'model.pt'
    path.write_bytes(b'not read')
    (tmp_path/'policy_interface.json').write_text(json.dumps({'joint_names':[]}))
    c = compose_experiment(ROOT,['train.resume_mode=finetune',f'train.checkpoint={path}',
                                'train.finetune_reset_critic=true']).config
    with pytest.raises(ValueError,match='missing finetune configuration'):
        check_resume_files(c,path)
