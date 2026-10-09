"""Finetune restores level before sampling fresh physical randomization."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import numpy as np
import pytest
from rl_infra.config.runtime import compose_experiment
from rl_infra.learning.rsl import restore

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('load_course',[False,True])
def test_reset_only_when_loading_curriculum(load_course):
    c = compose_experiment(ROOT,['train.resume_mode=finetune','train.checkpoint=unused.pt',
        f'train.finetune_load_curriculum={str(load_course).lower()}',
        'randomization.capability.enabled=true']).config
    events = []
    course = Mock(load_state_dict=Mock(side_effect=lambda _:events.append('course')))
    runner = NS(device='cpu',capability_curriculum=course,alg=NS(policy=Mock()),
                env=NS(reset=Mock(side_effect=lambda:events.append('reset')),
                       unwrapped=NS(motion=NS(arrays={'joint_names':np.array(['current_joint'])}),
                                    robot=NS(body_names=['base','foot'],root_physx_view=NS(max_shapes=3)))))
    checkpoint = {'model_state_dict':{},'capability_curriculum_state_dict':{'format':'unified-dr-v1','level':3,'window':[]}}
    with patch('torch.load',return_value=checkpoint), \
         patch.object(Path,'read_text',return_value='{"joint_names": []}'), \
         patch('rl_infra.policy.tensor.validate_interface') as validate:
        assert restore(runner,c,'unused.pt','unused-contract') == 0
    assert validate.call_args.args[2] == ['current_joint']
    assert validate.call_args.kwargs['topology']['link_names'] == ['base','foot']
    assert validate.call_args.kwargs['topology']['shape_count'] == 3
    assert events == (['course','reset'] if load_course else [])


def test_missing_curriculum_rejected_before_loading_weights():
    c = compose_experiment(ROOT,['train.resume_mode=finetune','train.checkpoint=unused.pt',
                                'train.finetune_load_curriculum=true',
                                'randomization.capability.enabled=true']).config
    runner = NS(device='cpu',capability_curriculum=Mock(),alg=NS(policy=Mock()),env=Mock())
    with patch('torch.load',return_value={'model_state_dict':{}}):
        with pytest.raises(ValueError,match='no curriculum'):
            restore(runner,c,'unused.pt','unused-contract')
    runner.alg.policy.load_state_dict.assert_not_called()
    runner.env.reset.assert_not_called()
