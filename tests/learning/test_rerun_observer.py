from types import SimpleNamespace as NS
from unittest.mock import Mock
import inspect

import numpy as np
import torch

from rl_infra.backends.isaaclab.rerun_observer import RerunTrainingObserver


def test_single_environment_default_and_sampled_transmission():
    assert inspect.signature(RerunTrainingObserver).parameters['count'].default == 1
    observer = RerunTrainingObserver.__new__(RerunTrainingObserver)
    observer.count, observer.every = 1, 5
    observer.rr = Mock()
    observer.body_ids = {'FL': [0,1]}
    observer.foot_ids = [1]
    observer.contact_ids = [0]
    observer.joint_names = ['joint']
    observer.link_names = ['base','FL_foot']
    observer.reference_chains = {'FL': np.zeros((2,2,3))}
    env = NS(common_step_counter=1,
        scene=NS(env_origins=torch.zeros(3,3)),
        robot=NS(data=NS(body_link_pos_w=torch.zeros(3,2,3),
                        body_link_quat_w=torch.tensor([1.,0.,0.,0.]).repeat(3,2,1))),
        frames=torch.zeros(3,dtype=torch.long),
        reference={'body_pos_w':torch.zeros(2,2,3),'contact_state':torch.ones(2,1)},
        reference_foot_ids=[1],raw=torch.zeros(3,1),reset_terminated=torch.zeros(3,dtype=torch.bool),
        project_config=NS(task=NS(foot_names=['FL_foot'])))
    observer.log(env)
    observer.rr.log.assert_not_called()
    env.common_step_counter = 5
    observer.log(env)
    assert observer.rr.log.call_count > 0
    assert all(call.args[0].startswith('env_0/') for call in observer.rr.log.call_args_list)
    observer.rr.set_time_sequence.assert_called_once_with('training_step',5)
