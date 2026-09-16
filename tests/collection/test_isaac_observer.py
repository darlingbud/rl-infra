"""Callback ordering invariants without importing Isaac Lab."""
import csv
from types import SimpleNamespace as NS

import numpy as np
import torch

from sim2real.collection.isaaclab import IsaacCollector
from sim2real.collection.recorder import Recorder


def test_wrap_and_terminal_snapshot_before_reset(tmp_path):
    env = NS(num_envs=1, dr=object(), foot_contact=NS(body_names=['foot']),
             project_config=NS(randomization=NS(enabled=False),task=NS(foot_names=['foot'],episode_length_s=10.), robot=NS(stiffness=40., damping=1.)),
             rsi_start_frames=torch.tensor([0]),metric_steps=torch.tensor([1]),sample_dt=.02,period_s=.06,
             frames=torch.tensor([2]), frame_count=3, periodic=True, step_dt=.02,
             target=torch.zeros(1, 12), _metric_failed=torch.tensor([False]),
             _metric_timeout=torch.tensor([False]), _termination_reasons={'base':torch.tensor([False])})
    with Recorder(tmp_path/'run', {}) as recorder:
        observer = IsaacCollector(recorder, env)
        pose = np.zeros(12)
        observer.state = lambda _: dict(measured_q=pose.copy(), base_pos_w=np.zeros(3), foot_pos_w=np.zeros((1,3)))
        observer.reference = lambda _: dict(ref_q=np.zeros(12), ref_base_pos_w=np.zeros(3), ref_foot_pos_w=np.zeros((1,3)))
        observer.pre_action(env, torch.zeros(1, 2), torch.zeros(1, 12))
        observer.post_physics(env, torch.zeros(1), {'alive':torch.zeros(1)})
        assert observer.cycle == 0
        env.metric_steps[:] = 2
        env.frames[:] = 0
        pose[:] = .5  # Terminal pose must survive the next automatic reset.
        env._metric_failed[:] = True
        env._termination_reasons['base'][:] = True
        observer.pre_action(env, torch.zeros(1, 2), torch.zeros(1, 12))
        observer.post_physics(env, torch.zeros(1), {'alive':torch.zeros(1)})
        pose[:] = 0
        assert observer.episode == 1 and observer.cycle == 0
    with (tmp_path/'run/post_physics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]['frame'] == '2' and rows[1]['frame'] == '0'
    assert rows[1]['cycle'] == '1'
    assert rows[1]['reset_after_sample'] == 'True'
    assert float(rows[1]['measured_q_0']) == .5
