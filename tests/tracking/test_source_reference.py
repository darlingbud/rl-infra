# Migrated from HoloMotion; see third_party/notices/supermimic.
"""Contracts for the separate paper-alignment experiment."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rl_infra.learning.algorithm.supermimic.buffer import ReplayBuffer
from rl_infra.learning.algorithm.supermimic.diagnostics import dynamics_diagnostics
from rl_infra.learning.algorithm.supermimic.learner import ReferenceLearner
from rl_infra.learning.network.reference_tracking import Critic, Policy, WorldModel
from rl_infra.environment.task.reference_tracking.mdp import MDP, flatten_state
from rl_infra.environment.task.reference_tracking.motion import MotionLib
from rl_infra.validation.evaluation.reference_tracking.scoring import (
    full_clip_scores,
)


class FixtureKinematics:
    joint_names = [f"joint_{i}" for i in range(29)]
    body_names = [f"body_{i}" for i in range(14)]
    tracked_idx = list(range(14))
    q_lo = torch.full((29,), -2.0)
    q_hi = torch.full((29,), 2.0)

    def forward(self, p, rotation, velocity, angular, q, qd):
        # Fourteen smooth link quantities exercise the reference loss without
        # requiring a simulator or privately hydrated robot meshes.
        count = 14
        local = q[..., :count, None] * torch.tensor([0.1, 0.02, 0.05])
        offset = (rotation[..., None, :, :] @ local.unsqueeze(-1)).squeeze(-1)
        positions = p[..., None, :] + offset
        body_rotation = rotation[..., None, :, :].expand(
            *q.shape[:-1], count, 3, 3
        )
        local_velocity = qd[..., :count, None] * torch.tensor(
            [0.1, 0.02, 0.05]
        )
        body_velocity = velocity[..., None, :] + (
            rotation[..., None, :, :] @ local_velocity.unsqueeze(-1)
        ).squeeze(-1)
        body_velocity = body_velocity + torch.cross(
            angular[..., None, :].expand_as(offset), offset, dim=-1
        )
        body_angular = angular[..., None, :].expand_as(positions)
        return positions, body_rotation, body_velocity, body_angular


def fixture_motion(frames=64):
    kin = FixtureKinematics()
    time = torch.arange(frames) * 0.02
    p = torch.stack((0.1 * time, time * 0, time * 0 + 0.8), -1)
    quat = torch.zeros(frames, 4)
    quat[:, 0] = 1.0
    q = 0.02 * torch.sin(time[:, None] + torch.arange(29)[None, :])
    motion = MotionLib.__new__(MotionLib)
    motion.device, motion.names = "cpu", ["fixture"]
    motion._initialize([p], [quat], [q], [frames], kin, "cpu")
    return kin, motion


def test_reset_bins_never_start_at_a_clip_terminal_frame():
    _, motion = fixture_motion(frames=51)
    assert motion.num_bins == 1
    assert torch.all(motion.bin_start < motion.clip_end[motion.bin_clip])
    assert motion.frame_bin[-1] == motion.frame_bin[-2]


def test_paper_observation_has_no_added_reference_orientation():
    kin, motion = fixture_motion()
    frame = torch.tensor([0, 1])
    state = motion.ref_state(frame)
    xi, previous = torch.zeros(2, 33), torch.zeros(2, 29)
    paper = MDP(kin, motion, torch.zeros(29))
    augmented = MDP(kin, motion, torch.zeros(29), reference_orientation=True)
    first = paper.obs(state, previous, xi, frame)
    second = augmented.obs(state, previous, xi, frame)
    assert first.shape == (2, 93)
    assert second.shape == (2, 99)
    torch.testing.assert_close(first, second[:, :93])
    motion.root_R[:] = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    torch.testing.assert_close(first, paper.obs(state, previous, xi, frame))
    assert not torch.equal(
        second[:, 93:], augmented.obs(state, previous, xi, frame)[:, 93:]
    )


def test_reference_architecture_and_zero_dynamics_initialization():
    policy = Policy(93, 730)
    assert policy.enc[0].in_features == 730
    assert [
        layer.out_features
        for layer in policy.enc
        if isinstance(layer, torch.nn.Linear)
    ] == [2048, 1024, 512, 256, 32]
    assert [
        layer.out_features
        for layer in policy.dec
        if isinstance(layer, torch.nn.Linear)
    ] == [2048, 1024, 512, 256, 29]
    critic = Critic(914)
    assert [
        layer.out_features
        for layer in critic.net
        if isinstance(layer, torch.nn.Linear)
    ] == [256, 128, 1]
    model = WorldModel()
    assert torch.count_nonzero(model.net[-1].weight) == 0
    assert torch.count_nonzero(model.net[-1].bias) == 0


def test_early_failure_keeps_the_unexecuted_tail_in_score_denominator():
    # Both clips have ten planned transitions. One fails after a single
    # perfect-reward transition, so its score is 0.1 rather than 1.0.
    scores = full_clip_scores(torch.tensor([0.1, 1.0]), torch.tensor([10, 10]))
    torch.testing.assert_close(scores, torch.tensor([0.1, 1.0]))
    with pytest.raises(ValueError, match="positive planned"):
        full_clip_scores(torch.tensor([0.1]), torch.tensor([0]))


def test_reference_fit_then_policy_update_keeps_physics_model_frozen():
    torch.manual_seed(4)
    kin, motion = fixture_motion()
    task = MDP(kin, motion, torch.zeros(29))
    replay = ReplayBuffer(16, 2, "cpu")
    for index in range(12):
        frame = torch.tensor([index, index + 1])
        state, next_state = (
            motion.ref_state(frame),
            motion.ref_state(frame + 1),
        )
        replay.add(
            dict(
                s=flatten_state(state),
                s1=flatten_state(next_state),
                a=torch.full((2, 29), 0.01),
                a_prev=torch.zeros(2, 29),
                xi=torch.zeros(2, 33),
                r=torch.ones(2) * 0.1,
                f=frame,
                ep_step=torch.full((2,), index),
                done=torch.zeros(2, dtype=torch.bool),
            )
        )
    args = SimpleNamespace(
        device="cpu",
        goal_frames=2,
        hist=3,
        horizon=2,
        lr=2e-4,
        compile=False,
        wm_window=2,
        wm_batch=2,
        pi_batch=2,
        gamma=0.99,
        lam=0.95,
        no_critic=False,
        critic_minibatches=2,
        critic_epochs=1,
    )
    learner = ReferenceLearner(args, motion, task, replay)
    learner.pi.obs_norm.update(torch.randn(16, 93) * 0.1)
    learner.pi.goal_norm.update(motion.goal(torch.arange(12), 2))
    loss, error = learner.wm_update()
    assert torch.isfinite(loss) and torch.isfinite(error)
    rng = torch.random.get_rng_state().clone()
    diagnostic = dynamics_diagnostics(
        learner, seed=17, batch_size=3, horizon=2
    )
    torch.testing.assert_close(
        torch.random.get_rng_state(), rng, rtol=0, atol=0
    )
    assert (
        diagnostic["available"] and not diagnostic["unseen_physical_holdout"]
    )
    assert diagnostic["steps"][-1]["joint_position_component_rmse_rad"] >= 0
    world_before = {
        name: value.detach().clone()
        for name, value in learner.wm.state_dict().items()
    }
    actor_before = learner.pi.dec[-1].weight.detach().clone()
    values = learner.policy_update()
    assert all(torch.isfinite(value) for value in values)
    assert values[3] > 0
    assert not torch.equal(actor_before, learner.pi.dec[-1].weight)
    for name, value in learner.wm.state_dict().items():
        torch.testing.assert_close(value, world_before[name], rtol=0, atol=0)


@pytest.mark.parametrize("no_critic", [False, True])
def test_imagination_microbatches_keep_noise_gradients_and_one_logical_update(
    no_critic,
):
    import copy

    torch.manual_seed(121)
    kin, motion = fixture_motion()
    task = MDP(kin, motion, torch.zeros(29))
    replay = ReplayBuffer(16, 2, "cpu")
    for index in range(12):
        frame = torch.tensor([index, index + 1])
        replay.add(
            dict(
                s=flatten_state(motion.ref_state(frame)),
                s1=flatten_state(motion.ref_state(frame + 1)),
                a=torch.full((2, 29), 0.01),
                a_prev=torch.zeros(2, 29),
                xi=torch.zeros(2, 33),
                r=torch.ones(2) * 0.1,
                f=frame,
                ep_step=torch.full((2,), index),
                done=torch.zeros(2, dtype=torch.bool),
            )
        )
    args = SimpleNamespace(
        device="cpu",
        goal_frames=2,
        hist=3,
        horizon=2,
        lr=2e-4,
        compile=False,
        wm_window=2,
        wm_batch=2,
        pi_batch=5,
        pi_microbatch=5,
        gamma=0.99,
        lam=0.95,
        no_critic=no_critic,
        critic_minibatches=2,
        critic_epochs=1,
    )
    full = ReferenceLearner(args, motion, task, replay)
    with torch.no_grad():
        full.wm.net[-1].weight.normal_(0, 0.001)
        full.wm.out_norm.var.fill_(0.01)
    # SGD makes this a direct independent check of the accumulated gradients.
    full.opt_pi = torch.optim.SGD(full.pi.parameters(), lr=0.01)
    full.opt_v = torch.optim.SGD(full.critic.parameters(), lr=0.01)
    split = copy.deepcopy(full)
    split.args.pi_microbatch = (
        2  # Uneven final chunk, not a batch-size change.
    )
    before_world = {k: v.clone() for k, v in split.wm.state_dict().items()}
    torch.manual_seed(345)
    expected = full.policy_update()
    rng = torch.random.get_rng_state()
    torch.manual_seed(345)
    actual = split.policy_update()
    assert torch.equal(torch.random.get_rng_state(), rng)
    for a, b in zip(expected, actual, strict=False):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-4)
    for left, right in zip(
        full.pi.parameters(), split.pi.parameters(), strict=False
    ):
        torch.testing.assert_close(left.grad, right.grad, atol=2e-6, rtol=2e-4)
        torch.testing.assert_close(left, right, atol=2e-7, rtol=2e-5)
    for key, value in full.critic.state_dict().items():
        torch.testing.assert_close(
            value, split.critic.state_dict()[key], atol=2e-6, rtol=2e-4
        )
    for key, value in before_world.items():
        assert torch.equal(split.wm.state_dict()[key], value)
    assert all(p.requires_grad for p in split.wm.parameters())
    assert all(p.requires_grad for p in split.critic.parameters())


@pytest.mark.parametrize("microbatch", [2, 8])
def test_source_actor_once_critic_twenty_optimizer_steps(microbatch, monkeypatch):
    from rl_infra.config.runtime import compose_experiment
    from rl_infra.learning.runtime.tracking.factory import make_learner

    kin, motion = fixture_motion()
    task = MDP(kin, motion, torch.zeros(29))
    cfg = compose_experiment(overrides=[
        'experiment=supermimic_g1_holomotion', 'machine.device=cpu',
        'execution.precision=fp32', 'execution.compile=false',
        'execution.policy_microbatch='+str(microbatch),
        'network.encoder_hidden=[16]', 'network.decoder_hidden=[16]',
        'network.world_hidden=[16]', 'network.critic_hidden=[16]',
        'train.num_envs=2', 'algorithm.replay.capacity_vector_steps=64',
        'algorithm.imagination.batch_size=8', 'algorithm.imagination.horizon=2',
    ]).config
    learner = make_learner(cfg, motion, task, device='cpu')
    for index in range(12):
        f = torch.tensor([index, index+1])
        learner.buffer.add(dict(s=flatten_state(motion.ref_state(f)),
            s1=flatten_state(motion.ref_state(f+1)), a=torch.zeros(2,29),
            a_prev=torch.zeros(2,29), xi=torch.zeros(2,33), r=torch.zeros(2),
            f=f, ep_step=torch.full((2,),index), done=torch.zeros(2,dtype=torch.bool)))
    counts = {'actor': 0, 'critic': 0}
    for name, optimizer in [('actor',learner.opt_pi), ('critic',learner.opt_v)]:
        original = optimizer.step
        def counted(*args, _name=name, _step=original, **kwargs):
            counts[_name] += 1
            return _step(*args, **kwargs)
        monkeypatch.setattr(optimizer, 'step', counted)
    values = learner.policy_update()
    assert all(torch.isfinite(value) for value in values)
    assert counts == {'actor': 1, 'critic': 20}


def test_4096_valid_starts_filter_reference_end_and_pad_episode_history():
    _, motion = fixture_motion()
    replay = ReplayBuffer(8, 2, 'cpu')
    for index in range(8):
        # One environment is too near reference end; the other resets at row 4.
        frame = torch.tensor([50+index, index % 4])
        replay.add(dict(s=flatten_state(motion.ref_state(frame)),
            s1=flatten_state(motion.ref_state(frame+1)), a=torch.zeros(2,29),
            a_prev=torch.zeros(2,29), xi=torch.zeros(2,33), r=torch.zeros(2),
            f=frame, ep_step=torch.tensor([index,index % 4]),
            done=torch.tensor([False,index % 4 == 3])))
    learner = ReferenceLearner.__new__(ReferenceLearner)
    learner.buffer, learner.motion, learner.Hh, learner.HZ = replay, motion, 10, 24
    start, history = learner.sample_valid_starts(4096)
    assert start['s'].shape == (4096,71)
    assert history['s'].shape == (4096,10,71)
    assert torch.all(start['f']+24 <= motion.clip_end[motion.clip_id[start['f']]])
    torch.testing.assert_close(history['f'][:,-1], start['f'])
    torch.testing.assert_close(history['f'][:,0], torch.zeros(4096,dtype=torch.long))
    assert torch.all(history['f'][:,1:] >= history['f'][:,:-1])
    replay.data['f'].fill_(60)
    with pytest.raises(ValueError, match='complete imagination horizon'):
        learner.sample_valid_starts(16)
