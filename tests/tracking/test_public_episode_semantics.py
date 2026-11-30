import torch
from types import SimpleNamespace

from rl_infra.learning.initialization.sampling import (
    AdaptiveFrameSampler,
    episode_motion_horizon_steps,
    episode_similarity,
)
from rl_infra.learning.observation.assembler import (
    ObservationAssembler,
    reset_episode_histories,
)


def test_episode_score_uses_each_clip_available_horizon():
    starts = torch.tensor([0, 4, 0, 3])
    clips = torch.tensor([0, 0, 1, 1])
    frame_counts = torch.tensor([5, 4])
    periodic = torch.tensor([False, True])

    horizon = episode_motion_horizon_steps(
        starts,
        clips,
        frame_counts,
        periodic,
        max_steps=10,
        sample_dt=0.1,
        control_dt=0.2,
        terminate_at_motion_end=False,
    )
    assert horizon.tolist() == [2, 1, 10, 10]

    # A one-step early failure retains the rest of a two-step nonperiodic
    # horizon as zero, while periodic playback keeps the configured budget.
    score = episode_similarity(
        torch.tensor([1.0, 1.0]),
        torch.tensor([1, 1]),
        torch.tensor([1, 1]),
        max_steps=10,
        motion_steps=horizon[[0, 2]],
    )
    torch.testing.assert_close(score, torch.tensor([0.5, 0.1]))


def test_periodic_final_frame_has_one_full_cycle_when_motion_end_is_terminal():
    horizon = episode_motion_horizon_steps(
        torch.tensor([3]),
        torch.tensor([0]),
        torch.tensor([4]),
        torch.tensor([True]),
        max_steps=10,
        sample_dt=0.1,
        control_dt=0.2,
        terminate_at_motion_end=True,
    )
    assert horizon.tolist() == [2]


def test_motion_end_horizon_cannot_extend_a_nonperiodic_episode_budget():
    horizon = episode_motion_horizon_steps(
        torch.tensor([0]),
        torch.tensor([0]),
        torch.tensor([101]),
        torch.tensor([False]),
        max_steps=3,
        sample_dt=0.1,
        control_dt=0.05,
        terminate_at_motion_end=False,
    )
    score = episode_similarity(
        torch.tensor([1.0]),
        torch.tensor([1]),
        torch.tensor([1]),
        max_steps=3,
        motion_steps=horizon,
    )
    torch.testing.assert_close(score, torch.tensor([1 / 3]))


def test_adaptive_sampler_records_shared_episode_scores_and_restores_them():
    config = SimpleNamespace(
        start_mode="adaptive",
        initial_failure=0.2,
        bin_length=2,
        alpha=0.5,
        base_temperature=1.0,
        uniform_floor_weight=0.1,
    )
    sampler = AdaptiveFrameSampler([3, 2], 30.0, config, "cpu")
    score = sampler.record_episode(
        torch.tensor([0, 1, 4]),
        torch.tensor([1.0, 4.0, 2.0]),
        torch.tensor([5, 5, 5]),
        torch.tensor([5, 5, 5]),
        max_steps=5,
    )
    torch.testing.assert_close(score, torch.tensor([0.2, 0.8, 0.4]))
    torch.testing.assert_close(
        sampler.counts,
        torch.tensor([0.35, 0.2, 0.4]),
    )

    restored = AdaptiveFrameSampler([3, 2], 30.0, config, "cpu")
    restored.load_state_dict(sampler.state_dict())
    torch.testing.assert_close(restored.counts, sampler.counts)
    torch.testing.assert_close(restored.probabilities(), sampler.probabilities())


def test_episode_reset_clears_action_and_observation_history_for_selected_envs():
    config = SimpleNamespace(
        actor_terms=["last_action"],
        critic_terms=["last_action"],
        actor_history_terms=["last_action"],
        critic_history_terms=["last_action"],
        history_offsets=[-1, 0],
        history_length=2,
        history_order="oldest_first",
        history_layout="term_major",
        reset_fill="repeat_first",
        reference_time_offset_steps=0,
        future_reference_steps=0,
        future_reference_offsets=[],
        future_reference_terms=[],
        future_reference_boundary="clamp",
        normalization="none",
    )
    assembler = ObservationAssembler(config, {"last_action": 1}, 2, "cpu")
    action_history = torch.tensor([[8.0], [9.0]])

    def observe(values, step):
        fields = {"last_action": torch.tensor(values).reshape(2, 1)}
        return assembler.assemble({"actor": fields, "critic": fields}, step)

    observe([1.0, 10.0], 0)
    before_reset = observe([2.0, 20.0], 1)["actor"]
    torch.testing.assert_close(before_reset, torch.tensor([[1.0, 2.0], [10.0, 20.0]]))

    reset_episode_histories(torch.tensor([0]), assembler, action_history)
    after_reset = observe([3.0, 30.0], 2)["actor"]
    torch.testing.assert_close(after_reset, torch.tensor([[3.0, 3.0], [20.0, 30.0]]))
    torch.testing.assert_close(action_history, torch.tensor([[0.0], [9.0]]))
