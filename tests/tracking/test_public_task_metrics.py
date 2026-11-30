"""Public task metric contract and actual TensorBoard/JSONL output."""
import json
from types import SimpleNamespace

import pytest
import torch

from rl_infra.learning.metrics.tracking import (
    PUBLIC_METRIC_DICTIONARY,
    RolloutMetrics,
    canonicalize_public_metrics,
    record_public_sampler_metrics,
    record_public_task_transition,
)
from rl_infra.learning.runtime.go2.logging import RunLogger, TransitionLogger
from tests.support.go2 import config


def test_public_task_metrics_use_completed_episode_denominators_and_omit_empty_means():
    metrics = RolloutMetrics()
    record_public_task_transition(
        metrics,
        reward=torch.tensor([1.0, 3.0]),
        reward_kind="zest",
        reward_terms={"joint_position": torch.tensor([0.2, 0.6])},
        tracking_errors={"mean_root_position_error_mm": torch.tensor([10.0, 30.0])},
        failure_reasons={"base_height": torch.tensor([True, False])},
        terminated=torch.tensor([True, False]),
        truncated=torch.tensor([False, True]),
        ended=torch.tensor([True, True]),
        episode_returns=torch.tensor([1.0, 3.0]),
        episode_lengths=torch.tensor([1, 2]),
        control_dt=0.02,
        rsi_scores=torch.tensor([0.25, 0.75]),
        rsi_ended=torch.tensor([True, True]),
    )

    result = metrics.drain()
    assert result["Reward/total_per_step"] == 2.0
    assert result["Reward/zest/joint_position"] == pytest.approx(0.4)
    assert result["Tracking/physical_tracking_v1/mean_root_position_error_mm"] == 20.0
    assert result["Termination/base_height_episode_fraction"] == 0.5
    assert result["Termination/failure_episode_fraction"] == 0.5
    assert result["Termination/truncation_episode_fraction"] == 0.5
    assert result["Episode/completed_count"] == 2
    assert result["Episode/return_mean"] == 2.0
    assert result["Episode/length_mean_steps"] == 1.5
    assert result["Episode/duration_mean_s"] == pytest.approx(0.03)
    assert result["Sampling/episode_similarity"] == 0.5

    record_public_task_transition(
        metrics,
        reward=torch.tensor([2.0]),
        reward_kind="zest",
        reward_terms={"joint_position": torch.tensor([0.4])},
        tracking_errors={"mean_root_position_error_mm": torch.tensor([15.0])},
        failure_reasons={"base_height": torch.tensor([False])},
        terminated=torch.tensor([False]),
        truncated=torch.tensor([False]),
        ended=torch.tensor([False]),
        episode_returns=torch.tensor([0.0]),
        episode_lengths=torch.tensor([0]),
        control_dt=0.02,
    )
    next_result = metrics.drain()
    assert next_result["Episode/completed_count"] == 0
    assert "Episode/return_mean" not in next_result
    assert "Episode/length_mean_steps" not in next_result
    assert "Episode/duration_mean_s" not in next_result
    assert "Sampling/episode_similarity" not in next_result


def test_legacy_episode_names_are_canonicalized_without_duplicate_tags():
    assert canonicalize_public_metrics({
        "Episode/return": 4.0,
        "Episode/length_mean": 20.0,
        "Episode/duration_s": 0.4,
        "Reward/mean": 2.0,
    }) == {
        "Episode/return_mean": 4.0,
        "Episode/length_mean_steps": 20.0,
        "Episode/duration_mean_s": 0.4,
        "Reward/total_per_step": 2.0,
    }


def test_public_metric_dictionary_covers_stable_cross_backend_families():
    assert {
        "Reward/total_per_step",
        "Reward/{kind}/{term}",
        "RewardPercent/{term}",
        "Tracking/physical_tracking_v1/{metric}",
        "Termination/{reason}_episode_fraction",
        "Episode/return_mean",
        "Episode/length_mean_steps",
        "Episode/duration_mean_s",
        "Sampling/episode_similarity",
        "Sampling/probability_bin_{index}",
        "Randomization/mass_scale_mean",
        "Randomization/inertia_scale_mean",
        "Randomization/actor_noise_std_{field}_mean",
        "Randomization/foot_force_magnitude_n_mean",
    } <= set(PUBLIC_METRIC_DICTIONARY)


def test_run_logger_writes_real_tensorboard_events_matching_jsonl(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter

    c = config(extra=["machine.device=cpu"]).config
    writer = SummaryWriter(str(tmp_path / "tensorboard"))
    logger = RunLogger(c, tmp_path, writer)
    env = SimpleNamespace(metrics=RolloutMetrics())
    sampler = SimpleNamespace(
        temperature=0.5,
        probabilities=lambda: torch.tensor([0.25, 0.75]),
    )
    env.record_rollout_metrics = lambda: record_public_sampler_metrics(env.metrics, sampler)
    record_public_task_transition(
        env.metrics,
        reward=torch.tensor([1.0, 3.0]),
        reward_kind="zest",
        reward_terms={"joint_position": torch.tensor([0.2, 0.6])},
        tracking_errors={"mean_root_position_error_mm": torch.tensor([10.0, 30.0])},
        failure_reasons={"base_height": torch.tensor([True, False])},
        terminated=torch.tensor([True, False]),
        truncated=torch.tensor([False, True]),
        ended=torch.tensor([True, True]),
        episode_returns=torch.tensor([1.0, 3.0]),
        episode_lengths=torch.tensor([1, 2]),
        control_dt=0.02,
        rsi_scores=torch.tensor([0.25, 0.75]),
        rsi_ended=torch.tensor([True, True]),
    )
    values = logger.emit(
        env, SimpleNamespace(
            actor_updates=0, critic_updates=0, world_updates=0,
            opt_a=SimpleNamespace(param_groups=[{"lr": 0.001}]),
            opt_v=SimpleNamespace(param_groups=[{"lr": 0.001}]),
            actor=SimpleNamespace(norm=SimpleNamespace(std=lambda: torch.ones(1), count=1, mean=torch.zeros(1))),
            critic=SimpleNamespace(norm=SimpleNamespace(std=lambda: torch.ones(1), count=1, mean=torch.zeros(1))),
            world=None, replay=None, task=SimpleNamespace(n=1),
        ),
        SimpleNamespace(
            max_actor_error=0.0, max_critic_error=0.0, max_reward_error=0.0,
            max_foot_position_error=0.0,
        ),
        iteration=1, vector_steps=2, timing={},
    )
    writer.close()

    event_accumulator = EventAccumulator(str(tmp_path / "tensorboard")).Reload()
    events = event_accumulator.Tags()["scalars"]
    row = json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[0])
    expected = {
        "Reward/total_per_step": 2.0,
        "Reward/zest/joint_position": 0.4,
        "Tracking/physical_tracking_v1/mean_root_position_error_mm": 20.0,
        "Termination/base_height_episode_fraction": 0.5,
        "Episode/return_mean": 2.0,
        "Episode/length_mean_steps": 1.5,
        "Episode/duration_mean_s": 0.03,
        "Sampling/episode_similarity": 0.5,
        "Sampling/probability_bin_0": 0.25,
        "Sampling/probability_bin_1": 0.75,
        "Train/real_vector_steps": 2,
        "Train/real_transitions": 8,
    }
    for tag, value in expected.items():
        assert tag in events
        assert event_accumulator.Scalars(tag)[0].value == pytest.approx(value)
        assert values[tag] == pytest.approx(value)
        assert row[tag] == pytest.approx(value)
        assert event_accumulator.Scalars(tag)[0].step == 2
    assert row["iteration"] == 1
    assert row["vector_steps"] == 2
    assert row["real_transitions"] == 8


def test_transition_logger_uses_the_same_public_reductions(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    c = config(extra=["machine.device=cpu", "train.num_envs=2"]).config
    run_dir = tmp_path / "warp"
    run_dir.mkdir()
    logger = TransitionLogger(c, run_dir)
    logger.transition({
        "reward": torch.tensor([1.0, 3.0]),
        "ended": torch.tensor([True, True]),
        "terminated": torch.tensor([True, False]),
        "truncated": torch.tensor([False, True]),
        "public_metrics": {
            "tracking_errors": {
                "mean_root_position_error_mm": torch.tensor([10.0, 30.0]),
            },
            "failure_reasons": {
                "base_height": torch.tensor([True, False]),
            },
            "rsi_scores": torch.tensor([0.25, 0.75]),
            "rsi_ended": torch.tensor([True, True]),
        },
    }, components={"joint_position": torch.tensor([0.2, 0.6])})
    values = logger.emit(1, 2, {}, 1.0)
    logger.close()

    events = EventAccumulator(str(run_dir / "tensorboard")).Reload()
    row = json.loads((run_dir / "metrics.jsonl").read_text().splitlines()[0])
    expected = {
        "Reward/total_per_step": 2.0,
        "Reward/zest/joint_position": 0.4,
        "Tracking/physical_tracking_v1/mean_root_position_error_mm": 20.0,
        "Termination/base_height_episode_fraction": 0.5,
        "Episode/completed_count": 2.0,
        "Episode/return_mean": 2.0,
        "Episode/length_mean_steps": 1.0,
        "Episode/duration_mean_s": 0.02,
        "Sampling/episode_similarity": 0.5,
        "Train/real_vector_steps": 2,
        "Train/real_transitions": 4,
    }
    for tag, value in expected.items():
        assert values[tag] == pytest.approx(value)
        assert row[tag] == pytest.approx(value)
        assert events.Scalars(tag)[0].value == pytest.approx(value)
        assert events.Scalars(tag)[0].step == 2
