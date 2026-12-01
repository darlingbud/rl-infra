"""Batch aggregation and RLlib reporting contracts for Mimic diagnostics."""

import pytest
import ray
import torch
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger
from ray.tune.utils import flatten_dict
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from rl_infra.metrics.mimic_tracking import valid_transition_mask
from rl_infra.metrics.task_diagnostics import (
    aggregate_task_metric_batch,
    log_metric_sums,
    merge_metric_sums,
    tensorboard_scalar_metrics,
)


def test_transition_diagnostics_merge_valid_terminal_samples_across_batch_sizes():
    first = aggregate_task_metric_batch(
        {"tracking/total/completion": torch.tensor([1.0, 3.0, 100.0, 100.0])},
        valid_transition_mask(torch.tensor([False, True, False, False])),
    )
    second = aggregate_task_metric_batch(
        {"tracking/total/completion": torch.tensor([5.0, 7.0])},
        valid_transition_mask(torch.tensor([False, False])),
    )

    merged = merge_metric_sums(first, second)

    assert merged.means()["tracking/total/completion"].item() == 4.0
    assert merged.sums["tracking/total/completion"].item() == 16.0
    assert merged.counts["tracking/total/completion"].item() == 4.0


def test_transition_diagnostics_omit_metrics_without_any_valid_sample():
    empty = aggregate_task_metric_batch(
        {"tracking/total/completion": torch.tensor([8.0, 9.0])},
        torch.tensor([False, False]),
    )
    metrics_logger = MetricsLogger()

    assert empty.means() == {}
    log_metric_sums(metrics_logger, empty, source="real")
    assert metrics_logger.reduce(compile=True) == {}


def test_nonfinite_optional_error_is_excluded_only_from_its_own_metric_count():
    totals = aggregate_task_metric_batch(
        {
            "task/failure_free": torch.tensor([1.0, 1.0]),
            "tracking_error/joint_velocity_rmse_rad_s": torch.tensor(
                [float("nan"), 4.0]
            ),
        },
        torch.tensor([True, True]),
    )

    assert totals.means()["task/failure_free"].item() == 1.0
    assert totals.means()["tracking_error/joint_velocity_rmse_rad_s"].item() == 4.0
    assert totals.counts["task/failure_free"].item() == 2.0
    assert totals.counts["tracking_error/joint_velocity_rmse_rad_s"].item() == 1.0


def test_reset_episodes_use_independent_terminal_masks_before_batch_reduction():
    first_episode = valid_transition_mask(torch.tensor([False, True]))
    second_episode = valid_transition_mask(torch.tensor([False, False]))
    valid = torch.cat((first_episode, second_episode))

    totals = aggregate_task_metric_batch(
        {"task/failure_free": torch.tensor([1.0, 0.0, 1.0, 1.0])},
        valid,
    )

    assert totals.means()["task/failure_free"].item() == 0.75


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_gpu_transition_metrics_reduce_as_tensors_before_host_reporting():
    values = torch.tensor([2.0, 4.0, 100.0], device="cuda")
    valid = torch.tensor([True, True, False], device="cuda")

    totals = aggregate_task_metric_batch({"reward/total": values}, valid)
    metrics_logger = MetricsLogger()
    log_metric_sums(metrics_logger, totals, source="real")
    result = metrics_logger.reduce(compile=True)

    assert totals.sums["reward/total"].device.type == "cuda"
    assert totals.means()["reward/total"].item() == 3.0
    assert result["mimic_task_metrics"]["real"]["reward"]["total"] == {
        "sum": 6.0,
        "count": 2.0,
    }


def test_episode_duration_and_overlapping_reasons_use_all_ended_episodes_as_denominator():
    metrics = aggregate_task_metric_batch(
        {},
        torch.zeros(0, dtype=torch.bool),
        episode_durations_s=torch.tensor([0.04, 0.08, 0.0]),
        ended_episodes=torch.tensor([True, True, False]),
        end_reasons={
            "base_height": torch.tensor([True, True, False]),
            "reference_complete": torch.tensor([False, True, False]),
        },
    )

    means = metrics.means()

    assert means["episode/duration_seconds"].item() == pytest.approx(0.06)
    assert means["episode/end_reason/base_height"].item() == 1.0
    assert means["episode/end_reason/reference_complete"].item() == 0.5
    assert (
        means["episode/end_reason/base_height"].item()
        + means["episode/end_reason/reference_complete"].item()
        > 1.0
    )


def test_sampling_statistics_report_merged_trajectory_and_bucket_frequencies():
    first = aggregate_task_metric_batch(
        {},
        torch.zeros(0, dtype=torch.bool),
        sampling_categories={
            "trajectory": (torch.tensor([0, 0, 1]), 2),
            "bucket": (torch.tensor([1, 2, 2]), 4),
            "start_frame": (torch.tensor([0, 1, 1]), 2),
        },
    )
    second = aggregate_task_metric_batch(
        {},
        torch.zeros(0, dtype=torch.bool),
        sampling_categories={
            "trajectory": (torch.tensor([1]), 2),
            "bucket": (torch.tensor([3]), 4),
            "start_frame": (torch.tensor([1]), 2),
        },
    )

    means = merge_metric_sums(first, second).means()

    assert means["sampling/trajectory/0_fraction"].item() == pytest.approx(0.5)
    assert means["sampling/trajectory/1_fraction"].item() == pytest.approx(0.5)
    assert means["sampling/bucket/1_fraction"].item() == pytest.approx(0.25)
    assert means["sampling/bucket/2_fraction"].item() == pytest.approx(0.5)
    assert means["sampling/bucket/3_fraction"].item() == pytest.approx(0.25)
    assert means["sampling/bucket/0_fraction"].item() == 0.0
    assert means["sampling/start_frame/0_fraction"].item() == pytest.approx(0.25)
    assert means["sampling/start_frame/1_fraction"].item() == pytest.approx(0.75)


def test_rllib_metrics_logger_and_tensorboard_receive_merged_diagnostics(tmp_path):
    first = aggregate_task_metric_batch(
        {"tracking/total/completion": torch.tensor([1.0, 3.0])},
        torch.tensor([True, True]),
    )
    second = aggregate_task_metric_batch(
        {"tracking/total/completion": torch.tensor([5.0])},
        torch.tensor([True]),
    )
    metrics_logger = MetricsLogger()

    log_metric_sums(metrics_logger, merge_metric_sums(first, second), source="real")
    predicted = aggregate_task_metric_batch(
        {"tracking/total/completion": torch.tensor([100.0])},
        torch.tensor([True]),
    )
    log_metric_sums(metrics_logger, predicted, source="predicted")

    train_result = flatten_dict(
        {"env_runners": metrics_logger.reduce(compile=True)}, delimiter="/"
    )
    assert (
        train_result[
            "env_runners/mimic_task_metrics/real/tracking/total/completion/sum"
        ]
        == 9.0
    )
    assert (
        train_result[
            "env_runners/mimic_task_metrics/real/tracking/total/completion/count"
        ]
        == 3.0
    )
    assert (
        train_result[
            "env_runners/mimic_task_metrics/predicted/tracking/total/completion/sum"
        ]
        == 100.0
    )
    selected = tensorboard_scalar_metrics(
        train_result, ["env_runners/mimic_task_metrics/real/*"]
    )
    assert selected == {
        "env_runners/mimic_task_metrics/real/tracking/total/completion": 3.0
    }
    writer = SummaryWriter(log_dir=str(tmp_path))
    try:
        for name, value in selected.items():
            writer.add_scalar(name, value, global_step=7)
        writer.flush()
    finally:
        writer.close()

    events = EventAccumulator(str(tmp_path))
    events.Reload()
    assert (
        events.Scalars("env_runners/mimic_task_metrics/real/tracking/total/completion")[
            0
        ].value
        == 3.0
    )


def test_rllib_root_logger_adds_runner_sums_and_counts_before_mean():
    runner_totals = []
    for values, valid in (
        (torch.tensor([2.0, 4.0]), torch.tensor([True, True])),
        (torch.tensor([8.0]), torch.tensor([True])),
    ):
        logger = MetricsLogger()
        totals = aggregate_task_metric_batch(
            {"tracking/total/completion": values}, valid
        )
        log_metric_sums(logger, totals, source="real")
        runner_totals.append(logger.reduce())

    root_logger = MetricsLogger(root=True)
    root_logger.aggregate(runner_totals)
    root_result = root_logger.reduce(compile=True)
    metric = root_result["mimic_task_metrics"]["real"]["tracking"]["total"][
        "completion"
    ]

    assert metric == {"sum": 14.0, "count": 3.0}


def test_rllib_train_result_contains_env_runner_sum_count_metrics():
    def report_sample_metrics(*, metrics_logger, **kwargs):
        batch = aggregate_task_metric_batch(
            {"tracking/total/completion": torch.tensor([2.0, 4.0])},
            torch.tensor([True, True]),
        )
        log_metric_sums(metrics_logger, batch, source="real")

    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    algorithm = None
    try:
        config = (
            PPOConfig()
            .api_stack(
                enable_rl_module_and_learner=True,
                enable_env_runner_and_connector_v2=True,
            )
            .environment("CartPole-v1")
            .env_runners(num_env_runners=0, rollout_fragment_length=8)
            .learners(num_learners=0, num_gpus_per_learner=0)
            .training(train_batch_size_per_learner=8, minibatch_size=8, num_epochs=1)
            .callbacks(on_sample_end=report_sample_metrics)
        )
        algorithm = config.build_algo()

        result = algorithm.train()

        metric = result["env_runners"]["mimic_task_metrics"]["real"]["tracking"][
            "total"
        ]["completion"]
        assert metric == {"sum": 6.0, "count": 2.0}
    finally:
        if algorithm is not None:
            algorithm.stop()
        if owns_ray and ray.is_initialized():
            ray.shutdown()


def test_logger_reduction_clears_previous_interval_totals():
    logger = MetricsLogger()
    for value in (2.0, 8.0):
        totals = aggregate_task_metric_batch(
            {"quality": torch.tensor([value])}, torch.tensor([True])
        )
        log_metric_sums(logger, totals, source="real")
        result = logger.reduce(compile=True)
        assert result["mimic_task_metrics"]["real"]["quality"]["sum"] == value
