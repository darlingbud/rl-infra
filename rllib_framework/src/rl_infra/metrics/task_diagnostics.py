"""Batch sum/count reduction for task diagnostics before runner-level reporting.

The future Mimic EnvRunner boundary should provide TaskResult diagnostics,
per-episode end/duration records, and sampled trajectory/bucket indices here.
This module intentionally does not create an EnvRunner or claim simulator capture.
"""

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from numbers import Real

import torch

_TASK_METRIC_NAMESPACE = "mimic_task_metrics"


@dataclass(frozen=True)
class MetricSums:
    """Unnormalized metric totals; missing observations remain distinguishable."""

    sums: dict[str, torch.Tensor] = field(default_factory=dict)
    counts: dict[str, torch.Tensor] = field(default_factory=dict)

    def means(self) -> dict[str, torch.Tensor]:
        """Return observed means only; keys with no samples are omitted."""
        names = sorted(self.sums)
        if not names:
            return {}
        packed = (
            torch.stack(
                [
                    value.to(device=self.sums[names[0]].device, dtype=torch.float64)
                    for name in names
                    for value in (self.sums[name], self.counts[name])
                ]
            )
            .detach()
            .cpu()
            .tolist()
        )
        return {
            name: torch.tensor(total / count)
            for index, name in enumerate(names)
            for total, count in (packed[index * 2 : index * 2 + 2],)
            if count > 0
        }


def aggregate_task_metric_batch(
    transition_values: dict[str, torch.Tensor],
    valid_transitions: torch.Tensor,
    *,
    episode_durations_s: torch.Tensor | None = None,
    ended_episodes: torch.Tensor | None = None,
    end_reasons: dict[str, torch.Tensor] | None = None,
    sampling_categories: dict[str, tuple[torch.Tensor, int]] | None = None,
) -> MetricSums:
    """Reduce selected transition metrics together in one batch operation.

    `valid_transitions` must already exclude padding and reset boundaries while
    retaining a terminal transition. Callers must not combine episodes across a
    reset boundary before constructing this mask. Sampling category names such as
    `trajectory`, `bucket`, and `start_frame` produce normalized frequency metrics.
    """
    if valid_transitions.ndim == 0 or valid_transitions.dtype != torch.bool:
        raise ValueError("valid_transitions must be a boolean mask")
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, torch.Tensor] = {}
    names = list(transition_values)
    if names:
        values = [transition_values[name] for name in names]
        for name, value in zip(names, values, strict=True):
            if value.shape != valid_transitions.shape:
                raise ValueError(f"{name} must match the transition validity mask")
        device = values[0].device
        if any(value.device != device for value in values):
            raise ValueError("transition diagnostic tensors must share a device")
        batch = torch.stack(values, dim=0)
        valid = valid_transitions.to(device=device).reshape(
            (1,) + tuple(valid_transitions.shape)
        )
        metric_valid = valid.expand_as(batch) & torch.isfinite(batch)
        reduced_sums = batch.masked_fill(~metric_valid, 0).flatten(1).sum(-1)
        reduced_counts = metric_valid.flatten(1).sum(-1).to(dtype=torch.float64)
        for name, total, count in zip(
            names, reduced_sums.unbind(0), reduced_counts.unbind(0), strict=True
        ):
            sums[name] = total
            counts[name] = count

    if any(
        value is not None
        for value in (episode_durations_s, ended_episodes, end_reasons)
    ):
        if episode_durations_s is None or ended_episodes is None:
            raise ValueError(
                "episode durations and ended-episode mask must be provided together"
            )
        if (
            episode_durations_s.shape != ended_episodes.shape
            or ended_episodes.dtype != torch.bool
        ):
            raise ValueError("episode durations must match the ended-episode mask")
        ended = ended_episodes.to(device=episode_durations_s.device, dtype=torch.bool)
        denominator = ended.sum().to(dtype=torch.float64)
        sums["episode/duration_seconds"] = episode_durations_s.masked_fill(
            ~ended, 0
        ).sum()
        counts["episode/duration_seconds"] = denominator
        for reason, mask in (end_reasons or {}).items():
            if mask.shape != ended_episodes.shape or mask.dtype != torch.bool:
                raise ValueError(f"end reason {reason!r} must match ended episodes")
            ended_reason = mask.to(device=ended.device, dtype=torch.bool) & ended
            key = f"episode/end_reason/{reason}"
            sums[key] = ended_reason.sum().to(dtype=torch.float64)
            counts[key] = denominator

    for field_name, (indices, category_count) in (sampling_categories or {}).items():
        if (
            not field_name
            or isinstance(category_count, bool)
            or not isinstance(category_count, int)
            or category_count < 1
        ):
            raise ValueError("sampling categories need a name and positive size")
        if indices.ndim != 1:
            raise ValueError(
                f"sampling values for {field_name} must be one-dimensional"
            )
        if indices.dtype not in {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }:
            raise ValueError(f"sampling values for {field_name} must be integers")
        try:
            category_totals = torch.bincount(
                indices.to(dtype=torch.long), minlength=category_count
            )
        except RuntimeError as exc:
            raise ValueError(
                f"sampling values for {field_name} must be nonnegative"
            ) from exc
        if category_totals.numel() != category_count:
            raise ValueError(f"sampling values for {field_name} exceed category size")
        sample_count = torch.full_like(category_totals, indices.numel())
        for category in range(category_count):
            key = f"sampling/{field_name}/{category}_fraction"
            sums[key] = category_totals[category].to(dtype=torch.float64)
            counts[key] = sample_count[category].to(dtype=torch.float64)
    return MetricSums(sums, counts)


def merge_metric_sums(*batches: MetricSums) -> MetricSums:
    """Merge batch or runner totals by adding sums and their denominators."""
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, torch.Tensor] = {}
    for batch in batches:
        if set(batch.sums) != set(batch.counts):
            raise ValueError("metric sums and counts must have matching keys")
        for name, value in batch.sums.items():
            if name in sums:
                sums[name] = sums[name] + value.to(device=sums[name].device)
                counts[name] = counts[name] + batch.counts[name].to(
                    device=counts[name].device
                )
            else:
                sums[name] = value
                counts[name] = batch.counts[name]
    return MetricSums(sums, counts)


def log_metric_sums(
    metrics_logger,
    totals: MetricSums,
    *,
    source: str,
) -> None:
    """Send batched sums and counts through RLlib's public MetricsLogger API.

    Call once from the EnvRunner batch boundary. `source` keeps real, predicted and
    synthetic validation data in separate result paths. Synthetic metrics are for
    task-interface validation only and must not be interpreted as backend data.
    Scalar tensors are copied to CPU together after aggregation; no per-slot or
    per-transition value is materialized on host.
    """
    if source not in {"real", "predicted", "synthetic"}:
        raise ValueError("metric source must be 'real', 'predicted' or 'synthetic'")
    names = sorted(totals.sums)
    if not names:
        return
    if set(names) != set(totals.counts):
        raise ValueError("metric sums and counts must have matching keys")
    device = totals.sums[names[0]].device
    packed = torch.stack(
        [
            value.to(device=device, dtype=torch.float64)
            for name in names
            for value in (totals.sums[name], totals.counts[name])
        ]
    )
    packed_values = packed.detach().cpu().tolist()
    for index, name in enumerate(names):
        total, count = packed_values[index * 2 : index * 2 + 2]
        if count <= 0:
            continue
        metric_path = (_TASK_METRIC_NAMESPACE, source, *name.split("/"))
        metrics_logger.log_value((*metric_path, "sum"), float(total), reduce="sum")
        metrics_logger.log_value((*metric_path, "count"), float(count), reduce="sum")


def tensorboard_scalar_metrics(
    flattened_result: dict[str, object],
    patterns: list[str] | tuple[str, ...],
) -> dict[str, float]:
    """Filter flattened result scalars and derive weighted Mimic means.

    RLlib transports additive sums and counts in its train result so EnvRunner
    aggregation remains sample-weighted. TensorBoard receives the corresponding
    mean under the metric path without the transport suffix.
    """
    values = dict(flattened_result)
    prefix = f"/{_TASK_METRIC_NAMESPACE}/"
    for name, total in flattened_result.items():
        if prefix not in f"/{name}/" or not name.endswith("/sum"):
            continue
        count_name = f"{name[:-4]}/count"
        count = flattened_result.get(count_name)
        if isinstance(total, Real) and isinstance(count, Real) and count > 0:
            values[name[:-4]] = float(total) / float(count)

    selected = {}
    for name, value in values.items():
        if (
            _is_task_transport_metric(name)
            or not isinstance(value, Real)
            or not any(fnmatchcase(name, pattern) for pattern in patterns)
        ):
            continue
        selected[name] = float(value)
    return selected


def _is_task_transport_metric(name: str) -> bool:
    """Whether a path carries internal additive transport data."""
    return f"/{_TASK_METRIC_NAMESPACE}/" in f"/{name}/" and name.endswith(
        ("/sum", "/count")
    )
