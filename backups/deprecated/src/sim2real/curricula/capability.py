# Archived: retired grouped/initialization DR contract.
"""State machine for capability-driven, independently grouped DR curricula."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from statistics import fmean
from typing import Any

_GROUPS = ("c1", "c2", "c3", "c4")


def passes_capability_thresholds(
    metrics: Mapping[str, float], passing: Mapping[str, Any]
) -> bool:
    """Single shared gate for DR and motion-difficulty curricula."""
    passed = (
        float(metrics["success_rate"]) >= float(passing["success_rate_min"])
    )
    if passing.get("tracking_error_max") is not None:
        passed = passed and float(metrics["tracking_error"]) <= float(passing["tracking_error_max"])
    # Preserve the established stepping behavior when its legacy amplitude
    # thresholds are present. Other tasks may opt into named episode-metric
    # bounds without changing the stepping configuration or decision path.
    if "foot_amplitude_mean_relative_error_max" in passing:
        passed = passed and (
            float(metrics["foot_amplitude_mean_relative_error"])
            <= float(passing["foot_amplitude_mean_relative_error_max"])
        )
    if "foot_amplitude_max_relative_error_max" in passing:
        passed = passed and (
            float(metrics["foot_amplitude_max_relative_error"])
            <= float(passing["foot_amplitude_max_relative_error_max"])
        )
    for name, minimum in passing.get("metric_min", {}).items():
        passed = passed and float(metrics[name]) >= float(minimum)
    for name, maximum in passing.get("metric_max", {}).items():
        passed = passed and float(metrics[name]) <= float(maximum)
    return passed


@dataclass(frozen=True)
class CurriculumEvent:
    kind: str
    iteration: int
    group: str | None
    levels: dict[str, float]
    details: dict[str, float]


class CapabilityCurriculum:
    """Upgrade one group only after a sustained capability pass."""

    def __init__(self, config: Mapping[str, Any], initial_levels: Mapping[str, float]) -> None:
        self.config = dict(config)
        self.enabled = bool(config["enabled"])
        self.levels = {key: float(initial_levels[key]) for key in _GROUPS}
        self.window_size = int(config["passing"]["window_iterations"])
        self._pass_window: deque[bool] = deque(maxlen=self.window_size)
        self._performance_window: deque[float] = deque(maxlen=self.window_size)
        self._phase = "steady"
        self._next_group_index = 0
        self._active_group: str | None = None
        self._upgrade_iteration: int | None = None
        self._baseline_performance: float | None = None
        self._immediate_values: list[float] = []
        self._pending_drop: float | None = None
        self._ready_to_upgrade = False
        self._ready_baseline_performance: float | None = None
        prerequisite = config.get("initialization_prerequisite", {})
        self._initialization_gate_passed = not bool(
            prerequisite.get("enabled", False)
        )
        self._initialization_radius = float(prerequisite.get("radius_start", 0.0))
        self._initialization_radius_max = float(prerequisite.get("radius_max", 0.0))
        self._initialization_radius_step = float(prerequisite.get("radius_step", 0.0))
        self._initialization_passing = dict(
            prerequisite.get("passing", config["passing"])
        )
        self._difficulty_ema = {
            group: {"drop": None, "recovery": None} for group in _GROUPS
        }
        self._measured_groups: set[str] = set()
        self._last_selected_group: str | None = None
        self._consecutive_selected = 0
        self._upgrades_since = {group: 0 for group in _GROUPS}
        self.history: list[dict[str, Any]] = []

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def requires_evaluation_only_rollout(self) -> bool:
        """Policy updates must pause while measuring immediate robustness."""
        return self._phase == "measure_immediate_drop"

    def group_log_state(self) -> dict[str, dict[str, float]]:
        """Return group-level curriculum telemetry without physical DR details."""
        result: dict[str, dict[str, float]] = {}
        fully_measured = all(group in self._measured_groups for group in _GROUPS)
        difficulty_scores: dict[str, float] = {}
        if fully_measured:
            drop_ranks = self._ranks(
                {
                    group: float(self._difficulty_ema[group]["drop"])
                    for group in _GROUPS
                }
            )
            recovery_ranks = self._ranks(
                {
                    group: float(self._difficulty_ema[group]["recovery"])
                    for group in _GROUPS
                }
            )
            cfg = self.config["scheduler"].get("difficulty", {})
            drop_weight = float(cfg.get("drop_weight", 0.5))
            recovery_weight = float(cfg.get("recovery_weight", 0.5))
            difficulty_scores = {
                group: drop_weight * drop_ranks[group]
                + recovery_weight * recovery_ranks[group]
                for group in _GROUPS
            }

        for group in _GROUPS:
            values = {
                "level": float(self.levels[group]),
                "measured": float(group in self._measured_groups),
                "initialization_gate_passed": float(
                    self._initialization_gate_passed
                ),
            }
            drop = self._difficulty_ema[group]["drop"]
            recovery = self._difficulty_ema[group]["recovery"]
            if drop is not None:
                values["performance_drop_ema"] = float(drop)
            if recovery is not None:
                values["recovery_iterations_ema"] = float(recovery)
            if group in difficulty_scores:
                values["difficulty_score"] = difficulty_scores[group]
            result[group] = values
        return result

    def initialization_log_state(self) -> dict[str, float]:
        maximum = max(self._initialization_radius_max, 1.0e-12)
        return {
            "radius_xy_m": self._initialization_radius,
            "level": min(1.0, self._initialization_radius / maximum),
            "gate_passed": float(self._initialization_gate_passed),
        }

    def _passes(self, metrics: Mapping[str, float]) -> bool:
        passing = (
            self.config["passing"]
            if self._initialization_gate_passed
            else self._initialization_passing
        )
        return passes_capability_thresholds(metrics, passing)

    def _performance(self, metrics: Mapping[str, float]) -> float:
        return float(metrics[self.config["performance_key"]])

    def _select_round_robin(self) -> str | None:
        for offset in range(len(_GROUPS)):
            index = (self._next_group_index + offset) % len(_GROUPS)
            group = _GROUPS[index]
            if self.levels[group] < 1.0:
                self._next_group_index = (index + 1) % len(_GROUPS)
                return group
        return None

    @staticmethod
    def _ranks(values: Mapping[str, float]) -> dict[str, float]:
        """Return stable normalized ascending ranks (lower means easier)."""
        ordered = sorted(values, key=lambda group: (values[group], _GROUPS.index(group)))
        denominator = max(len(ordered) - 1, 1)
        return {group: rank / denominator for rank, group in enumerate(ordered)}

    def _select_adaptive_easy_first(self) -> str | None:
        scheduler = self.config["scheduler"]
        candidates = [group for group in _GROUPS if self.levels[group] < 1.0]
        if not candidates:
            return None

        # Bootstrap produces one comparable D/T pair for every group before
        # adaptive selection begins.
        for group in scheduler["bootstrap_order"]:
            if group in candidates and group not in self._measured_groups:
                return group

        difficulty = scheduler["difficulty"]
        overdue = [
            group
            for group in candidates
            if self._upgrades_since[group]
            >= int(difficulty["coverage_window_upgrades"])
        ]
        if overdue:
            return max(overdue, key=lambda group: self._upgrades_since[group])

        allowed = list(candidates)
        if (
            self._last_selected_group in allowed
            and self._consecutive_selected
            >= int(difficulty["max_consecutive_same_group"])
            and len(allowed) > 1
        ):
            allowed.remove(self._last_selected_group)

        drop_ranks = self._ranks(
            {group: float(self._difficulty_ema[group]["drop"]) for group in allowed}
        )
        recovery_ranks = self._ranks(
            {
                group: float(self._difficulty_ema[group]["recovery"])
                for group in allowed
            }
        )
        drop_weight = float(difficulty["drop_weight"])
        recovery_weight = float(difficulty["recovery_weight"])
        return min(
            allowed,
            key=lambda group: (
                drop_weight * drop_ranks[group]
                + recovery_weight * recovery_ranks[group],
                _GROUPS.index(group),
            ),
        )

    def _select_group(self) -> str | None:
        if self.config["scheduler"]["strategy"] == "adaptive_easy_first":
            return self._select_adaptive_easy_first()
        return self._select_round_robin()

    def _record_selected(self, group: str) -> None:
        for candidate in _GROUPS:
            self._upgrades_since[candidate] += 1
        self._upgrades_since[group] = 0
        if group == self._last_selected_group:
            self._consecutive_selected += 1
        else:
            self._last_selected_group = group
            self._consecutive_selected = 1

    def _update_difficulty(self, group: str, drop: float, recovery: float) -> None:
        alpha = float(self.config["scheduler"].get("difficulty", {}).get("ema_alpha", 1.0))
        for key, value in (("drop", max(0.0, drop)), ("recovery", recovery)):
            previous = self._difficulty_ema[group][key]
            self._difficulty_ema[group][key] = (
                value if previous is None else (1.0 - alpha) * float(previous) + alpha * value
            )
        self._measured_groups.add(group)

    def observe(self, iteration: int, metrics: Mapping[str, float]) -> CurriculumEvent | None:
        """Consume one iteration summary and possibly emit a transition."""
        if not self.enabled:
            return None
        if self._phase == "completed":
            return None
        performance = self._performance(metrics)
        passed = self._passes(metrics)

        if self._phase == "measure_immediate_drop":
            self._immediate_values.append(performance)
            required = int(self.config["scheduler"]["immediate_eval_iterations"])
            if len(self._immediate_values) < required:
                return None
            immediate = fmean(self._immediate_values)
            baseline = float(self._baseline_performance)
            drop_fraction = (baseline - immediate) / max(abs(baseline), 1.0e-12)
            self._pending_drop = drop_fraction
            event = self._event(
                "immediate_drop_measured",
                iteration,
                {
                    "baseline_performance": baseline,
                    "immediate_performance": immediate,
                    "drop_fraction": drop_fraction,
                },
            )
            self._phase = "recovering"
            self._clear_windows()
            return event

        # A sustained recovery window already proves capability. On the next
        # still-passing iteration, upgrade directly instead of requiring a
        # second full window. A failed iteration revokes this fast path.
        if self._phase == "steady" and self._ready_to_upgrade:
            if passed:
                baseline = float(self._ready_baseline_performance)
                self._ready_to_upgrade = False
                self._ready_baseline_performance = None
                return self._upgrade_or_complete(iteration, baseline)
            self._ready_to_upgrade = False
            self._ready_baseline_performance = None
            self._clear_windows()

        self._pass_window.append(passed)
        self._performance_window.append(performance)
        sustained_pass = len(self._pass_window) == self.window_size and all(self._pass_window)
        if not sustained_pass:
            return None

        if self._phase == "steady" and not self._initialization_gate_passed:
            if self._initialization_radius < self._initialization_radius_max:
                previous_radius = self._initialization_radius
                self._initialization_radius = min(
                    self._initialization_radius_max,
                    previous_radius + self._initialization_radius_step,
                )
                self._clear_windows()
                return self._event(
                    "initialization_upgraded",
                    iteration,
                    {
                        "previous_radius_xy_m": previous_radius,
                        "new_radius_xy_m": self._initialization_radius,
                    },
                )
            self._initialization_gate_passed = True
            baseline = fmean(self._performance_window)
            self._ready_to_upgrade = True
            self._ready_baseline_performance = baseline
            self._clear_windows()
            return self._event(
                "initialization_prerequisite_passed",
                iteration,
                {"baseline_performance": baseline},
            )

        if self._phase == "recovering":
            recover_iterations = iteration - int(self._upgrade_iteration)
            recovered_baseline = fmean(self._performance_window)
            self._update_difficulty(
                str(self._active_group), float(self._pending_drop), float(recover_iterations)
            )
            event = self._event(
                "recovered", iteration, {"recover_iterations": float(recover_iterations)}
            )
            self._phase = "steady"
            self._active_group = None
            self._upgrade_iteration = None
            self._pending_drop = None
            self._ready_to_upgrade = True
            self._ready_baseline_performance = recovered_baseline
            self._clear_windows()
            return event

        return self._upgrade_or_complete(iteration, fmean(self._performance_window))

    def _upgrade_or_complete(
        self, iteration: int, baseline_performance: float
    ) -> CurriculumEvent:
        """Upgrade one selected group, or emit completion when all are full."""
        group = self._select_group()
        if group is None:
            self._phase = "completed"
            return self._event("complete", iteration, {})
        step = float(self.config["level_step"][group])
        previous_level = self.levels[group]
        self.levels[group] = min(1.0, previous_level + step)
        self._active_group = group
        self._record_selected(group)
        self._upgrade_iteration = iteration
        self._baseline_performance = float(baseline_performance)
        self._immediate_values.clear()
        self._phase = "measure_immediate_drop"
        self._clear_windows()
        return self._event(
            "upgraded",
            iteration,
            {"previous_level": previous_level, "new_level": self.levels[group]},
        )

    def _clear_windows(self) -> None:
        self._pass_window.clear()
        self._performance_window.clear()

    def _event(self, kind: str, iteration: int, details: dict[str, float]) -> CurriculumEvent:
        event = CurriculumEvent(kind, int(iteration), self._active_group, dict(self.levels), details)
        self.history.append(
            {
                "kind": event.kind,
                "iteration": event.iteration,
                "group": event.group,
                "levels": event.levels,
                "details": event.details,
            }
        )
        return event

    def state_dict(self) -> dict[str, Any]:
        """Serializable state for policy checkpoints."""
        return {
            "levels": dict(self.levels),
            "phase": self._phase,
            "next_group_index": self._next_group_index,
            "active_group": self._active_group,
            "upgrade_iteration": self._upgrade_iteration,
            "baseline_performance": self._baseline_performance,
            "immediate_values": list(self._immediate_values),
            "pending_drop": self._pending_drop,
            "ready_to_upgrade": self._ready_to_upgrade,
            "ready_baseline_performance": self._ready_baseline_performance,
            "initialization_gate_passed": self._initialization_gate_passed,
            "initialization_radius": self._initialization_radius,
            "difficulty_ema": self._difficulty_ema,
            "measured_groups": sorted(self._measured_groups),
            "last_selected_group": self._last_selected_group,
            "consecutive_selected": self._consecutive_selected,
            "upgrades_since": self._upgrades_since,
            "pass_window": list(self._pass_window),
            "performance_window": list(self._performance_window),
            "history": list(self.history),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.levels = {key: float(state["levels"][key]) for key in _GROUPS}
        self._phase = str(state["phase"])
        self._next_group_index = int(state["next_group_index"])
        self._active_group = state["active_group"]
        self._upgrade_iteration = state["upgrade_iteration"]
        self._baseline_performance = state["baseline_performance"]
        self._immediate_values = list(state["immediate_values"])
        self._pending_drop = state.get("pending_drop")
        self._ready_to_upgrade = bool(state.get("ready_to_upgrade", False))
        self._ready_baseline_performance = state.get("ready_baseline_performance")
        self._initialization_gate_passed = bool(
            state.get(
                "initialization_gate_passed",
                self._initialization_gate_passed,
            )
        )
        self._initialization_radius = float(
            state.get("initialization_radius", self._initialization_radius)
        )
        self._difficulty_ema = state.get(
            "difficulty_ema",
            {group: {"drop": None, "recovery": None} for group in _GROUPS},
        )
        self._measured_groups = set(state.get("measured_groups", []))
        self._last_selected_group = state.get("last_selected_group")
        self._consecutive_selected = int(state.get("consecutive_selected", 0))
        self._upgrades_since = dict(
            state.get("upgrades_since", {group: 0 for group in _GROUPS})
        )
        self._pass_window = deque(state["pass_window"], maxlen=self.window_size)
        self._performance_window = deque(state["performance_window"], maxlen=self.window_size)
        self.history = list(state["history"])
