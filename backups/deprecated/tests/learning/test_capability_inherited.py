# Archived: retired grouped/initialization DR contract.
from copy import deepcopy

from sim2real.curricula.capability import CapabilityCurriculum, passes_capability_thresholds


def test_disabled_joint_gate_keeps_success_and_foot_gates():
    passing = {"success_rate_min": 0.95, "tracking_error_max": None,
               "metric_max": {"foot_position_rms_m": 0.02}}
    values = {"success_rate": 0.99, "foot_position_rms_m": 0.019}
    assert passes_capability_thresholds(values, passing)
    assert passes_capability_thresholds(dict(values, tracking_error=100.0), passing)
    assert not passes_capability_thresholds(dict(values, success_rate=0.94), passing)
    assert not passes_capability_thresholds(dict(values, foot_position_rms_m=0.021), passing)


def config():
    return {
        "enabled": True,
        "level_step": {"c1": 0.05, "c2": 0.05, "c3": 0.05, "c4": 0.05},
        "passing": {
            "success_rate_min": 0.95,
            "tracking_error_max": 0.1,
            "foot_amplitude_mean_relative_error_max": 0.10,
            "foot_amplitude_max_relative_error_max": 0.15,
            "window_iterations": 3,
        },
        "performance_key": "mean_reward",
        "scheduler": {
            "strategy": "round_robin",
            "one_group_per_upgrade": True,
            "immediate_eval_iterations": 1,
        },
    }


def metrics(reward=100.0, passed=True):
    return {
        "success_rate": 0.99 if passed else 0.5,
        "tracking_error": 0.05 if passed else 0.2,
        "foot_amplitude_mean_relative_error": 0.05 if passed else 0.5,
        "foot_amplitude_max_relative_error": 0.10 if passed else 0.6,
        "mean_reward": reward,
    }


def test_upgrade_drop_recover_and_state_round_trip():
    levels = {"c1": 0.0, "c2": 0.0, "c3": 0.0, "c4": 0.0}
    curriculum = CapabilityCurriculum(config(), levels)
    assert curriculum.observe(0, metrics()) is None
    assert curriculum.observe(1, metrics()) is None
    event = curriculum.observe(2, metrics())
    assert event.kind == "upgraded"
    assert event.group == "c1"
    assert event.levels["c1"] == 0.05
    assert curriculum.requires_evaluation_only_rollout

    event = curriculum.observe(3, metrics(reward=80.0, passed=False))
    assert event.kind == "immediate_drop_measured"
    assert abs(event.details["drop_fraction"] - 0.2) < 1.0e-9

    assert curriculum.observe(4, metrics()) is None
    saved = deepcopy(curriculum.state_dict())
    restored = CapabilityCurriculum(config(), levels)
    restored.load_state_dict(saved)
    assert restored.state_dict() == saved
    assert restored.observe(5, metrics()) is None
    event = restored.observe(6, metrics())
    assert event.kind == "recovered"
    assert event.details["recover_iterations"] == 4.0


def test_excessive_single_foot_amplitude_error_does_not_pass():
    curriculum = CapabilityCurriculum(config(), {key: 0.0 for key in ("c1", "c2", "c3", "c4")})
    values = metrics()
    values["foot_amplitude_max_relative_error"] = 0.2
    for iteration in range(3):
        assert curriculum.observe(iteration, values) is None
    assert curriculum.levels["c1"] == 0.0


def test_initialization_prerequisite_passes_before_first_dr_upgrade():
    cfg = config()
    cfg["initialization_prerequisite"] = {
        "enabled": True,
        "radius_start": 0.0,
        "radius_step": 0.01,
        "radius_max": 0.02,
    }
    curriculum = CapabilityCurriculum(
        cfg, {key: 0.0 for key in ("c1", "c2", "c3", "c4")}
    )
    assert curriculum.observe(0, metrics()) is None
    assert curriculum.observe(1, metrics()) is None
    event = curriculum.observe(2, metrics())
    assert event.kind == "initialization_upgraded"
    assert event.details["new_radius_xy_m"] == 0.01
    for iteration in range(3, 5):
        assert curriculum.observe(iteration, metrics()) is None
    event = curriculum.observe(5, metrics())
    assert event.kind == "initialization_upgraded"
    assert event.details["new_radius_xy_m"] == 0.02
    for iteration in range(6, 8):
        assert curriculum.observe(iteration, metrics()) is None
    event = curriculum.observe(8, metrics())
    assert event.kind == "initialization_prerequisite_passed"
    assert event.group is None
    assert all(level == 0.0 for level in event.levels.values())
    assert curriculum.group_log_state()["c1"]["initialization_gate_passed"] == 1.0

    event = curriculum.observe(9, metrics())
    assert event.kind == "upgraded"
    assert event.group == "c1"
    assert event.levels["c1"] == 0.05


def test_task_specific_metric_bounds_do_not_change_legacy_gate():
    cfg = config()
    cfg["passing"].pop("foot_amplitude_mean_relative_error_max")
    cfg["passing"].pop("foot_amplitude_max_relative_error_max")
    cfg["passing"]["metric_min"] = {
        "front_foot_position": 5.20,
        "foot_slip": -0.05,
    }
    curriculum = CapabilityCurriculum(
        cfg, {key: 0.0 for key in ("c1", "c2", "c3", "c4")}
    )
    values = metrics()
    values.update({"front_foot_position": 5.19, "foot_slip": -0.02})
    for iteration in range(3):
        assert curriculum.observe(iteration, values) is None
    assert curriculum.levels["c1"] == 0.0

    values["front_foot_position"] = 5.30
    values["foot_slip"] = -0.051
    for iteration in range(3, 6):
        assert curriculum.observe(iteration, values) is None
    assert curriculum.levels["c1"] == 0.0

    values["foot_slip"] = -0.04
    for iteration in range(6, 8):
        assert curriculum.observe(iteration, values) is None
    event = curriculum.observe(8, values)
    assert event.kind == "upgraded"


def test_every_pass_condition_and_consecutive_window_are_enforced():
    failing_overrides = (
        {"success_rate": 0.949},
        {"tracking_error": 0.101},
        {"foot_amplitude_mean_relative_error": 0.101},
        {"foot_amplitude_max_relative_error": 0.151},
    )
    for override in failing_overrides:
        curriculum = CapabilityCurriculum(
            config(), {key: 0.0 for key in ("c1", "c2", "c3", "c4")}
        )
        values = metrics()
        values.update(override)
        for iteration in range(3):
            assert curriculum.observe(iteration, values) is None
        assert curriculum.levels["c1"] == 0.0

    # A failure clears the sustained-pass sequence; only the final three
    # consecutive passing iterations may trigger the upgrade.
    curriculum = CapabilityCurriculum(
        config(), {key: 0.0 for key in ("c1", "c2", "c3", "c4")}
    )
    assert curriculum.observe(0, metrics()) is None
    assert curriculum.observe(1, metrics()) is None
    assert curriculum.observe(2, metrics(passed=False)) is None
    assert curriculum.observe(3, metrics()) is None
    assert curriculum.observe(4, metrics()) is None
    event = curriculum.observe(5, metrics())
    assert event.kind == "upgraded"


def test_three_immediate_evaluations_are_averaged_before_difficulty_measurement():
    cfg = config()
    cfg["passing"]["window_iterations"] = 1
    cfg["scheduler"]["immediate_eval_iterations"] = 3
    curriculum = CapabilityCurriculum(
        cfg, {key: 0.0 for key in ("c1", "c2", "c3", "c4")}
    )
    event = curriculum.observe(10, metrics(reward=100.0))
    assert event.kind == "upgraded"
    assert curriculum.observe(10, metrics(reward=90.0)) is None
    assert curriculum.observe(10, metrics(reward=80.0)) is None
    event = curriculum.observe(10, metrics(reward=70.0))
    assert event.kind == "immediate_drop_measured"
    assert abs(event.details["immediate_performance"] - 80.0) < 1.0e-12
    assert abs(event.details["drop_fraction"] - 0.20) < 1.0e-12


def test_adaptive_scheduler_bootstraps_then_selects_easiest_group():
    cfg = config()
    cfg["passing"]["window_iterations"] = 1
    cfg["scheduler"] = {
        "strategy": "adaptive_easy_first",
        "one_group_per_upgrade": True,
        "bootstrap_order": ["c1", "c2", "c3", "c4"],
        "immediate_eval_iterations": 1,
        "difficulty": {
            "drop_weight": 0.5,
            "recovery_weight": 0.5,
            "ema_alpha": 0.3,
            "max_consecutive_same_group": 2,
            "coverage_window_upgrades": 8,
        },
    }
    curriculum = CapabilityCurriculum(cfg, {group: 0.0 for group in ("c1", "c2", "c3", "c4")})
    iteration = 0
    for expected_group, drop, failed_recovery_iterations in (
        ("c1", 0.05, 0),
        ("c2", 0.10, 1),
        ("c3", 0.30, 3),
        ("c4", 0.20, 2),
    ):
        event = curriculum.observe(iteration, metrics(reward=100.0))
        assert event.kind == "upgraded" and event.group == expected_group
        iteration += 1
        event = curriculum.observe(iteration, metrics(reward=100.0 * (1.0 - drop)))
        assert event.kind == "immediate_drop_measured"
        for _ in range(failed_recovery_iterations):
            iteration += 1
            assert curriculum.observe(iteration, metrics(passed=False)) is None
        iteration += 1
        event = curriculum.observe(iteration, metrics(reward=100.0))
        assert event.kind == "recovered"
        iteration += 1

    event = curriculum.observe(iteration, metrics(reward=100.0))
    assert event.kind == "upgraded"
    assert event.group == "c1"
    logs = curriculum.group_log_state()
    assert set(logs) == {"c1", "c2", "c3", "c4"}
    assert logs["c1"]["measured"] == 1.0
    assert logs["c1"]["difficulty_score"] < logs["c3"]["difficulty_score"]

    # Finish two consecutive easy C1 upgrades. The anti-starvation rule must
    # force the next choice away from C1 even though it remains easiest.
    for expected_next in ("c1", "not_c1"):
        iteration += 1
        event = curriculum.observe(iteration, metrics(reward=95.0))
        assert event.kind == "immediate_drop_measured"
        iteration += 1
        event = curriculum.observe(iteration, metrics(reward=100.0))
        assert event.kind == "recovered"
        iteration += 1
        event = curriculum.observe(iteration, metrics(reward=100.0))
        assert event.kind == "upgraded"
        if expected_next == "c1":
            assert event.group == "c1"
        else:
            assert event.group != "c1"
