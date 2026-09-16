# Archived: retired grouped/initialization DR contract.
from sim2real.curricula.gravity import GravityCurriculum


def config():
    return {"levels": [0.6, 0.7, 1.0], "window_iterations": 2,
            "foot_rms_max_m": 0.05, "worst_foot_error_max_m": 0.12,
            "failure_fraction_max": 0.2, "action_saturation_fraction_max": 0.15}


def good():
    return {"foot_rms_m": 0.04, "worst_foot_error_m": 0.1,
            "failure_fraction": 0.1, "action_saturation_fraction": 0.1}


def test_gravity_upgrades_only_after_consecutive_window():
    course = GravityCurriculum(config())
    assert course.level == 0.6
    assert not course.observe(good())
    assert course.observe(good())
    assert course.level == 0.7
    failed = good() | {"foot_rms_m": 0.06}
    assert not course.observe(failed)
    assert not course.observe(good())
    assert course.observe(good())
    assert course.level == 1.0 and course.complete


def test_gravity_state_round_trip():
    course = GravityCurriculum(config())
    course.observe(good())
    restored = GravityCurriculum(config())
    restored.load_state_dict(course.state_dict())
    assert restored.level == 0.6
    assert restored.observe(good())
