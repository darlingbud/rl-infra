"""Public randomization metrics are measured from applied transition values."""
import pytest
import torch

from rl_infra.learning.metrics.tracking import (
    RolloutMetrics,
    project_public_randomization_metrics,
    record_public_randomization_transition,
)


def test_public_randomization_projection_selects_and_names_available_measurements():
    measurements = {
        "mass_inertia": {
            "mass_scale": torch.tensor([[0.9, 1.1]]),
            "inertia_scale": torch.tensor([[0.8, 1.2]]),
        },
        "center_of_mass": {
            "offset_m": torch.tensor([[0.01, -0.02, 0.03]]),
        },
        "pd_gains": {
            "stiffness_scale": torch.tensor([[0.95, 1.05]]),
        },
        "material": {
            "static_friction": torch.tensor([[0.4, 0.6]]),
            "dynamic_friction": torch.tensor([[0.3, 0.5]]),
            "sliding_friction": torch.tensor([[0.45, 0.55]]),
        },
        "observation_noise": {
            "std": torch.tensor([[0.01, 0.02, 0.03, 0.04]]),
        },
        "planar_velocity_impulse": {
            "velocity_impulse_m_s": torch.tensor([0.25]),
            "velocity_event_wait_s": torch.tensor([0.5]),
        },
    }

    projected = project_public_randomization_metrics(
        {
            "mass_inertia", "center_of_mass", "material",
            "observation_noise", "planar_velocity_impulse",
        },
        measurements,
    )

    assert set(projected) == {
        "mass_scale", "inertia_scale",
        "center_of_mass_offset_x_m", "center_of_mass_offset_y_m",
        "center_of_mass_offset_z_m",
        "static_friction", "dynamic_friction", "sliding_friction",
        "actor_noise_std_torso_ang_vel_rad_s",
        "actor_noise_std_torso_gravity_unit_g",
        "actor_noise_std_joint_pos_rad",
        "actor_noise_std_joint_vel_rad_s",
        "velocity_impulse_m_s", "velocity_event_wait_s",
    }
    assert "stiffness_scale" not in projected
    assert "restitution" not in projected
    torch.testing.assert_close(
        projected["center_of_mass_offset_y_m"], torch.tensor([-0.02]))
    torch.testing.assert_close(
        projected["actor_noise_std_joint_pos_rad"], torch.tensor([0.03]))
    torch.testing.assert_close(
        projected["sliding_friction"], torch.tensor([[0.45, 0.55]]))


def test_public_randomization_projection_names_shared_disturbance_measurements():
    projected = project_public_randomization_metrics(
        {"foot_force", "base_torque"},
        {
            "foot_force": {
                "foot_force_magnitude_n": torch.tensor([[0.0, 12.0]]),
                "foot_force_event_wait_s": torch.tensor([0.4]),
                "foot_force_remaining_steps": torch.tensor([2]),
            },
            "base_torque": {
                "base_torque_magnitude_nm": torch.tensor([0.75]),
                "base_torque_event_wait_s": torch.tensor([0.6]),
                "base_torque_remaining_steps": torch.tensor([3]),
            },
            "planar_velocity_impulse": {
                "velocity_impulse_m_s": torch.tensor([0.5]),
            },
        },
    )

    assert set(projected) == {
        "foot_force_magnitude_n", "foot_force_event_wait_s",
        "foot_force_remaining_steps",
        "base_torque_magnitude_nm", "base_torque_event_wait_s",
        "base_torque_remaining_steps",
    }
    torch.testing.assert_close(
        projected["foot_force_magnitude_n"], torch.tensor([[0.0, 12.0]]))


def test_public_randomization_metrics_reduce_actual_values_and_omit_missing():
    metrics = RolloutMetrics()
    record_public_randomization_transition(metrics, {
        "mass_scale": torch.tensor([[0.8, 1.2], [1.0, 1.0]]),
        "base_com_offset_x_m": torch.tensor([-0.02, 0.04]),
        "static_friction": torch.tensor([[0.3, 0.7], [0.5, 0.9]]),
        "actor_noise_std/joint_pos_rad": torch.tensor([0.01, 0.01]),
    })

    result = metrics.drain()

    assert result["Randomization/mass_scale_mean"] == pytest.approx(1.0)
    assert result["Randomization/base_com_offset_x_m_mean"] == pytest.approx(0.01)
    assert result["Randomization/static_friction_mean"] == pytest.approx(0.6)
    assert result["Randomization/actor_noise_std/joint_pos_rad_mean"] == pytest.approx(0.01)
    assert "Randomization/restitution_mean" not in result


def test_transition_logger_writes_randomization_metrics_on_vector_steps(tmp_path):
    import json

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from rl_infra.learning.runtime.go2.logging import TransitionLogger
    from tests.support.go2 import config

    c = config(extra=[
        "machine.device=cpu",
        "train.num_envs=2",
    ]).config
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    logger = TransitionLogger(c, run_dir)
    logger.transition({
        "reward": torch.tensor([1.0, 2.0]),
        "ended": torch.tensor([False, False]),
        "public_metrics": {
            "randomization": {
                "mass_scale": torch.tensor([[0.9, 1.1], [1.0, 1.0]]),
                "foot_force_magnitude_n": torch.tensor([0.0, 25.0]),
            },
        },
    })
    values = logger.emit(1, 3, {}, 0.5)
    logger.close()

    row = json.loads((run_dir / "metrics.jsonl").read_text().splitlines()[0])
    events = EventAccumulator(str(run_dir / "tensorboard")).Reload()
    for name, expected in (
        ("Randomization/mass_scale_mean", 1.0),
        ("Randomization/foot_force_magnitude_n_mean", 12.5),
    ):
        assert values[name] == pytest.approx(expected)
        assert row[name] == pytest.approx(expected)
        event = events.Scalars(name)[0]
        assert event.value == pytest.approx(expected)
        assert event.step == 3


def test_run_logger_emits_only_supplied_randomization_measurements(tmp_path):
    import json
    from types import SimpleNamespace

    from rl_infra.learning.metrics.tracking import (
        record_public_randomization_transition,
    )
    from rl_infra.learning.runtime.go2.logging import RunLogger
    from tests.support.go2 import config

    c = config(extra=["machine.device=cpu"]).config
    logger = RunLogger(c, tmp_path)
    env = SimpleNamespace(metrics=RolloutMetrics())

    def record_rollout_metrics():
        record_public_randomization_transition(env.metrics, {
            "mass_scale": torch.tensor([0.9, 1.1]),
            "actor_noise_std_joint_pos_rad": None,
        })

    env.record_rollout_metrics = record_rollout_metrics
    learner = SimpleNamespace(
        actor_updates=0,
        critic_updates=0,
        world_updates=0,
        opt_a=SimpleNamespace(param_groups=[{"lr": 0.001}]),
        opt_v=SimpleNamespace(param_groups=[{"lr": 0.001}]),
        actor=SimpleNamespace(norm=SimpleNamespace(
            std=lambda: torch.ones(1), count=1, mean=torch.zeros(1))),
        critic=SimpleNamespace(norm=SimpleNamespace(
            std=lambda: torch.ones(1), count=1, mean=torch.zeros(1))),
        world=None,
        replay=None,
        task=SimpleNamespace(n=1),
    )
    observer = SimpleNamespace(
        max_actor_error=0.0,
        max_critic_error=0.0,
        max_reward_error=0.0,
        max_foot_position_error=0.0,
    )

    scalars = logger.emit(
        env, learner, observer, iteration=1, vector_steps=5, timing={})
    row = json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[0])

    assert scalars["Randomization/mass_scale_mean"] == pytest.approx(1.0)
    assert row["Randomization/mass_scale_mean"] == pytest.approx(1.0)
    assert "Randomization/actor_noise_std_joint_pos_rad_mean" not in scalars
