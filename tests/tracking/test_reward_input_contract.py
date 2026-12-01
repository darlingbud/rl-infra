from omegaconf import OmegaConf
import pytest

from rl_infra.config.experiment import compose_experiment
from rl_infra.learning.runtime.composition import (
    BackendRegistration,
    CompositionRegistry,
    LearningRouteRegistration,
    TaskRegistration,
    preflight_training,
)


@pytest.mark.parametrize(
    "recipe",
    ["ppo_go2_shared_warp", "supermimic_go2_control_transition"],
)
def test_public_reward_config_declares_physical_input_semantics(recipe):
    config = compose_experiment(
        overrides=[f"experiment={recipe}"]
    ).config

    inputs = OmegaConf.to_container(
        config.reward.zest.input_contract, resolve=True
    )
    assert inputs["version"] == "go2_reference_tracking_v1"
    assert inputs["joint_torque"]["nominal_pd_demand"] == {
        "semantic": "nominal_pd_demand",
        "unit": "N*m",
        "frame": "policy_joint",
        "source": "backend_pd_controller_or_shared_reward_transition",
        "sample_time": "post_control_step",
        "validity": "after_first_control_step",
    }


def test_training_preflight_rejects_missing_real_reward_input():
    experiment = compose_experiment(overrides=["experiment=ppo_go2_shared_warp"])
    config = OmegaConf.create(OmegaConf.to_container(experiment.config, resolve=True))
    config.task.provider = "offline"
    config.sim.backend = "offline"
    config.algorithm.name = "ppo"
    config.initialization.kind = None
    config.initialization.start_mode = None
    config.robot.actuator_kind = None
    for name in (
        "actor_terms", "critic_terms", "actor_history_terms",
        "critic_history_terms", "future_reference_terms",
    ):
        config.observation[name] = []

    registry = CompositionRegistry()
    registry.register_task(TaskRegistration(
        "offline", frozenset({
            "real_task_computation", "initialization:reference_state",
            "start_mode:adaptive",
        }), frozenset(),
        lambda *_: None,
    ))
    registry.register_learning_route(LearningRouteRegistration(
        "ppo", frozenset({"real_task_computation"}),
        frozenset({"real_interaction"}), lambda *_: None,
    ))
    registry.register_backend(BackendRegistration(
        "offline", frozenset({
            "real_interaction", "initialization:reference_state",
            "start_mode:adaptive", "actuator:ideal_pd",
        }), lambda *_args, **_kwargs: None,
    ))

    with pytest.raises(ValueError) as error:
        preflight_training(config, registry=registry)
    assert "lacks required reward inputs" in str(error.value)
    assert "nominal_pd_demand" in str(error.value)


def test_training_preflight_rejects_missing_predicted_reward_input():
    experiment = compose_experiment(overrides=["experiment=ppo_go2_shared_warp"])
    config = OmegaConf.create(OmegaConf.to_container(experiment.config, resolve=True))
    config.task.provider = "offline"
    config.sim.backend = "offline"
    config.algorithm.name = "supermimic"
    config.initialization.kind = None
    config.initialization.start_mode = None
    config.robot.actuator_kind = None
    for name in (
        "actor_terms", "critic_terms", "actor_history_terms",
        "critic_history_terms", "future_reference_terms",
    ):
        config.observation[name] = []

    registry = CompositionRegistry()
    registry.register_task(TaskRegistration(
        "offline",
        frozenset({
            "real_task_computation", "predicted_task_computation",
        }),
        # Keep unrelated config selections valid so this assertion isolates
        # the reward-input capability boundary.
        frozenset(),
        lambda *_: None,
        predicted_reward_inputs=frozenset({"joint_acceleration"}),
    ))
    registry.register_learning_route(LearningRouteRegistration(
        "supermimic",
        frozenset({"real_task_computation", "predicted_task_computation"}),
        frozenset({"real_interaction"}),
        lambda *_: None,
    ))
    registry.register_backend(BackendRegistration(
        "offline", frozenset({
            "real_interaction", "initialization:reference_state",
            "start_mode:adaptive", "actuator:ideal_pd",
        }),
        lambda *_args, **_kwargs: None,
        real_reward_inputs=frozenset({
            "joint_acceleration", "nominal_pd_demand",
        }),
        predicted_reward_inputs=frozenset({
            "joint_acceleration", "nominal_pd_demand",
        }),
    ))

    with pytest.raises(ValueError) as error:
        preflight_training(config, registry=registry)
    assert "prediction lacks required reward inputs" in str(error.value)
    assert "nominal_pd_demand" in str(error.value)


def test_applied_actuator_torque_is_physical_only_for_supermimic():
    experiment = compose_experiment(overrides=[
        "experiment=ppo_go2_shared_warp",
        "reward.zest.torque_source=applied",
    ])
    config = OmegaConf.create(OmegaConf.to_container(experiment.config, resolve=True))
    config.algorithm.name = "supermimic"

    with pytest.raises(ValueError, match="prediction lacks required reward inputs"):
        preflight_training(config)


@pytest.mark.parametrize(
    ("algorithm", "backend", "engine", "executor"),
    [
        ("mimic_ppo", "isaaclab", "isaaclab", "physx"),
        ("mimic_ppo", "mujoco_warp", "mujoco", "warp"),
        ("supermimic", "isaaclab", "isaaclab", "physx"),
        ("supermimic", "mujoco_warp", "mujoco", "warp"),
    ],
)
def test_public_preflight_accepts_each_declared_reward_provider_combination(
    algorithm, backend, engine, executor
):
    experiment = compose_experiment(overrides=["experiment=ppo_go2_shared_warp"])
    config = OmegaConf.create(OmegaConf.to_container(experiment.config, resolve=True))
    config.algorithm.name = algorithm
    config.sim.backend = backend
    config.sim.engine = engine
    config.sim.executor = executor

    preflight_training(config)


def test_warp_preflight_rejects_enabled_prediction_input_it_cannot_supply():
    experiment = compose_experiment(overrides=[
        "experiment=ppo_go2_shared_warp",
        "reward.terms.feet_slip.weight=-0.1",
    ])
    config = OmegaConf.create(OmegaConf.to_container(experiment.config, resolve=True))
    config.algorithm.name = "supermimic"

    with pytest.raises(ValueError, match="Backend 'mujoco_warp' prediction lacks"):
        preflight_training(config)


def test_training_preflight_rejects_unknown_input_contract_before_composition():
    experiment = compose_experiment(overrides=["experiment=ppo_go2_shared_warp"])
    config = OmegaConf.create(OmegaConf.to_container(experiment.config, resolve=True))
    config.reward.zest.input_contract.version = "unknown"

    with pytest.raises(ValueError, match="Reward input contract differs"):
        preflight_training(config)
