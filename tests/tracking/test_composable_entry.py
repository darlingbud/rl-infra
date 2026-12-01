from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from rl_infra.environment.robot.state import RobotState
from rl_infra.environment.task.reference_tracking.task import ReferenceTrackingTask


def named_state(batch=2, joints=12):
    return RobotState(
        root_position_w=torch.zeros(batch, 3),
        root_orientation_wxyz=torch.tensor([[1., 0., 0., 0.]]).expand(batch, -1).clone(),
        root_linear_velocity_w=torch.zeros(batch, 3),
        root_angular_velocity_w=torch.zeros(batch, 3),
        joint_position=torch.zeros(batch, joints),
        joint_velocity=torch.zeros(batch, joints),
        joint_acceleration=torch.zeros(batch, joints),
        joint_torque=torch.zeros(batch, joints),
        base_contact_force_w=torch.zeros(batch, 3),
        foot_contact_force_w=torch.zeros(batch, 12),
    )


def test_named_robot_state_roundtrips_legacy_model_vector():
    state = named_state()
    encoded = state.to_tensor()
    decoded = RobotState.from_tensor(encoded, state.joint_count)

    assert encoded.shape == (2, 76)
    assert RobotState.field_widths(12)["joint_torque"] == 12
    for name in RobotState.field_widths(12):
        torch.testing.assert_close(getattr(decoded, name), getattr(state, name))


def test_shared_task_computes_from_named_physical_or_predicted_state():
    limits = SimpleNamespace(
        base_contact_force_n=1000.,
        base_height_error_m=.5,
        base_horizontal_error_m=.5,
        base_roll_pitch_rad=1.,
        base_orientation_abort_rad=1.,
        foot_position_error_m=1.,
        base_speed_m_s=10.,
    )
    task = ReferenceTrackingTask(
        limits, limits, termination_kind="backend_native", base_index=0,
        keybody_indices=(1, 2), contact_indices=(1, 2),
    )
    state = named_state()
    reference = {
        "body_pos_w": torch.zeros(2, 3, 3),
        "body_quat_w": torch.tensor([1., 0., 0., 0.]).expand(2, 3, -1).clone(),
        "body_ang_vel_w": torch.zeros(2, 3, 3),
        "body_lin_vel_w": torch.zeros(2, 3, 3),
        "joint_pos": torch.zeros(2, 12),
        "joint_vel": torch.zeros(2, 12),
        "contact_state": torch.zeros(2, 3),
    }
    keybody_positions = torch.zeros(2, 2, 3)
    keybody_orientations = torch.tensor([1., 0., 0., 0.]).expand(2, 2, -1).clone()

    physical = task.evaluate(
        state, reference, keybody_positions, keybody_orientations,
        state.base_contact_force_w,
    )
    torch.testing.assert_close(physical.failed, torch.zeros(2, dtype=torch.bool))

    shifted = replace(
        state,
        root_position_w=state.root_position_w + torch.tensor([1., 0., 0.]),
    )
    predicted = task.evaluate(
        shifted, reference, keybody_positions, keybody_orientations,
        shifted.base_contact_force_w,
    )
    assert predicted.failure_reasons["base_horizontal"].all()
    assert predicted.failed.all()


def test_composition_registers_warp_ppo_without_falling_back_to_another_runner():
    from rl_infra.learning.runtime.composition import compose_training

    config = SimpleNamespace(
        runtime="go2_shared",
        task=SimpleNamespace(provider="reference_tracking"),
        sim=SimpleNamespace(backend="mujoco_warp"),
        algorithm=SimpleNamespace(name="mimic_ppo"),
    )
    with pytest.raises(ValueError, match="requires motion and an output directory"):
        compose_training(config, env=None, asset_path=None, observations={})


def test_warp_supermimic_is_registered_without_selecting_a_legacy_runner():
    from rl_infra.learning.runtime.composition import compose_training

    config = SimpleNamespace(
        runtime="go2_shared",
        task=SimpleNamespace(provider="reference_tracking"),
        sim=SimpleNamespace(backend="mujoco_warp"),
        algorithm=SimpleNamespace(name="supermimic"),
    )
    with pytest.raises(ValueError, match="requires motion and an output directory"):
        compose_training(config)


def test_checkpoint_capability_identity_covers_registered_support():
    from dataclasses import replace as dataclass_replace

    from rl_infra.learning.runtime.composition import (
        DEFAULT_COMPOSITION_REGISTRY,
        training_capability_identity,
    )
    from tests.support.go2 import config as go2_config

    config = go2_config().config
    original = training_capability_identity(config)
    changed_registry = DEFAULT_COMPOSITION_REGISTRY.clone()
    backend = changed_registry.backends[config.sim.backend]
    changed_registry.backends[config.sim.backend] = dataclass_replace(
        backend, capabilities=backend.capabilities | {"capability:test"})

    assert training_capability_identity(
        config, registry=changed_registry) != original


def test_registered_offline_task_and_backend_extend_the_public_ppo_composition():
    from omegaconf import OmegaConf

    from rl_infra.config.experiment import compose_experiment
    from rl_infra.learning.runtime.composition import (
        BackendRegistration,
        DEFAULT_COMPOSITION_REGISTRY,
        TaskRegistration,
        compose_training,
    )

    class OfflineTask:
        def evaluate(self, state):
            return state["signal"] * 2

    class OfflineBackend:
        n = 12

        def __init__(self):
            self.value = 0.0

        def step(self, action):
            self.value += float(action)
            return self.value

    experiment = compose_experiment(".", [
        "experiment=ppo_go2_shared_warp",
        "machine.device=cpu",
    ])
    config = OmegaConf.create(OmegaConf.to_container(experiment.config, resolve=True))
    config.task.provider = "offline_signal"
    config.sim.backend = "offline_fake"
    config.observation.actor_terms = ["offline_signal"]
    config.observation.critic_terms = ["offline_signal"]
    config.observation.actor_history_terms = []
    config.observation.critic_history_terms = []

    registry = DEFAULT_COMPOSITION_REGISTRY.clone()
    registry.register_task(TaskRegistration(
        "offline_signal",
        frozenset({
            "real_task_computation",
            "initialization:reference_state",
            "start_mode:adaptive",
        }),
        frozenset({"offline_signal"}),
        lambda _config, _backend: OfflineTask(),
    ))

    def build_backend(_config, **_inputs):
        backend = OfflineBackend()
        observations = {
            "policy": torch.zeros(2, 3),
            "critic": torch.zeros(2, 2),
        }
        return backend, backend, observations

    registry.register_backend(BackendRegistration(
        "offline_fake",
        frozenset({
            "real_interaction",
            "initialization:reference_state",
            "start_mode:adaptive",
            "actuator:ideal_pd",
        }),
        build_backend,
        sim_routes=frozenset({("mujoco", "warp")}),
        real_reward_inputs=frozenset({
            "joint_acceleration", "nominal_pd_demand",
        }),
    ))

    composition = compose_training(config, registry=registry)
    assert composition.task.evaluate({"signal": 3}) == 6
    assert composition.backend.step(0.25) == pytest.approx(0.25)
    assert composition.learner.actor(torch.zeros(2, 3)).shape == (2, 12)
    assert composition.algorithm == "mimic_ppo"
    assert composition.simulator == "offline_fake"


def test_composition_rejects_missing_prediction_before_backend_startup():
    from rl_infra.learning.runtime.composition import (
        BackendRegistration,
        CompositionRegistry,
        LearningRouteRegistration,
        TaskRegistration,
        compose_training,
    )

    startup = []
    registry = CompositionRegistry()
    registry.register_task(TaskRegistration(
        "offline_signal",
        frozenset({"real_task_computation"}),
        frozenset(),
        lambda _config, _backend: object(),
    ))
    registry.register_learning_route(LearningRouteRegistration(
        "supermimic",
        frozenset({"real_task_computation", "predicted_task_computation"}),
        frozenset({"real_interaction"}),
        lambda *_args: object(),
    ))
    registry.register_backend(BackendRegistration(
        "offline_fake",
        frozenset({"real_interaction", "predicted_task_computation"}),
        lambda *_args, **_kwargs: startup.append("started"),
    ))
    config = SimpleNamespace(
        task=SimpleNamespace(provider="offline_signal"),
        algorithm=SimpleNamespace(name="supermimic"),
        sim=SimpleNamespace(backend="offline_fake"),
    )

    with pytest.raises(ValueError, match="predicted_task_computation"):
        compose_training(config, registry=registry)
    assert startup == []


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (
            SimpleNamespace(
                task=SimpleNamespace(provider="offline_signal"),
                algorithm=SimpleNamespace(name="mimic_ppo"),
                sim=SimpleNamespace(backend="offline_fake"),
                observation=SimpleNamespace(
                    actor_terms=["not_registered"],
                    critic_terms=[],
                ),
            ),
            "observation terms",
        ),
        (
            SimpleNamespace(
                task=SimpleNamespace(provider="offline_signal"),
                algorithm=SimpleNamespace(name="mimic_ppo"),
                sim=SimpleNamespace(backend="offline_fake"),
                randomization=SimpleNamespace(
                    enabled=True,
                    dynamics=SimpleNamespace(mass_scale=[0.8, 1.2]),
                ),
            ),
            "randomization:",
        ),
        (
            SimpleNamespace(
                task=SimpleNamespace(provider="offline_signal"),
                algorithm=SimpleNamespace(name="amp_ppo"),
                sim=SimpleNamespace(backend="offline_fake"),
            ),
            "No learning route registered",
        ),
    ],
)
def test_unimplemented_capabilities_and_amp_fail_before_backend_startup(config, message):
    from rl_infra.learning.runtime.composition import (
        BackendRegistration,
        DEFAULT_COMPOSITION_REGISTRY,
        TaskRegistration,
        compose_training,
    )

    startup = []
    registry = DEFAULT_COMPOSITION_REGISTRY.clone()
    registry.register_task(TaskRegistration(
        "offline_signal", frozenset({
            "real_task_computation", "domain_randomization",
        }),
        frozenset({"offline_signal"}), lambda *_args: object(),
    ))
    registry.register_backend(BackendRegistration(
        "offline_fake", frozenset({"real_interaction"}),
        lambda *_args, **_kwargs: startup.append("started"),
    ))

    with pytest.raises(ValueError, match=message):
        compose_training(config, registry=registry)
    assert startup == []


@pytest.mark.parametrize(
    ("algorithm", "backend_capabilities", "expected_error"),
    [
        (
            "mimic_ppo",
            frozenset({"randomization:observation_noise"}),
            None,
        ),
        ("mimic_ppo", frozenset(), "randomization:observation_noise"),
        (
            "supermimic",
            frozenset({"randomization:observation_noise"}),
            "predicted_observation_noise",
        ),
    ],
)
def test_observation_noise_capabilities_are_preflighted_before_backend_startup(
    algorithm, backend_capabilities, expected_error
):
    from rl_infra.learning.runtime.composition import (
        BackendRegistration,
        CompositionRegistry,
        LearningRouteRegistration,
        TaskRegistration,
        preflight_training,
    )

    config = SimpleNamespace(
        task=SimpleNamespace(provider="tracking"),
        algorithm=SimpleNamespace(name=algorithm),
        sim=SimpleNamespace(backend="fake"),
        randomization=SimpleNamespace(
            enabled=True,
            observation_noise=SimpleNamespace(
                enabled=True,
                std={
                    "torso_ang_vel_b": 0.1,
                    "torso_gravity_b": 0.015,
                    "joint_pos": 0.005,
                    "joint_vel": 0.25,
                },
            ),
        ),
    )
    startup = []
    registry = CompositionRegistry()
    registry.register_task(TaskRegistration(
        "tracking",
        frozenset({
            "real_task_computation", "predicted_task_computation",
            "domain_randomization", "observation_noise",
            "predicted_observation_noise",
        }),
        frozenset(),
        lambda *_args: object(),
    ))
    route_requires = (
        frozenset({"real_task_computation", "predicted_task_computation"})
        if algorithm == "supermimic" else frozenset({"real_task_computation"})
    )
    registry.register_learning_route(LearningRouteRegistration(
        algorithm, route_requires, frozenset({"real_interaction"}),
        lambda *_args: object(),
    ))
    registry.register_backend(BackendRegistration(
        "fake",
        frozenset({"real_interaction"}) | backend_capabilities,
        lambda *_args, **_kwargs: startup.append("started"),
    ))

    if expected_error:
        with pytest.raises(ValueError, match=expected_error):
            preflight_training(config, registry=registry)
    else:
        preflight_training(config, registry=registry)
    assert startup == []


def test_amp_style_reward_has_a_separate_unimplemented_registration_slot():
    from rl_infra.learning.runtime.composition import (
        AMP_STYLE_REWARD,
        BackendRegistration,
        DEFAULT_COMPOSITION_REGISTRY,
        TaskRegistration,
        compose_training,
    )

    startup = []
    registry = DEFAULT_COMPOSITION_REGISTRY.clone()
    registry.register_task(TaskRegistration(
        "offline_signal", frozenset({"real_task_computation"}),
        frozenset(), lambda *_args: object(),
    ))
    registry.register_backend(BackendRegistration(
        "offline_fake", frozenset({"real_interaction"}),
        lambda *_args, **_kwargs: startup.append("started"),
    ))
    config = SimpleNamespace(
        task=SimpleNamespace(provider="offline_signal"),
        algorithm=SimpleNamespace(name="mimic_ppo"),
        sim=SimpleNamespace(backend="offline_fake"),
    )

    with pytest.raises(ValueError, match="No reward extension registered for 'amp_style'"):
        compose_training(config, registry=registry, reward_extensions=(AMP_STYLE_REWARD,))
    assert startup == []


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("observation.actor_terms=[not_registered]", "Invalid/duplicate actor observation terms"),
        ("randomization.enabled=true", "randomization:material"),
        ("algorithm.name=amp_ppo", "AMP training is not implemented"),
    ],
)
def test_invalid_go2_configuration_is_rejected_during_config_preflight(override, message):
    from rl_infra.config.experiment import ConfigurationError, compose_experiment

    with pytest.raises(ConfigurationError, match=message):
        compose_experiment(".", ["experiment=ppo_go2_shared_warp", override])


def test_warp_preflight_accepts_only_the_physical_randomization_items_it_applies():
    from rl_infra.config.experiment import compose_experiment
    from rl_infra.learning.runtime.composition import preflight_training

    experiment = compose_experiment(".", [
        "experiment=ppo_go2_shared_warp",
        "randomization.enabled=true",
        "randomization.dynamics.mass_scale=[0.9,1.1]",
        "randomization.dynamics.static_friction=[0.7,0.7]",
        "randomization.dynamics.dynamic_friction=[0.7,0.7]",
        "randomization.dynamics.restitution=[0,0]",
        "randomization.base_com_offset.x=[-0.02,0.02]",
        "randomization.base_com_offset.y=[0,0]",
        "randomization.base_com_offset.z=[0,0]",
        "randomization.actuator.stiffness_scale=[0.9,1.1]",
        "randomization.actuator.damping_scale=[0.9,1.1]",
        "randomization.external_disturbance.vxy_m_s=0",
        "randomization.foot_force.enabled=false",
        "randomization.observation_noise.enabled=false",
    ])

    plan = preflight_training(experiment.config)
    assert plan.backend.name == "mujoco_warp"


@pytest.mark.parametrize(
    ("experiment_name", "backend_name"),
    [
        ("ppo_go2_shared", "isaaclab"),
        ("ppo_go2_shared_warp", "mujoco_warp"),
    ],
)
def test_preflight_accepts_each_declared_disturbance_semantic(
    experiment_name, backend_name,
):
    from rl_infra.config.experiment import compose_experiment
    from rl_infra.learning.runtime.composition import preflight_training

    experiment = compose_experiment(".", [
        f"experiment={experiment_name}",
        "randomization.enabled=true",
        "randomization.dynamics.static_friction=[0.7,0.7]",
        "randomization.dynamics.dynamic_friction=[0.7,0.7]",
        "randomization.dynamics.restitution=[0,0]",
        "randomization.observation_noise.enabled=false",
        "randomization.external_disturbance.vxy_m_s=0.5",
        "randomization.external_disturbance.interval_s=[0.5,1.0]",
        "randomization.foot_force.enabled=true",
        "randomization.foot_force.magnitude_n=[10,20]",
        "randomization.foot_force.duration_s=0.1",
        "randomization.foot_force.interval_s=[0.5,1.0]",
        "randomization.base_torque.enabled=true",
        "randomization.base_torque.magnitude_nm=[1,2]",
        "randomization.base_torque.duration_s=0.1",
        "randomization.base_torque.interval_s=[0.5,1.0]",
    ])

    plan = preflight_training(experiment.config)

    assert plan.backend.name == backend_name
    assert {
        "randomization:planar_velocity_impulse",
        "randomization:foot_force",
        "randomization:base_torque",
    } <= plan.backend.capabilities


def test_warp_preflight_names_the_selected_unsupported_randomization_item():
    from rl_infra.config.experiment import ConfigurationError, compose_experiment

    with pytest.raises(ConfigurationError, match="randomization:restitution"):
        compose_experiment(".", [
            "experiment=ppo_go2_shared_warp",
            "randomization.enabled=true",
            "randomization.dynamics.mass_scale=[0.9,1.1]",
            "randomization.dynamics.static_friction=[0.7,0.9]",
            "randomization.dynamics.dynamic_friction=[0.7,0.9]",
            "randomization.dynamics.restitution=[0,0.2]",
            "randomization.external_disturbance.vxy_m_s=0",
            "randomization.foot_force.enabled=false",
            "randomization.observation_noise.enabled=false",
        ])


def test_warp_preflight_accepts_shared_observation_noise_with_supported_physical_items():
    from rl_infra.config.experiment import compose_experiment
    from rl_infra.learning.runtime.composition import preflight_training

    experiment = compose_experiment(".", [
        "experiment=ppo_go2_shared_warp",
        "randomization.enabled=true",
        "randomization.dynamics.mass_scale=[0.9,1.1]",
        "randomization.dynamics.static_friction=[0.7,0.7]",
        "randomization.dynamics.dynamic_friction=[0.7,0.7]",
        "randomization.dynamics.restitution=[0,0]",
        "randomization.base_com_offset.x=[-0.02,0.02]",
        "randomization.base_com_offset.y=[0,0]",
        "randomization.base_com_offset.z=[0,0]",
        "randomization.actuator.stiffness_scale=[0.9,1.1]",
        "randomization.actuator.damping_scale=[0.9,1.1]",
        "randomization.external_disturbance.vxy_m_s=0",
        "randomization.foot_force.enabled=false",
        "randomization.observation_noise.enabled=true",
    ])

    plan = preflight_training(experiment.config)
    assert plan.backend.name == "mujoco_warp"


def test_legacy_tracking_shared_go2_entry_is_rejected_before_resource_or_simulator_start():
    from types import SimpleNamespace

    from rl_infra.config.experiment import ConfigurationError, compose_experiment
    from rl_infra.learning.runtime.tracking.entrypoint import train

    experiment = compose_experiment(".", ["experiment=supermimic_go2_warp54_mimic"])
    with pytest.raises(ConfigurationError, match="Go2 tracking_shared training route has been retired"):
        train(experiment, SimpleNamespace())


def test_old_tracking_shared_checkpoint_is_rejected_before_simulator_start(tmp_path):
    from omegaconf import OmegaConf

    from rl_infra.config.experiment import compose_experiment
    from rl_infra.learning.preflight import check_resume_files

    run = tmp_path / "legacy-run"
    run.mkdir()
    checkpoint = run / "checkpoint_1.pt"
    checkpoint.write_bytes(b"legacy checkpoint")
    OmegaConf.save(
        OmegaConf.create({
            "runtime": "tracking_shared",
            "robot": {"name": "go2_12dof_reference"},
        }),
        run / "resolved_config.yaml",
    )
    experiment = compose_experiment(".", [
        "experiment=ppo_go2_shared_warp",
        "train.resume_mode=full",
        f"train.checkpoint={checkpoint}",
    ])

    with pytest.raises(ValueError, match="incompatible two-input history/goal policy"):
        check_resume_files(experiment.config, checkpoint)
