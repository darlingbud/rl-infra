import torch
import pytest


def test_supervised_odometry_is_opt_in_and_rejects_unsupported_routes():
    import pytest

    from rl_infra.config.experiment import compose_experiment
    from tests.support.reference import config

    with pytest.raises(ValueError, match="only Mimic"):
        config("supermimic_g1_reference")
    enabled = compose_experiment(overrides=[
        "experiment=supermimic_go2_warp54_mimic_odometry_smoke",
        "machine.device=cpu",
    ]).config.algorithm.odometry
    assert enabled.enabled is True
    assert enabled.history_length == 8
    assert list(enabled.hidden_dims) == [128, 128]
    assert enabled.sequence_length == 16
    with pytest.raises(ValueError, match="only Mimic"):
        config("ppo_g1_reference", "+algorithm.odometry.enabled=true")
    with pytest.raises(ValueError, match="only Mimic"):
        config(
            "supermimic_g1_reference",
            "+algorithm.odometry.enabled=true",
            "sim.engine=isaaclab",
            "sim.executor=physx",
            "sim.backend=isaac_physx",
        )


def test_go2_odometry_smoke_uses_the_supported_public_go2_training_route():
    import pytest

    from rl_infra.config.experiment import compose_experiment
    from rl_infra.config.experiment import ConfigurationError
    from rl_infra.learning.runtime.composition import preflight_training

    experiment = compose_experiment(overrides=[
        "experiment=supermimic_go2_warp54_mimic_odometry_smoke",
    ])

    assert experiment.config.runtime == "go2_shared"
    assert experiment.config.algorithm.name == "supermimic"
    assert experiment.config.algorithm.odometry.enabled is True
    assert experiment.config.sim.backend == "mujoco_warp"
    assert experiment.resources(strict=True)["issues"] == []
    plan = preflight_training(experiment.config)
    assert plan.route.name == "supermimic"
    assert plan.backend.name == "mujoco_warp"
    with pytest.raises(ConfigurationError, match="SuperMimic"):
        compose_experiment(overrides=[
            "experiment=ppo_go2_shared_warp",
            "algorithm.odometry.enabled=true",
        ])
    with pytest.raises(ConfigurationError, match="MuJoCo Warp"):
        compose_experiment(overrides=[
            "experiment=supermimic_go2",
            "algorithm.odometry.enabled=true",
        ])


def test_policy_gradient_switch_is_explicit_and_defaults_off():
    from rl_infra.config.experiment import compose_experiment

    default = compose_experiment(overrides=[
        "experiment=supermimic_go2_warp54_mimic_odometry_smoke",
    ]).config.algorithm.odometry
    enabled = compose_experiment(overrides=[
        "experiment=supermimic_go2_warp54_mimic_odometry_smoke",
        "algorithm.odometry.policy_gradient=true",
    ]).config.algorithm.odometry
    disabled = compose_experiment(overrides=[
        "experiment=supermimic_go2_warp54_mimic_odometry_smoke",
        "algorithm.odometry.policy_gradient=false",
    ]).config.algorithm.odometry

    assert default.policy_gradient is False
    assert enabled.policy_gradient is True
    assert disabled.policy_gradient is False


def test_public_training_entry_dispatches_go2_odometry_recipe(monkeypatch):
    from rl_infra.cli import train as train_cli
    from rl_infra.learning.trainer import MimicTrainer

    observed = {}

    def capture(self):
        experiment, args = self.experiment, self.options
        observed["runtime"] = experiment.config.runtime
        observed["odometry"] = experiment.config.algorithm.odometry.enabled
        observed["preflight"] = args.preflight
        return 23

    monkeypatch.setattr(MimicTrainer, "train", capture)

    result = train_cli.main([
        "--project-root",
        str(__import__("pathlib").Path(__file__).resolve().parents[2]),
        "experiment=supermimic_go2_warp54_mimic_odometry_smoke",
        "machine.device=cpu",
        "--preflight",
    ])

    assert result == 23
    assert observed == {
        "runtime": "go2_shared",
        "odometry": True,
        "preflight": True,
    }


def test_estimator_features_keep_only_deployable_proprioception_and_previous_action():
    from rl_infra.learning.algorithm.supermimic.odometry import odometry_features

    joints = 2
    observation = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 90.0, 91.0, 99.0, 99.0]]
    )
    previous_action = torch.tensor([[10.0, 11.0]])

    features = odometry_features(observation, previous_action, joints)

    # The optional reference-orientation tail is deliberately excluded.
    torch.testing.assert_close(
        features,
        torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 10.0, 11.0]]),
    )


def test_go2_odometry_features_select_only_named_actor_proprioception():
    from rl_infra.learning.algorithm.supermimic.odometry import odometry_features

    observation = torch.tensor(
        [[91.0, 92.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
          7.0, 8.0, 9.0, 10.0, 99.0, 99.0]]
    )
    layout = {
        "terms": [
            {"name": "reference_joint_pos", "offset": 0, "width_per_frame": 2,
             "history_offsets": None},
            {"name": "torso_ang_vel_b", "offset": 2, "width_per_frame": 3,
             "history_offsets": None},
            {"name": "torso_gravity_b", "offset": 5, "width_per_frame": 3,
             "history_offsets": None},
            {"name": "joint_pos", "offset": 8, "width_per_frame": 2,
             "history_offsets": None},
            {"name": "joint_vel", "offset": 10, "width_per_frame": 2,
             "history_offsets": None},
            {"name": "last_action", "offset": 12, "width_per_frame": 2,
             "history_offsets": None},
        ],
    }

    features = odometry_features(
        observation, torch.tensor([[11.0, 12.0]]), 2, actor_layout=layout
    )

    torch.testing.assert_close(
        features,
        torch.tensor([[7.0, 8.0, 9.0, 10.0, 1.0, 2.0, 3.0,
                       4.0, 5.0, 6.0, 11.0, 12.0]]),
    )


@pytest.mark.parametrize("policy_gradient", [False, True])
def test_go2_supermimic_public_composition_updates_odometry_from_a_real_transition(
    policy_gradient,
):
    from types import SimpleNamespace

    from rl_infra.config.experiment import compose_experiment
    from rl_infra.learning.observation.spec import layout, widths
    from rl_infra.learning.runtime.composition import _learner

    experiment = compose_experiment(overrides=[
        "experiment=supermimic_go2_warp54_mimic_odometry_smoke",
        "machine.device=cpu",
        f"algorithm.odometry.policy_gradient={str(policy_gradient).lower()}",
    ])
    config = experiment.config
    sizes = widths(
        12,
        4,
        1,
        1,
        len(config.observation.future_reference_offsets),
        0,
        config.observation.future_reference_terms,
    )
    task = SimpleNamespace(n=12, state_dim=76, context_dim=16)
    actor_layout = layout(config.observation, "actor", sizes)
    learner = _learner(
        config,
        SimpleNamespace(**vars(task), observation_sizes=sizes),
        {
            "policy": torch.zeros(config.train.num_envs, actor_layout["dimension"]),
            "critic": torch.zeros(config.train.num_envs, 64),
        },
    )
    before = {
        name: value.detach().clone()
        for name, value in learner.odometry.estimator.state_dict().items()
    }
    count = config.train.num_envs
    state = torch.zeros(count, 76)
    state[:, 3] = 1.0
    next_state = state.clone()
    next_state[:, 0] = 0.02
    actor = torch.zeros(count, actor_layout["dimension"])
    critic = torch.zeros(count, 64)
    transition = {
        "s0": state,
        "s1": next_state,
        "clock": torch.zeros(count, 3),
        "previous": torch.zeros(count, 12),
        "context": torch.zeros(count, 16),
        "actor": actor,
        "critic": critic,
        "action": torch.zeros(count, 12),
        "logp": torch.zeros(count),
        "reward": torch.zeros(count),
        "next_critic": critic.clone(),
        "terminated": torch.zeros(count, dtype=torch.bool),
        "ended": torch.zeros(count, dtype=torch.bool),
    }

    metrics = learner.observe_real_transition(transition, vector_steps=1)

    assert metrics["Odometry/velocity_loss"] > 0
    assert metrics["Odometry/displacement_loss"] >= 0
    assert config.algorithm.odometry.policy_gradient is policy_gradient
    from rl_infra.infrastructure.logging.groups import unknown_groups
    assert unknown_groups(metrics) == []
    assert any(
        not torch.equal(before[name], value)
        for name, value in learner.odometry.estimator.state_dict().items()
    )
    saved = learner.training_state()
    assert "odometry_estimator" in saved and "odometry_optimizer" in saved
    assert "input_schedule" in saved
    assert saved["counters"]["real_vector_steps"] == 1
    restored = _learner(
        config,
        SimpleNamespace(**vars(task), observation_sizes=sizes),
        {
            "policy": torch.zeros(config.train.num_envs, actor_layout["dimension"]),
            "critic": torch.zeros(config.train.num_envs, 64),
        },
    )
    restored.restore(saved)
    assert restored.real_vector_steps == 1
    assert torch.equal(
        restored.input_schedule.generator.get_state(),
        learner.input_schedule.generator.get_state(),
    )
    for name, value in learner.odometry.estimator.state_dict().items():
        torch.testing.assert_close(
            value, restored.odometry.estimator.state_dict()[name])


def test_velocity_label_uses_the_current_true_yaw_and_transition_interval():
    from rl_infra.learning.algorithm.supermimic.odometry import heading_velocity_label

    label = heading_velocity_label(
        torch.tensor([[0.0, 0.2]]),
        torch.tensor([torch.pi / 2]),
        dt=0.2,
    )

    torch.testing.assert_close(label, torch.tensor([[1.0, 0.0]]))


def test_integrator_converts_heading_velocity_and_keeps_per_environment_origins():
    from rl_infra.learning.algorithm.supermimic.odometry import OdometryIntegrator

    integrator = OdometryIntegrator(num_envs=2, device="cpu")
    integrator.reset(torch.tensor([0, 1]), torch.tensor([[4.0, -2.0], [10.0, 5.0]]))

    # One second forward at yaw 0, then one second forward at yaw pi/2.
    integrator.advance(torch.tensor([[1.0, 0.0], [0.0, 2.0]]), torch.tensor([0.0, 0.0]), 1.0)
    integrator.advance(
        torch.tensor([[1.0, 0.0], [0.0, 0.0]]),
        torch.tensor([torch.pi / 2, 0.0]),
        1.0,
    )

    torch.testing.assert_close(
        integrator.displacement,
        torch.tensor([[1.0, 1.0], [0.0, 2.0]]),
    )

    # Reset only environment 0; environment 1's accumulated displacement survives.
    integrator.reset(torch.tensor([0]), torch.tensor([-3.0, 8.0]))
    torch.testing.assert_close(
        integrator.displacement,
        torch.tensor([[0.0, 0.0], [0.0, 2.0]]),
    )
    torch.testing.assert_close(
        integrator.target(torch.tensor([[1.0, 8.0], [10.0, 7.0]])),
        torch.tensor([[4.0, 0.0], [0.0, 2.0]]),
    )


def test_real_transition_supervision_updates_estimator_and_truncates_without_reanchoring():
    from rl_infra.learning.algorithm.supermimic.odometry import SupervisedOdometry

    odometry = SupervisedOdometry(
        num_envs=1,
        num_joints=1,
        history_length=2,
        hidden_dims=[8],
        learning_rate=0.01,
        velocity_loss_weight=1.0,
        displacement_loss_weight=1.0,
        sequence_length=2,
        dt=0.1,
        device="cpu",
    )
    # A deterministic unit-forward prediction makes the integral observable.
    for parameter in odometry.estimator.parameters():
        parameter.data.zero_()
    odometry.estimator.network[-1].bias.data[0] = 0.5
    before = {
        name: value.detach().clone()
        for name, value in odometry.estimator.state_dict().items()
    }

    identity = torch.eye(3).unsqueeze(0)
    observation = torch.zeros(1, 9)
    previous_action = torch.zeros(1, 1)
    first = odometry.step(
        observation,
        previous_action,
        (torch.tensor([[0.0, 0.0, 0.5]]), identity),
        (torch.tensor([[0.1, 0.0, 0.5]]), identity),
        torch.tensor([True]),
    )
    torch.testing.assert_close(
        odometry.integrator.displacement, torch.tensor([[0.05, 0.0]])
    )
    second = odometry.step(
        observation,
        previous_action,
        (torch.tensor([[0.1, 0.0, 0.5]]), identity),
        (torch.tensor([[0.2, 0.0, 0.5]]), identity),
        torch.tensor([False]),
    )

    assert first["velocity_loss"] > 0 and second["displacement_loss"] >= 0
    assert second["sequence_length"] == 2
    assert not torch.equal(odometry.integrator.displacement, torch.tensor([[0.2, 0.0]]))
    assert any(
        not torch.equal(before[name], value)
        for name, value in odometry.estimator.state_dict().items()
    )
    third = odometry.step(
        observation,
        previous_action,
        (torch.tensor([[0.2, 0.0, 0.5]]), identity),
        (torch.tensor([[0.3, 0.0, 0.5]]), identity),
        torch.tensor([False]),
        torch.tensor([True]),
    )
    assert third["sequence_length"] == 2
    assert odometry.integrator.displacement[0, 0] > 0.1
    expected_endpoint_error = (
        odometry.integrator.displacement[0] - torch.tensor([0.3, 0.0])
    ).norm()
    assert third["completed_episodes"] == 1
    torch.testing.assert_close(
        torch.tensor(third["endpoint_error"]), expected_endpoint_error
    )


def test_asynchronous_episode_start_resets_only_that_environment_state():
    from rl_infra.learning.algorithm.supermimic.odometry import SupervisedOdometry

    odometry = SupervisedOdometry(
        num_envs=2,
        num_joints=1,
        history_length=2,
        hidden_dims=[4],
        learning_rate=0.001,
        velocity_loss_weight=1.0,
        displacement_loss_weight=1.0,
        sequence_length=3,
        dt=0.1,
        device="cpu",
    )
    for parameter in odometry.estimator.parameters():
        parameter.data.zero_()
    odometry.estimator.network[-1].bias.data[0] = 0.5
    identity = torch.eye(3).expand(2, -1, -1).clone()
    observation = torch.zeros(2, 9)
    action = torch.zeros(2, 1)
    odometry.step(
        observation,
        action,
        (torch.zeros(2, 3), identity),
        (torch.tensor([[0.05, 0.0, 0.0], [0.05, 0.0, 0.0]]), identity),
        torch.tensor([True, True]),
    )

    odometry.step(
        observation,
        action,
        (torch.tensor([[5.0, 0.0, 0.0], [0.05, 0.0, 0.0]]), identity),
        (torch.tensor([[5.05, 0.0, 0.0], [0.1, 0.0, 0.0]]), identity),
        torch.tensor([True, False]),
    )

    torch.testing.assert_close(
        odometry.integrator.displacement,
        torch.tensor([[0.05, 0.0], [0.1, 0.0]]),
    )
    assert [len(sequence) for sequence in odometry.sequences] == [1, 2]
