import torch


def test_supervised_odometry_is_opt_in_and_rejects_unsupported_routes():
    import pytest

    from rl_infra.config.runtime import compose_experiment
    from tests.support.reference import config

    assert config("supermimic_g1_reference").algorithm.odometry.enabled is False
    enabled = compose_experiment(overrides=[
        "experiment=supermimic_go2_warp54_mimic_odometry_smoke",
        "machine.device=cpu",
    ]).config.algorithm.odometry
    assert enabled.enabled is True
    assert enabled.history_length == 8
    assert list(enabled.hidden_dims) == [128, 128]
    assert enabled.sequence_length == 16
    with pytest.raises(ValueError, match="SuperMimic"):
        config("ppo_g1_reference", "+algorithm.odometry.enabled=true")
    with pytest.raises(ValueError, match="MuJoCo Warp"):
        config(
            "supermimic_g1_reference",
            "+algorithm.odometry.enabled=true",
            "sim.engine=isaaclab",
            "sim.executor=physx",
            "sim.backend=isaac_physx",
        )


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
