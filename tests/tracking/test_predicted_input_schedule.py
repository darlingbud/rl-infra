import torch


def test_predicted_position_is_projected_as_actual_minus_reference_in_reference_heading():
    from rl_infra.learning.observation.assembler import tracking_offsets

    result = tracking_offsets(
        torch.tensor([[1.0, 0.0, 0.5]]),
        torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        torch.zeros(1, 3),
        torch.tensor([[2**-0.5, 0.0, 0.0, 2**-0.5]]),
    )

    torch.testing.assert_close(
        result["reference_base_position_error_xy"],
        torch.tensor([[0.0, -1.0]]),
        atol=1e-6,
        rtol=0,
    )


def test_go2_odometry_recipe_configures_episode_schedule_through_public_composition():
    from rl_infra.config.experiment import compose_experiment

    experiment = compose_experiment(overrides=[
        "experiment=supermimic_go2_warp54_mimic_odometry_smoke",
        "algorithm.odometry.truth_steps=12",
        "algorithm.odometry.ramp_steps=34",
    ])

    assert experiment.config.algorithm.odometry.truth_steps == 12
    assert experiment.config.algorithm.odometry.ramp_steps == 34


def test_go2_learner_holds_predicted_policy_input_and_detaches_policy_gradients():
    from types import SimpleNamespace

    from rl_infra.config.experiment import compose_experiment
    from rl_infra.learning.observation.spec import layout, widths
    from rl_infra.learning.runtime.composition import _learner

    experiment = compose_experiment(overrides=[
        "experiment=supermimic_go2_warp54_mimic_odometry_smoke",
        "machine.device=cpu",
        "algorithm.model.warmup_steps=2",
        "algorithm.odometry.truth_steps=0",
        "algorithm.odometry.ramp_steps=1",
    ])
    config = experiment.config
    sizes = widths(
        12, 4, 1, 1, len(config.observation.future_reference_offsets), 0,
        config.observation.future_reference_terms,
    )
    actor_layout = layout(config.observation, "actor", sizes)
    task = SimpleNamespace(n=12, state_dim=76, context_dim=16)
    learner = _learner(
        config,
        SimpleNamespace(**vars(task), observation_sizes=sizes),
        {
            "policy": torch.zeros(config.train.num_envs, actor_layout["dimension"]),
            "critic": torch.zeros(config.train.num_envs, 64),
        },
    )
    positions = []

    class Backend:
        def with_tracking_position(self, observations, position_xy):
            positions.append(position_xy.clone())
            return observations

    count = config.train.num_envs
    state = torch.zeros(count, 76)
    state[:, 0] = 4.0
    state[:, 1] = 5.0
    state[:, 3] = 1.0
    clock = torch.zeros(count, 3)
    observations = {
        "policy": torch.zeros(count, actor_layout["dimension"]),
        "critic": torch.zeros(count, 64),
    }
    initial = learner.policy_observation(
        observations, state, clock, Backend())
    assert initial is observations
    torch.testing.assert_close(
        learner._pending_odometry_context["odometry_origin"],
        state[:, :2],
    )
    torch.testing.assert_close(
        learner._pending_odometry_context["odometry_displacement"],
        torch.zeros(count, 2),
    )

    learner.real_vector_steps = 3
    predicted = learner.policy_observation(
        observations, state, clock, Backend())
    assert learner._schedule_selection.target_fraction == 1.0
    assert learner._schedule_selection.predicted.all()

    learner.odometry.integrator.displacement[:] = torch.tensor([0.3, -0.2])
    clock[:, 2] = 1
    learner.policy_observation(observations, state, clock, Backend())
    context = learner._pending_odometry_context
    assert context["odometry_predicted"].all()
    torch.testing.assert_close(
        context["odometry_displacement"],
        torch.tensor([[0.3, -0.2]]).expand(count, -1),
    )
    torch.testing.assert_close(context["odometry_history"], learner.odometry.history)
    torch.testing.assert_close(
        context["odometry_selected_position"],
        torch.tensor([[4.3, 4.8]]).expand(count, -1),
    )
    torch.testing.assert_close(
        positions[-1],
        torch.tensor([[4.3, 4.8]]).expand(count, -1),
    )

    learner.actor(predicted["policy"]).sum().backward()
    assert all(parameter.grad is None for parameter in learner.odometry.estimator.parameters())


def test_episode_input_schedule_starts_after_warmup_and_ramps_from_truth_to_prediction():
    from rl_infra.learning.algorithm.supermimic.odometry import EpisodeInputSchedule

    schedule = EpisodeInputSchedule(
        num_envs=2,
        warmup_steps=4,
        truth_steps=2,
        ramp_steps=4,
        seed=71,
        device="cpu",
    )
    fresh = torch.tensor([True, True])

    before_warmup = schedule.select(fresh, vector_steps=3)
    warmup_boundary = schedule.select(fresh, vector_steps=4)
    fixed_truth = schedule.select(fresh, vector_steps=6)
    ramp_midpoint = schedule.select(fresh, vector_steps=8)
    fully_predicted = schedule.select(fresh, vector_steps=10)

    assert before_warmup.target_fraction == 0.0
    assert warmup_boundary.target_fraction == 0.0
    assert fixed_truth.target_fraction == 0.0
    assert ramp_midpoint.target_fraction == 0.5
    assert fully_predicted.target_fraction == 1.0
    assert not before_warmup.predicted.any()
    assert not warmup_boundary.predicted.any()
    assert not fixed_truth.predicted.any()
    assert fully_predicted.predicted.all()


def test_episode_input_schedule_holds_branch_until_each_environment_resets():
    from rl_infra.learning.algorithm.supermimic.odometry import EpisodeInputSchedule

    schedule = EpisodeInputSchedule(
        num_envs=3,
        warmup_steps=0,
        truth_steps=0,
        ramp_steps=2,
        seed=1,
        device="cpu",
    )
    initial_start = schedule.select(
        torch.tensor([True, True, True]), vector_steps=1
    )
    assert initial_start.predicted.tolist() == [False, True, True]
    initial = schedule.select(torch.tensor([False, False, False]), vector_steps=1)
    assert initial.predicted.tolist() == [False, True, True]

    asynchronous_reset = schedule.select(
        torch.tensor([False, True, False]), vector_steps=1
    )
    assert asynchronous_reset.predicted.tolist() == [False, False, True]


def test_zero_length_schedule_switches_to_prediction_at_the_warmup_boundary():
    from rl_infra.learning.algorithm.supermimic.odometry import EpisodeInputSchedule

    schedule = EpisodeInputSchedule(
        num_envs=1,
        warmup_steps=3,
        truth_steps=0,
        ramp_steps=0,
        seed=0,
        device="cpu",
    )

    before = schedule.select(torch.tensor([True]), vector_steps=2)
    after = schedule.select(torch.tensor([True]), vector_steps=3)

    assert before.target_fraction == 0
    assert not before.predicted.item()
    assert after.target_fraction == 1
    assert after.predicted.item()


def test_episode_input_schedule_branch_draws_are_seed_reproducible():
    from rl_infra.learning.algorithm.supermimic.odometry import EpisodeInputSchedule

    def draws():
        schedule = EpisodeInputSchedule(
            num_envs=8,
            warmup_steps=0,
            truth_steps=0,
            ramp_steps=4,
            seed=1234,
            device="cpu",
        )
        result = []
        for vector_steps in (1, 2, 3, 4):
            selected = schedule.select(
                torch.ones(8, dtype=torch.bool), vector_steps=vector_steps
            )
            result.append(selected.predicted.clone())
        return result

    first, second = draws(), draws()
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert any(not torch.equal(first[0], row) for row in first[1:])


def test_episode_input_schedule_restore_replays_the_next_episode_draw():
    from rl_infra.learning.algorithm.supermimic.odometry import EpisodeInputSchedule

    settings = dict(
        num_envs=8,
        warmup_steps=0,
        truth_steps=0,
        ramp_steps=4,
        seed=4321,
        device="cpu",
    )
    uninterrupted = EpisodeInputSchedule(**settings)
    uninterrupted.select(torch.ones(8, dtype=torch.bool), vector_steps=2)
    saved = uninterrupted.state_dict()
    expected = uninterrupted.select(
        torch.ones(8, dtype=torch.bool), vector_steps=3
    ).predicted

    restored = EpisodeInputSchedule(**settings)
    restored.load_state_dict(saved)
    actual = restored.select(
        torch.ones(8, dtype=torch.bool), vector_steps=3
    ).predicted

    assert torch.equal(actual, expected)
