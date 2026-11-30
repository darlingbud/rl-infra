import os
from types import SimpleNamespace

import pytest
import torch

from rl_infra.environment.robot.state import RobotState
from rl_infra.environment.task.reference_tracking.task import ReferenceTrackingTask


def _named_state():
    return RobotState(
        root_position_w=torch.tensor([[0.1, -0.2, 0.35]]),
        root_orientation_wxyz=torch.tensor([[1., 0., 0., 0.]]),
        root_linear_velocity_w=torch.tensor([[0.2, 0.1, 0.]]),
        root_angular_velocity_w=torch.zeros(1, 3),
        joint_position=torch.zeros(1, 12),
        joint_velocity=torch.zeros(1, 12),
        joint_acceleration=torch.zeros(1, 12),
        joint_torque=torch.zeros(1, 12),
        base_contact_force_w=torch.zeros(1, 3),
        foot_contact_force_w=torch.zeros(1, 12),
    )


def _shared_task():
    limits = SimpleNamespace(
        base_contact_force_n=1000., base_height_error_m=1.,
        base_horizontal_error_m=1., base_roll_pitch_rad=1.,
        base_orientation_abort_rad=1., foot_position_error_m=1.,
        base_speed_m_s=10.,
    )
    return ReferenceTrackingTask(
        limits, limits, termination_kind="backend_native", base_index=0,
        keybody_indices=(1, 2, 3, 4), contact_indices=(0, 1, 2, 3),
    )


def test_same_named_state_has_identical_shared_task_results_for_physical_and_predicted_paths():
    task = _shared_task()
    state = _named_state()
    reference = {
        "body_pos_w": torch.zeros(1, 5, 3),
        "body_quat_w": torch.tensor([1., 0., 0., 0.]).expand(1, 5, -1).clone(),
        "body_ang_vel_w": torch.zeros(1, 5, 3),
        "body_lin_vel_w": torch.zeros(1, 5, 3),
        "joint_pos": torch.zeros(1, 12),
        "joint_vel": torch.zeros(1, 12),
        "contact_state": torch.zeros(1, 4),
        "reference_base_pos_w": torch.zeros(1, 3),
        "reference_base_quat_w": torch.tensor([[1., 0., 0., 0.]]),
    }
    positions = torch.zeros(1, 4, 3)
    orientations = torch.tensor([1., 0., 0., 0.]).expand(1, 4, -1).clone()

    physical = task.evaluate(
        state, reference, positions, orientations, state.base_contact_force_w)
    predicted = task.evaluate(
        RobotState.from_tensor(state.to_tensor().clone(), 12),
        reference, positions, orientations, state.base_contact_force_w.clone())

    torch.testing.assert_close(physical.current.base_pos_w, predicted.current.base_pos_w)
    torch.testing.assert_close(physical.reference.joint_pos, predicted.reference.joint_pos)
    torch.testing.assert_close(physical.failed, predicted.failed)
    for name in physical.failure_reasons:
        torch.testing.assert_close(
            physical.failure_reasons[name], predicted.failure_reasons[name])
    for name in physical.errors:
        torch.testing.assert_close(physical.errors[name], predicted.errors[name])


@pytest.mark.skipif(
    os.environ.get("TRACKING_GPU_TESTS") != "1",
    reason="explicit CUDA/MuJoCo Warp acceptance test",
)
@pytest.mark.parametrize("parameterized_layout", [False, True])
def test_real_warp_composition_uses_shared_ppo_and_reset_contract(tmp_path, parameterized_layout):
    from omegaconf import OmegaConf

    from rl_infra.config.runtime import ConfigurationError, compose_experiment
    from rl_infra.learning.preflight import preflight
    from rl_infra.learning.runtime.composition import compose_training

    overrides = [
        "experiment=ppo_go2_shared_warp",
        "motion.bundle=assets/motions/go2_stand_10s",
        "train.num_envs=2",
        "train.steps_per_env=2",
        "train.iterations=1",
        "initialization.start_mode=adaptive",
        "network.actor_hidden_dims=[16,16]",
        "network.critic_hidden_dims=[16,16]",
    ]
    if parameterized_layout:
        overrides.extend([
            "model/observation@observation=mimic_history10_future10",
            "observation.future_reference_terms=[reference_joint_pos,reference_base_height]",
            "observation.actor_terms=[torso_ang_vel_b,torso_gravity_b,joint_pos,joint_vel,last_action,reference_base_height,reference_base_lin_vel_b,reference_base_ang_vel_b,reference_gravity_b,reference_joint_pos,reference_yaw_error_sincos,reference_base_position_error_xy,future_reference]",
        ])
    experiment = compose_experiment(".", overrides)
    motion, robot_asset, _, _ = preflight(experiment)
    composition = compose_training(
        experiment.config,
        asset_path=experiment.paths()["sim.robot.mjcf_manifest"],
        motion=motion,
        output_dir=tmp_path,
        robot_asset=robot_asset,
    )
    backend, learner = composition.backend, composition.learner
    try:
        assert composition.task is backend.shared_task
        assert learner.task is backend
        obs = composition.observations
        expected_width = 618 if parameterized_layout else 64
        assert obs["policy"].shape == (2, expected_width)
        assert backend.state_dim == 76
        torch.testing.assert_close(backend.raw, torch.zeros_like(backend.raw))
        torch.testing.assert_close(backend.previous, torch.zeros_like(backend.previous))
        if parameterized_layout:
            state = backend.capture()
            predicted = state.clone()
            predicted[0, 13] += 0.1
            history = backend.observation_history_snapshot()
            saved_history = {name: value.clone() for name, value in history.items()}
            predicted_actor, predicted_critic, advanced = backend.observations(
                predicted, backend.clock(), backend.raw, backend.context_tensor(),
                backend.tracking_rewards, history_state=history,
                advance_history=True, return_history=True,
            )
            assert predicted_actor.shape == obs["policy"].shape
            assert predicted_critic.shape == obs["critic"].shape
            assert not torch.equal(predicted_actor, obs["policy"])
            for name in history:
                torch.testing.assert_close(history[name], saved_history[name])
                assert advanced[name].shape == history[name].shape

        row = backend.clip_starts[backend.clip_ids] + backend.start_frames
        expected_q = backend.reference["joint_pos"][row]
        assert backend.mapping.names == tuple(experiment.config.robot.joint_names)
        torch.testing.assert_close(backend.qpos[:, backend.qi], expected_q, atol=1e-6, rtol=0)
        physical = backend._named_physical_state()
        torch.testing.assert_close(
            physical.root_position_w,
            backend.reference["body_pos_w"][row, backend.base_index],
            atol=1e-6, rtol=0)
        torch.testing.assert_close(
            physical.root_orientation_wxyz,
            backend.reference["body_quat_w"][row, backend.base_index],
            atol=1e-6, rtol=0)
        torch.testing.assert_close(
            physical.root_linear_velocity_w,
            backend.reference["body_lin_vel_w"][row, backend.base_index],
            atol=1e-6, rtol=0)
        torch.testing.assert_close(
            physical.root_angular_velocity_w,
            backend.reference["body_ang_vel_w"][row, backend.base_index],
            atol=1e-6, rtol=0)
        expected_target = backend._reset_action_target(expected_q)
        torch.testing.assert_close(backend.ctrl[:, backend.ai], expected_target)

        rollout = []
        parameters_before = {
            name: value.detach().clone()
            for name, value in learner.actor.named_parameters()
        }
        for _ in range(2):
            actor, critic = obs["policy"].clone(), obs["critic"].clone()
            action, logp = learner.act(actor)
            obs, reward, terminated, _, extra = backend.step(action)
            rollout.append({
                "actor": actor, "critic": critic, "action": action, "logp": logp,
                "reward": reward, "next_critic": extra["next_critic"],
                "terminated": terminated, "ended": extra["ended"],
            })
        learner.ppo(rollout)
        assert learner.actor_updates > 0 and learner.critic_updates > 0
        assert any(
            not torch.equal(parameters_before[name], value)
            for name, value in learner.actor.named_parameters()
        )

        # Force a real terminal step: reset must not erase caller-owned rollout labels.
        backend.elapsed_steps.fill_(100000)
        sampler_before_terminal = backend.adaptive_sampler.counts.clone()
        terminal_action = torch.full_like(backend.raw, 0.25)
        expected_action = terminal_action.clone()
        _, _, _, _, terminal_extra = backend.step(terminal_action)
        assert terminal_extra["ended"].all()
        assert (terminal_extra["clock"][:, 2] >= backend.max_episode_steps).all()
        assert not torch.equal(sampler_before_terminal, backend.adaptive_sampler.counts)
        torch.testing.assert_close(terminal_action, expected_action)
        torch.testing.assert_close(backend.previous, torch.zeros_like(backend.previous))
        torch.testing.assert_close(backend.elapsed_steps, torch.zeros_like(backend.elapsed_steps))
        torch.testing.assert_close(backend.episode_steps, torch.zeros_like(backend.episode_steps))

        backend.reset()
        torch.testing.assert_close(backend.raw, torch.zeros_like(backend.raw))
        torch.testing.assert_close(backend.previous, torch.zeros_like(backend.previous))
        row = backend.clip_starts[backend.clip_ids] + backend.start_frames
        torch.testing.assert_close(backend.qpos[:, backend.qi], backend.reference["joint_pos"][row])

        unsupported = OmegaConf.create(OmegaConf.to_container(experiment.config, resolve=True))
        unsupported.randomization.enabled = True
        from rl_infra.learning.runtime.composition import preflight_training
        with pytest.raises(ValueError, match="does not support selected capabilities"):
            preflight_training(unsupported)
    finally:
        backend.close()


@pytest.mark.skipif(
    os.environ.get("TRACKING_GPU_TESTS") != "1",
    reason="explicit CUDA/MuJoCo Warp acceptance test",
)
def test_real_warp_partial_reset_indexes_subset_local_action_targets(tmp_path):
    from rl_infra.config.runtime import compose_experiment
    from rl_infra.learning.preflight import preflight
    from rl_infra.learning.runtime.composition import compose_training

    experiment = compose_experiment(".", [
        "experiment=ppo_go2_shared_warp",
        "motion.bundle=assets/motions/go2_stand_10s",
        "train.num_envs=4",
        "train.steps_per_env=2",
        "network.actor_hidden_dims=[16,16]",
        "network.critic_hidden_dims=[16,16]",
    ])
    motion, robot_asset, _, _ = preflight(experiment)
    composition = compose_training(
        experiment.config,
        asset_path=experiment.paths()["sim.robot.mjcf_manifest"],
        motion=motion,
        output_dir=tmp_path,
        robot_asset=robot_asset,
    )
    backend = composition.backend
    try:
        ids = torch.tensor([2, 3], device=experiment.config.machine.device)
        backend._reset_ids(ids)
        torch.cuda.synchronize()

        rows = backend.clip_starts[backend.clip_ids[ids]] + backend.start_frames[ids]
        reference_q = backend.reference["joint_pos"][rows]
        expected_target = backend._reset_action_target(reference_q)
        torch.testing.assert_close(
            backend.ctrl[ids[:, None], backend.ai], expected_target)
        torch.testing.assert_close(
            backend.raw[ids], torch.zeros_like(backend.raw[ids]))
    finally:
        backend.close()


@pytest.mark.skipif(
    os.environ.get("TRACKING_GPU_TESTS") != "1",
    reason="explicit CUDA/MuJoCo Warp physical-randomization acceptance test",
)
def test_real_warp_applies_shared_physical_sample_per_environment_and_resamples_on_reset(tmp_path):
    from rl_infra.config.runtime import compose_experiment
    from rl_infra.learning.dr.physical import PhysicalRandomizationSample
    from rl_infra.learning.preflight import preflight
    from rl_infra.learning.runtime.composition import compose_training

    experiment = compose_experiment(".", [
        "experiment=ppo_go2_shared_warp",
        "motion.bundle=assets/motions/go2_stand_10s",
        "train.num_envs=3",
        "train.steps_per_env=4",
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
    motion, robot_asset, _, _ = preflight(experiment)
    composition = compose_training(
        experiment.config,
        asset_path=experiment.paths()["sim.robot.mjcf_manifest"],
        motion=motion,
        output_dir=tmp_path,
        robot_asset=robot_asset,
    )
    backend = composition.backend
    try:
        ids = torch.tensor([0, 2], device=backend.device)
        before = backend.physical_randomization_state()
        sample = PhysicalRandomizationSample(
            body_names=backend.canonical_body_names,
            mass_scale=torch.stack((
                torch.full((len(backend.canonical_body_names),), 1.15, device=backend.device),
                torch.full((len(backend.canonical_body_names),), 0.85, device=backend.device),
            )),
            com_offset_m=torch.tensor(
                [[0.012, 0.0, 0.0], [-0.018, 0.0, 0.0]],
                device=backend.device,
            ),
            stiffness_scale=torch.stack((
                torch.full((backend.n,), 1.1, device=backend.device),
                torch.full((backend.n,), 0.9, device=backend.device),
            )),
            damping_scale=torch.stack((
                torch.full((backend.n,), 0.8, device=backend.device),
                torch.full((backend.n,), 1.2, device=backend.device),
            )),
        )
        backend.apply_physical_randomization(ids, sample)
        after = backend.physical_randomization_state()

        mass_mask = after["mass_kg"][2] > 0
        torch.testing.assert_close(
            after["mass_kg"][0][mass_mask] / after["mass_kg"][2][mass_mask],
            torch.full_like(after["mass_kg"][0][mass_mask], 1.15 / 0.85),
            rtol=1e-5, atol=1e-6,
        )
        inertia_mask = after["inertia_kg_m2"][2] > 0
        torch.testing.assert_close(
            after["inertia_kg_m2"][0][inertia_mask]
            / after["inertia_kg_m2"][2][inertia_mask],
            torch.full_like(
                after["inertia_kg_m2"][0][inertia_mask], 1.15 / 0.85),
            rtol=1e-5, atol=1e-7,
        )
        torch.testing.assert_close(
            after["base_com_offset_m"][[0, 2]],
            sample.com_offset_m,
            rtol=1e-5, atol=1e-6,
        )
        torch.testing.assert_close(
            after["stiffness_nm_rad"][0] / after["stiffness_nm_rad"][2],
            torch.full_like(after["stiffness_nm_rad"][0], 1.1 / 0.9),
            rtol=1e-6, atol=1e-6,
        )
        torch.testing.assert_close(
            after["damping_nm_s_rad"][0] / after["damping_nm_s_rad"][2],
            torch.full_like(after["damping_nm_s_rad"][0], 0.8 / 1.2),
            rtol=1e-6, atol=1e-6,
        )
        for name in after:
            torch.testing.assert_close(after[name][1], before[name][1])

        prior_reset = after["mass_kg"][0].clone()
        backend.reset()
        torch.cuda.synchronize()
        reset_state = backend.physical_randomization_state()
        assert not torch.equal(reset_state["mass_kg"][0], prior_reset)
    finally:
        backend.close()
