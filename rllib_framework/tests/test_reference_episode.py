"""Public behavior checks for independent reference episode execution."""

import numpy as np
import pytest
import torch

from rl_infra.motion import MotionLibrary, ReferenceEpisodeRunner, ResetPerturbation


def write_motion(path, frame_count, offset=0.0):
    joints = np.arange(frame_count * 2, dtype=np.float32).reshape(frame_count, 2)
    positions = np.zeros((frame_count, 1, 3), dtype=np.float32)
    positions[:, 0, 0] = np.arange(frame_count, dtype=np.float32) + offset
    np.savez(
        path,
        joint_names=np.array(["hip", "knee"], dtype=np.str_),
        joint_pos=joints,
        joint_vel=joints + 1,
        body_names=np.array(["root"], dtype=np.str_),
        body_pos_w=positions,
        body_quat_w=np.tile(
            np.array([1, 0, 0, 0], dtype=np.float32), (frame_count, 1, 1)
        ),
        body_lin_vel_w=np.zeros((frame_count, 1, 3), dtype=np.float32),
        body_ang_vel_w=np.zeros((frame_count, 1, 3), dtype=np.float32),
        timestamps=np.arange(frame_count, dtype=np.float64) / 50.0,
        fps=np.array(50.0, dtype=np.float64),
    )


def motion_library(tmp_path, specs):
    paths = []
    for index, (frame_count, offset) in enumerate(specs):
        path = tmp_path / f"motion-{index}.npz"
        write_motion(path, frame_count, offset)
        paths.append(path)
    return MotionLibrary.from_paths(
        paths, ["hip", "knee"], ["root"], root_body_name="root"
    )


def test_uniform_bins_sample_only_valid_frames_and_preserve_tail_bin(tmp_path):

    motions = motion_library(tmp_path, [(13, 0.0), (2, 100.0)])
    runner = ReferenceEpisodeRunner(motions, bin_frames=5, seed=7)

    samples = runner.sample_starts(20_000)

    assert set(samples.trajectory_index.unique().tolist()) == {0, 1}
    assert set(samples.frame_index.unique().tolist()) <= set(range(12)) | {0}
    buckets = samples.bucket_index.bincount(minlength=4).float() / len(
        samples.frame_index
    )
    assert buckets.tolist() == pytest.approx([0.25] * 4, abs=0.02)
    assert (samples.frame_index[samples.trajectory_index == 0] <= 11).all()
    assert (samples.frame_index[samples.trajectory_index == 1] == 0).all()


def test_reference_runner_rejects_non_50_hz_control(tmp_path):

    with pytest.raises(ValueError, match="control_hz must equal 50.0"):
        ReferenceEpisodeRunner(
            motion_library(tmp_path, [(2, 0.0)]),
            control_hz=60.0,
        )


def test_two_frame_episode_keeps_last_frame_and_pads_future_window(tmp_path):

    runner = ReferenceEpisodeRunner(
        motion_library(tmp_path, [(2, 0.0)]),
        future_frames=3,
        max_episode_seconds=10.0,
        seed=3,
    )
    reset = runner.reset([0])

    assert reset.start_frame.tolist() == [0]
    np.testing.assert_array_equal(reset.reference.joint_pos.cpu(), [[0.0, 1.0]])
    np.testing.assert_array_equal(
        reset.future_reference.joint_pos.cpu(),
        [[[2.0, 3.0], [2.0, 3.0], [2.0, 3.0]]],
    )

    outcome = runner.advance([0], robot_observations=["backend-observation"])

    assert outcome.terminated.tolist() == [True]
    assert outcome.truncated.tolist() == [False]
    np.testing.assert_array_equal(outcome.final_reference.joint_pos.cpu(), [[2, 3]])
    assert outcome.final_robot_observations == ("backend-observation",)
    with pytest.raises(ValueError, match="active episodes"):
        runner.advance([0])


def test_long_episode_truncates_at_configured_50_hz_limit(tmp_path):

    runner = ReferenceEpisodeRunner(
        motion_library(tmp_path, [(100, 0.0)]),
        max_episode_seconds=0.02,
        seed=13,
    )
    reset = runner.reset([0])
    assert reset.start_frame.item() < 98

    outcome = runner.advance([0], robot_observations=["final-robot-state"])

    assert outcome.terminated.tolist() == [False]
    assert outcome.truncated.tolist() == [True]
    assert outcome.frame_index.tolist() == [reset.start_frame.item() + 1]
    assert outcome.final_robot_observations == ("final-robot-state",)


def test_default_episode_limit_is_ten_seconds_at_50_hz(tmp_path):

    runner = ReferenceEpisodeRunner(
        motion_library(tmp_path, [(5_000, 0.0)]),
        seed=23,
    )
    reset = runner.reset([0])
    assert reset.start_frame.item() + 500 < 4_999

    for _ in range(499):
        outcome = runner.advance([0])
        assert not outcome.done.item()
    outcome = runner.advance([0], robot_observations=["final-robot-state"])

    assert outcome.truncated.tolist() == [True]
    assert outcome.terminated.tolist() == [False]
    assert outcome.frame_index.item() == reset.start_frame.item() + 500
    assert outcome.final_robot_observations == ("final-robot-state",)


def test_completion_and_timeout_keep_both_boundary_flags(tmp_path):

    runner = ReferenceEpisodeRunner(
        motion_library(tmp_path, [(2, 0.0)]),
        max_episode_seconds=0.02,
        seed=3,
    )

    reset = runner.reset([0])
    assert reset.start_frame.item() == 0
    outcome = runner.advance([0], robot_observations=["final-robot-state"])

    assert outcome.terminated.tolist() == [True]
    assert outcome.truncated.tolist() == [True]
    assert outcome.completed.tolist() == [True]
    assert outcome.should_bootstrap.tolist() == [False]
    assert outcome.done.tolist() == [True]
    assert outcome.final_robot_observations == ("final-robot-state",)


def test_early_failure_terminates_and_never_bootstraps(tmp_path):
    runner = ReferenceEpisodeRunner(
        motion_library(tmp_path, [(100, 0.0)]),
        max_episode_seconds=10.0,
        seed=17,
    )
    runner.reset([0])

    outcome = runner.advance(
        [0],
        actions=torch.tensor([[1.0, -1.0]]),
        rewards=torch.tensor([0.75]),
        failure_reasons={"base_contact": torch.tensor([True])},
        robot_observations=["failed-final-robot-state"],
    )

    assert outcome.terminated.tolist() == [True]
    assert outcome.truncated.tolist() == [False]
    assert outcome.failure_reasons["base_contact"].tolist() == [True]
    assert outcome.should_bootstrap.tolist() == [False]
    assert outcome.final_robot_observations == ("failed-final-robot-state",)

    runner.reset([0])

    assert runner.memory.steps.tolist() == [0]
    assert runner.memory.previous_reward.tolist() == [0.0]
    assert runner.memory.reward_sum.tolist() == [0.0]
    assert runner.memory.previous_action.tolist() == [[0.0, 0.0]]


def test_timeout_without_failure_bootstraps_from_final_robot_observation(tmp_path):
    runner = ReferenceEpisodeRunner(
        motion_library(tmp_path, [(100, 0.0)]),
        max_episode_seconds=0.02,
        seed=19,
    )
    runner.reset([0])

    outcome = runner.advance(
        [0],
        failure_reasons={"base_contact": torch.tensor([False])},
        robot_observations=["timeout-final-robot-state"],
    )

    assert outcome.terminated.tolist() == [False]
    assert outcome.truncated.tolist() == [True]
    assert outcome.should_bootstrap.tolist() == [True]
    assert outcome.final_robot_observations == ("timeout-final-robot-state",)


def test_failure_and_timeout_overlap_without_bootstrap(tmp_path):
    runner = ReferenceEpisodeRunner(
        motion_library(tmp_path, [(100, 0.0)]),
        max_episode_seconds=0.02,
        seed=29,
    )
    runner.reset([0])

    outcome = runner.advance(
        [0],
        failure_reasons={"base_speed": torch.tensor([True])},
        robot_observations=["failed-timeout-final-observation"],
    )

    assert outcome.terminated.tolist() == [True]
    assert outcome.truncated.tolist() == [True]
    assert outcome.completed.tolist() == [False]
    assert outcome.failure_reasons["base_speed"].tolist() == [True]
    assert outcome.should_bootstrap.tolist() == [False]
    assert outcome.final_robot_observations == ("failed-timeout-final-observation",)


def test_reset_clears_only_selected_slot_history(tmp_path):

    runner = ReferenceEpisodeRunner(
        motion_library(tmp_path, [(100, 0.0)]),
        num_slots=2,
        seed=4,
    )
    reset = runner.reset([0, 1])
    runner.advance(
        [0, 1],
        actions=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        rewards=torch.tensor([5.0, 6.0]),
    )

    runner.reset([0])

    assert runner.memory.steps.tolist() == [0, 1]
    assert runner.memory.previous_reward.tolist() == [0.0, 6.0]
    assert runner.memory.reward_sum.tolist() == [0.0, 6.0]
    np.testing.assert_array_equal(
        runner.memory.previous_action.cpu(), [[0.0, 0.0], [3.0, 4.0]]
    )
    next_slot_one = runner.advance([1])
    assert next_slot_one.frame_index.item() == reset.start_frame[1].item() + 2


def test_enabled_reference_reset_perturbation_changes_only_initial_robot_state(
    tmp_path,
):

    runner = ReferenceEpisodeRunner(
        motion_library(tmp_path, [(100, 0.0)]),
        reset_perturbation=ResetPerturbation(
            enabled=True,
            root_position_half_m=(0.2, 0.0, 0.0),
            root_rotation_half_rad=(0.1, 0.1, 0.1),
            root_linear_velocity_half_m_s=(0.5, 0.5, 0.2),
            root_angular_velocity_half_rad_s=(0.2, 0.2, 0.2),
            joint_position_half_rad=0.1,
        ),
        seed=11,
    )

    reset = runner.reset([0])
    initial = reset.initial_robot_state

    expected_frame = reset.start_frame.to(torch.float32)
    torch.testing.assert_close(reset.reference.body_pos_w[:, 0, 0], expected_frame)
    torch.testing.assert_close(
        reset.reference.joint_pos,
        torch.stack((2 * expected_frame, 2 * expected_frame + 1), dim=-1),
    )
    assert torch.equal(reset.reference.joint_vel, initial.joint_vel)
    position_delta = initial.root_pos_w - reset.reference.body_pos_w[:, 0]
    assert (position_delta.abs() <= 0.2).all()
    assert torch.equal(position_delta[:, 1:], torch.zeros((1, 2)))
    assert ((initial.joint_pos - reset.reference.joint_pos).abs() <= 0.1).all()
    assert (
        (initial.root_lin_vel_w - reset.reference.body_lin_vel_w[:, 0]).abs()
        <= torch.tensor([0.5, 0.5, 0.2])
    ).all()
    assert (
        (initial.root_ang_vel_w - reset.reference.body_ang_vel_w[:, 0]).abs() <= 0.2
    ).all()
    torch.testing.assert_close(
        torch.linalg.vector_norm(initial.root_quat_w, dim=-1),
        torch.ones((1,)),
    )
    assert not torch.equal(initial.root_quat_w, reset.reference.body_quat_w[:, 0])
