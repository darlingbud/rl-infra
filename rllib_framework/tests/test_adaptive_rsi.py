"""Public behavior checks for adaptive reference start sampling."""

import math

import numpy as np
import pytest
import torch

from rl_infra.motion import AdaptiveRSISampler, MotionLibrary, ReferenceEpisodeRunner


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


def test_adaptive_sampler_defaults_preserve_tail_buckets_and_valid_starts(tmp_path):
    sampler = AdaptiveRSISampler(motion_library(tmp_path, [(13, 0.0), (2, 100.0)]))

    samples = sampler.sample_starts(20_000)

    assert sampler.mode == "adaptive"
    assert sampler.bin_frames == 5
    assert sampler.ema_alpha == pytest.approx(0.005)
    assert sampler.base_temperature == pytest.approx(1.0)
    assert sampler.uniform_mix == pytest.approx(0.15)
    assert sampler.bucket_count == 4
    assert set(samples.trajectory_index.unique().tolist()) == {0, 1}
    assert (samples.frame_index[samples.trajectory_index == 0] <= 11).all()
    assert (samples.frame_index[samples.trajectory_index == 1] == 0).all()
    probabilities = sampler.bucket_probabilities()
    assert probabilities.tolist() == pytest.approx([0.25] * 4)


def test_early_failure_scores_only_executed_similarity_over_available_steps(tmp_path):
    runner = ReferenceEpisodeRunner(
        motion_library(tmp_path, [(8, 0.0)]),
        bin_frames=1,
        seed=5,
    )
    reset = runner.reset([0])

    outcome = runner.advance(
        [0],
        tracking_similarities=torch.tensor([0.6]),
        failure_reasons={"early_failure": torch.tensor([True])},
    )

    available_steps = 7 - reset.start_frame.item()
    expected_difficulty = 0.005 * (1 - 0.6 / available_steps)
    difficulties = runner.sampler.difficulties
    assert outcome.terminated.tolist() == [True]
    assert difficulties[reset.bucket_index.item()].item() == pytest.approx(
        expected_difficulty
    )
    assert torch.count_nonzero(difficulties).item() == 1


def test_episode_with_missing_transition_similarity_does_not_update_rsi(tmp_path):
    runner = ReferenceEpisodeRunner(
        motion_library(tmp_path, [(100, 0.0)]),
        max_episode_seconds=0.04,
        seed=7,
    )
    runner.reset([0])
    runner.advance([0], tracking_similarities=torch.tensor([0.4]))

    outcome = runner.advance([0])

    assert outcome.truncated.tolist() == [True]
    assert torch.count_nonzero(runner.sampler.difficulties).item() == 0


def test_adaptive_probabilities_use_legacy_temperature_and_batch_mean_ema(tmp_path):
    sampler = AdaptiveRSISampler(
        motion_library(tmp_path, [(8, 0.0)]),
        bin_frames=1,
        ema_alpha=0.5,
    )

    sampler.update_scores(
        torch.tensor([1, 1, 2]),
        torch.tensor([1.0, 0.0, 0.5]),
    )

    difficulties = sampler.difficulties
    torch.testing.assert_close(
        difficulties,
        torch.tensor([0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64),
    )
    temperature = 1 / math.log(8)
    high = math.exp(0.25 / temperature)
    low = math.exp(0.0 / temperature)
    softmax_bucket_1 = high / (2 * high + 5 * low)
    expected_bucket_1 = 0.85 * softmax_bucket_1 + 0.15 / 7
    assert sampler.temperature == pytest.approx(temperature)
    assert sampler.bucket_probabilities()[1].item() == pytest.approx(expected_bucket_1)
    assert (sampler.bucket_probabilities() >= 0.15 / 7).all()


def test_uniform_mode_ignores_updated_difficulty_for_sampling(tmp_path):
    sampler = AdaptiveRSISampler(
        motion_library(tmp_path, [(8, 0.0)]),
        mode="uniform",
        bin_frames=1,
        ema_alpha=1.0,
    )

    sampler.update_scores(torch.tensor([0]), torch.tensor([0.0]))

    assert sampler.difficulties[0].item() == 1.0
    assert sampler.bucket_probabilities().tolist() == pytest.approx([1 / 7] * 7)


def test_sampler_restores_difficulty_and_exact_next_sample_sequence(tmp_path):
    motions = motion_library(tmp_path, [(8, 0.0), (6, 20.0)])
    saved = AdaptiveRSISampler(motions, seed=13)
    saved.sample_starts(17)
    saved.update_scores(torch.tensor([1, 1]), torch.tensor([0.2, 0.8]))
    state = saved.state_dict()
    expected_next = saved.sample_starts(100)

    restored = AdaptiveRSISampler(motions, seed=99)
    restored.load_state_dict(state)
    actual_next = restored.sample_starts(100)

    torch.testing.assert_close(restored.difficulties, saved.difficulties)
    torch.testing.assert_close(
        actual_next.trajectory_index, expected_next.trajectory_index
    )
    torch.testing.assert_close(actual_next.frame_index, expected_next.frame_index)
    torch.testing.assert_close(actual_next.bucket_index, expected_next.bucket_index)


def test_sampler_restore_rejects_changed_trajectory_order_or_binning(tmp_path):
    first = motion_library(tmp_path, [(8, 0.0), (6, 20.0)])
    state = AdaptiveRSISampler(first, seed=1).state_dict()
    reordered = motion_library(tmp_path, [(6, 20.0), (8, 0.0)])
    changed = motion_library(tmp_path, [(8, 1.0), (6, 20.0)])

    for incompatible in (
        AdaptiveRSISampler(reordered),
        AdaptiveRSISampler(changed),
        AdaptiveRSISampler(first, bin_frames=4),
    ):
        with pytest.raises(ValueError, match="RSI state"):
            incompatible.load_state_dict(state)


def test_invalid_random_state_does_not_partially_restore_difficulty(tmp_path):
    motions = motion_library(tmp_path, [(8, 0.0)])
    sampler = AdaptiveRSISampler(motions, bin_frames=1, seed=2)
    state = sampler.state_dict()
    state["difficulties"] = torch.full((7,), 0.8, dtype=torch.float64)
    state["rng_state"] = torch.tensor([1], dtype=torch.uint8)

    with pytest.raises(ValueError, match="random generator state"):
        sampler.load_state_dict(state)

    assert torch.count_nonzero(sampler.difficulties).item() == 0
