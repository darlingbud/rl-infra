"""Physical AMP layout, reset history and weighted reference sampling contracts."""

from pathlib import Path

import torch

from rl_infra.learning.amp.multi_turn import (
    DiscObsHistory,
    MotionLibrary,
    compute_disc_obs,
    compute_disc_obs_step,
    quat_from_euler_xyz,
)

BUNDLE = Path(__file__).resolve().parents[2] / 'assets/motions/amp_multi_turn/motion.npz'


def test_heading_frame_retains_position_and_removes_yaw():
    raw = torch.zeros(1, 49)
    raw[:, :3] = torch.tensor([2.0, 3.0, 0.34])
    raw[:, 3:7] = quat_from_euler_xyz(
        torch.zeros(1), torch.zeros(1), torch.full((1,), torch.pi / 2)
    )
    raw[:, 7:31] = torch.arange(24)
    feet = torch.tensor([[2.0, 4.0, 0.0], [1.0, 3.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0]])
    raw[:, 31:43] = feet.flatten()
    raw[:, 43:46] = torch.tensor([0.0, 1.0, 0.0])
    raw[:, 46:49] = torch.tensor([0.0, 0.0, 1.0])
    obs = compute_disc_obs_step(raw)
    assert obs.shape == (1, 49)
    torch.testing.assert_close(obs[:, :3], raw[:, :3])
    torch.testing.assert_close(obs[:, 3:7], torch.tensor([[1.0, 0.0, 0.0, 0.0]]), atol=2e-7, rtol=0)
    torch.testing.assert_close(obs[:, 7:31], raw[:, 7:31])
    torch.testing.assert_close(obs[:, 31:34], torch.tensor([[1.0, 0.0, -0.34]]), atol=2e-7, rtol=0)
    torch.testing.assert_close(obs[:, 43:46], torch.tensor([[1.0, 0.0, 0.0]]), atol=2e-7, rtol=0)
    torch.testing.assert_close(obs[:, 46:49], torch.tensor([[0.0, 0.0, 1.0]]))


def test_reference_sampling_weights_and_boundary_padding():
    lib = MotionLibrary(BUNDLE, [0.3, 1.0, 1.0])
    # Give each clip a distinguishable constant ID and monotonically increasing frame index.
    for i in range(3):
        lib.raws[i] = torch.zeros(299, 49)
        lib.raws[i][:, 0] = i
        lib.raws[i][:, 1] = torch.arange(299)
    torch.manual_seed(314)
    windows = lib.sample_raw_windows(20000, 10)
    ids = windows[:, :, 0]
    assert torch.all(ids == ids[:, :1])
    freqs = torch.bincount(ids[:, 0].long(), minlength=3) / len(ids)
    torch.testing.assert_close(freqs, torch.tensor([0.3, 1.0, 1.0]) / 2.3, atol=0.012, rtol=0)
    indices = windows[:, :, 1]
    expected = (indices[:, -1:] + torch.arange(-9, 1)).clamp_min(0)
    assert torch.equal(indices, expected)
    assert bool((indices[:, 0] == 0).any())


def test_history_is_oldest_first_with_neutral_reset_fill():
    lib = MotionLibrary(BUNDLE, [0.3, 1.0, 1.0])
    history = DiscObsHistory(3, 10)
    history.buffer[:] = lib.neutral_raw
    updated = lib.neutral_raw.expand(3, -1).clone()
    updated[:, 2] += 0.1
    history.push(updated)
    torch.testing.assert_close(history.get()[:, -1], updated)
    torch.testing.assert_close(history.get()[:, 0], lib.neutral_raw.expand(3, -1))
    history.fill_from_demo([1], lib.reset_raw(1, 10))
    assert compute_disc_obs(history.get()).shape == (3, 490)
    torch.testing.assert_close(history.get()[1], lib.neutral_raw.expand(10, -1))
