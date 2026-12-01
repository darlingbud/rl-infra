"""Public behavior checks for lifecycle-independent batched reference queries."""

import numpy as np
import pytest
import torch

from rl_infra.motion import MotionLibrary, ReferenceMotion


def _motion_library(tmp_path):
    paths = []
    for index, (frame_count, offset) in enumerate(((3, 0.0), (4, 100.0))):
        joint_pos = np.arange(frame_count * 2, dtype=np.float32).reshape(frame_count, 2)
        body_pos = np.zeros((frame_count, 1, 3), dtype=np.float32)
        body_pos[:, 0, 0] = np.arange(frame_count, dtype=np.float32) + offset
        path = tmp_path / f"motion-{index}.npz"
        np.savez(
            path,
            joint_names=np.array(["hip", "knee"], dtype=np.str_),
            joint_pos=joint_pos,
            joint_vel=joint_pos + 1,
            body_names=np.array(["root"], dtype=np.str_),
            body_pos_w=body_pos,
            body_quat_w=np.tile(
                np.array([1, 0, 0, 0], dtype=np.float32), (frame_count, 1, 1)
            ),
            body_lin_vel_w=np.zeros((frame_count, 1, 3), dtype=np.float32),
            body_ang_vel_w=np.zeros((frame_count, 1, 3), dtype=np.float32),
            timestamps=np.arange(frame_count, dtype=np.float64) / 50.0,
            fps=np.array(50.0, dtype=np.float64),
        )
        paths.append(path)
    return MotionLibrary.from_paths(
        paths, ["hip", "knee"], ["root"], root_body_name="root"
    )


def test_reference_queries_are_independent_of_episode_lifecycle(tmp_path):
    motion = ReferenceMotion(_motion_library(tmp_path), device="cpu")
    trajectories = torch.tensor([1, 0])
    frames = torch.tensor([3, 2])

    reference = motion.read(trajectories, frames)
    future = motion.read_future(trajectories, frames, frame_count=2)
    repeated = motion.read(trajectories, frames)

    assert reference.frame_index.tolist() == [3, 2]
    np.testing.assert_array_equal(reference.joint_pos.cpu(), [[6.0, 7.0], [4.0, 5.0]])
    assert future.frame_index.tolist() == [[3, 3], [2, 2]]
    np.testing.assert_array_equal(
        future.joint_pos.cpu(),
        [[[6.0, 7.0], [6.0, 7.0]], [[4.0, 5.0], [4.0, 5.0]]],
    )
    torch.testing.assert_close(repeated.joint_pos, reference.joint_pos)


def test_reference_queries_reject_fractional_frame_indices(tmp_path):
    motion = ReferenceMotion(_motion_library(tmp_path), device="cpu")

    with pytest.raises(TypeError, match="indices must be integers"):
        motion.read([0], [1.5])
