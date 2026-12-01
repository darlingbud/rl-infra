"""Public behavior checks for loading and reading reference trajectories."""

import hashlib

import numpy as np
import pytest

from rl_infra.motion import MotionLibrary


def motion_arrays():
    return {
        "joint_names": np.array(["hip", "knee"], dtype=np.str_),
        "joint_pos": np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
        "joint_vel": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        "body_names": np.array(["root", "foot"], dtype=np.str_),
        "body_pos_w": np.array(
            [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]],
            dtype=np.float32,
        ),
        "body_quat_w": np.array(
            [[[1, 0, 0, 0], [1, 0, 0, 0]], [[1, 0, 0, 0], [1, 0, 0, 0]]],
            dtype=np.float32,
        ),
        "body_lin_vel_w": np.zeros((2, 2, 3), dtype=np.float32),
        "body_ang_vel_w": np.zeros((2, 2, 3), dtype=np.float32),
        "timestamps": np.array([0.0, 0.02], dtype=np.float64),
        "fps": np.array(50.0, dtype=np.float64),
    }


def write_motion(path, **updates):
    arrays = motion_arrays()
    arrays.update(updates)
    np.savez(path, **arrays)


def test_loads_path_list_and_reads_reference_frame(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    first /= "motion.npz"
    second /= "motion.npz"
    write_motion(first)
    write_motion(second)

    motions = MotionLibrary.from_paths(
        paths=[first, second],
        joint_names=["hip", "knee"],
        body_names=["root", "foot"],
        root_body_name="root",
    )
    reference = motions[1].reference_at(1)

    assert len(motions) == 2
    np.testing.assert_array_equal(
        reference.joint_pos, np.array([0.3, 0.4], dtype=np.float32)
    )
    np.testing.assert_array_equal(reference.root_pos_w, [7, 8, 9])


def test_maps_joint_and_body_states_by_name_and_selects_explicit_root(tmp_path):
    motion_path = tmp_path / "permuted.npz"
    np.savez(
        motion_path,
        joint_names=np.array(["knee", "hip"], dtype=np.str_),
        joint_pos=np.array([[0.2, 0.1], [0.4, 0.3]], dtype=np.float32),
        joint_vel=np.array([[2.0, 1.0], [4.0, 3.0]], dtype=np.float32),
        body_names=np.array(["foot", "torso", "pelvis"], dtype=np.str_),
        body_pos_w=np.array(
            [[[4, 5, 6], [7, 8, 9], [1, 2, 3]], [[5, 6, 7], [8, 9, 10], [2, 3, 4]]],
            dtype=np.float32,
        ),
        body_quat_w=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (2, 3, 1)),
        body_lin_vel_w=np.array(
            [[[4, 5, 6], [7, 8, 9], [1, 2, 3]], [[5, 6, 7], [8, 9, 10], [2, 3, 4]]],
            dtype=np.float32,
        ),
        body_ang_vel_w=np.zeros((2, 3, 3), dtype=np.float32),
        timestamps=np.array([0.0, 0.02], dtype=np.float64),
        fps=np.array(50.0, dtype=np.float64),
    )

    trajectory = MotionLibrary.from_paths(
        paths=[motion_path],
        joint_names=["hip", "knee"],
        body_names=["pelvis", "foot", "torso"],
        root_body_name="pelvis",
    )[0]
    reference = trajectory.reference_at(1)

    np.testing.assert_array_equal(
        reference.joint_pos, np.array([0.3, 0.4], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        reference.body_pos_w,
        np.array([[2, 3, 4], [5, 6, 7], [8, 9, 10]], dtype=np.float32),
    )
    np.testing.assert_array_equal(reference.root_pos_w, [2, 3, 4])


def test_rejects_motion_sampled_at_a_different_frequency(tmp_path):
    motion_path = tmp_path / "wrong-fps.npz"
    write_motion(motion_path, fps=np.array(60.0, dtype=np.float64))

    with pytest.raises(ValueError, match="fps"):
        MotionLibrary.from_paths(
            paths=[motion_path],
            joint_names=["hip", "knee"],
            body_names=["root", "foot"],
            root_body_name="root",
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("joint_pos", np.zeros((2, 1), dtype=np.float32), "joint_pos shape"),
        ("joint_vel", np.zeros((2, 2), dtype=np.float64), "joint_vel dtype"),
        (
            "timestamps",
            np.array([0.0, 0.021], dtype=np.float64),
            "timestamps must equal",
        ),
        (
            "joint_vel",
            np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32),
            "joint_vel must contain only finite",
        ),
        (
            "body_quat_w",
            np.zeros((2, 2, 4), dtype=np.float32),
            "unit quaternions",
        ),
        (
            "joint_names",
            np.array(["hip", "hip"], dtype=np.str_),
            "unique",
        ),
    ],
)
def test_rejects_npz_data_outside_contract(tmp_path, field, value, message):
    motion_path = tmp_path / f"invalid-{field}.npz"
    write_motion(motion_path, **{field: value})

    with pytest.raises(ValueError, match=message):
        MotionLibrary.from_paths(
            paths=[motion_path],
            joint_names=["hip", "knee"],
            body_names=["root", "foot"],
            root_body_name="root",
        )


def test_rejects_missing_required_field(tmp_path):
    motion_path = tmp_path / "missing-field.npz"
    arrays = motion_arrays()
    del arrays["body_ang_vel_w"]
    np.savez(motion_path, **arrays)

    with pytest.raises(ValueError, match="missing required fields.*body_ang_vel_w"):
        MotionLibrary.from_paths(
            paths=[motion_path],
            joint_names=["hip", "knee"],
            body_names=["root", "foot"],
            root_body_name="root",
        )


def test_checks_optional_motion_sha256_sidecar(tmp_path):
    motion_dir = tmp_path / "with-checksum"
    motion_dir.mkdir()
    motion_path = motion_dir / "motion.npz"
    write_motion(motion_path)
    checksum_path = motion_dir / "motion.sha256"
    checksum_path.write_text(
        hashlib.sha256(motion_path.read_bytes()).hexdigest() + "\n", encoding="utf-8"
    )

    trajectory = MotionLibrary.from_paths(
        paths=[motion_dir],
        joint_names=["hip", "knee"],
        body_names=["root", "foot"],
        root_body_name="root",
    )[0]
    np.testing.assert_array_equal(
        trajectory.reference_at(1).joint_pos,
        np.array([0.3, 0.4], dtype=np.float32),
    )

    checksum_path.write_text("0" * 64, encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 does not match"):
        MotionLibrary.from_paths(
            paths=[motion_dir],
            joint_names=["hip", "knee"],
            body_names=["root", "foot"],
            root_body_name="root",
        )


def test_malformed_timestamp_shape_is_rejected_as_contract_error(tmp_path):
    motion_path = tmp_path / "scalar-timestamp.npz"
    write_motion(motion_path, timestamps=np.array(0.0, dtype=np.float64))

    with pytest.raises(ValueError, match="timestamps shape"):
        MotionLibrary.from_paths(
            paths=[motion_path],
            joint_names=["hip", "knee"],
            body_names=["root", "foot"],
            root_body_name="root",
        )


def test_missing_contact_labels_remain_missing_and_can_be_required_explicitly(
    tmp_path,
):
    motion_path = tmp_path / "no-contact.npz"
    write_motion(motion_path)
    trajectory = MotionLibrary.from_paths(
        paths=[motion_path],
        joint_names=["hip", "knee"],
        body_names=["root", "foot"],
        root_body_name="root",
    )[0]

    assert not trajectory.has_contact_state
    assert trajectory.reference_at(0).contact_state is None
    with pytest.raises(ValueError, match="contact_state is not available"):
        trajectory.require_contact_state()


def test_rejects_invalid_contact_data(tmp_path):
    motion_path = tmp_path / "invalid-contact.npz"
    write_motion(
        motion_path,
        contact_names=np.array(["left", "right"], dtype=np.str_),
        contact_state=np.array([[0, 1], [1, 2]], dtype=np.int8),
    )

    with pytest.raises(ValueError, match="contact_state values must be 0 or 1"):
        MotionLibrary.from_paths(
            paths=[motion_path],
            joint_names=["hip", "knee"],
            body_names=["root", "foot"],
            root_body_name="root",
        )


def test_rejects_reference_frame_outside_trajectory(tmp_path):
    motion_path = tmp_path / "valid.npz"
    write_motion(motion_path)
    trajectory = MotionLibrary.from_paths(
        paths=[motion_path],
        joint_names=["hip", "knee"],
        body_names=["root", "foot"],
        root_body_name="root",
    )[0]

    with pytest.raises(IndexError, match="outside trajectory bounds"):
        trajectory.reference_at(2)
    with pytest.raises(IndexError, match="outside trajectory bounds"):
        trajectory.reference_at(-1)


def test_rejects_object_array_in_extra_field(tmp_path):
    motion_path = tmp_path / "motion.npz"
    write_motion(motion_path, extra=np.array([{}], dtype=object))
    with pytest.raises(ValueError, match="invalid NPZ data"):
        MotionLibrary.from_paths(
            paths=[motion_path],
            joint_names=["hip", "knee"],
            body_names=["root", "foot"],
            root_body_name="root",
        )
