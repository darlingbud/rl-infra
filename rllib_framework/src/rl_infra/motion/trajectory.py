"""Load and map reference trajectories stored with the project NPZ contract."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

REQUIRED_FIELDS = (
    "joint_names",
    "joint_pos",
    "joint_vel",
    "body_names",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "timestamps",
    "fps",
)


@dataclass(frozen=True)
class ReferenceState:
    """Reference values for one frame, ordered like the requested robot model."""

    frame: int
    timestamp: float
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    body_pos_w: np.ndarray
    body_quat_w: np.ndarray
    body_lin_vel_w: np.ndarray
    body_ang_vel_w: np.ndarray
    root_body_name: str
    root_body_index: int
    contact_state: np.ndarray | None

    @property
    def root_pos_w(self) -> np.ndarray:
        """Return the root body's world position."""
        return self.body_pos_w[self.root_body_index]

    @property
    def root_quat_w(self) -> np.ndarray:
        """Return the root body's world orientation in wxyz order."""
        return self.body_quat_w[self.root_body_index]

    @property
    def root_lin_vel_w(self) -> np.ndarray:
        """Return the root body's world linear velocity."""
        return self.body_lin_vel_w[self.root_body_index]

    @property
    def root_ang_vel_w(self) -> np.ndarray:
        """Return the root body's world angular velocity."""
        return self.body_ang_vel_w[self.root_body_index]


@dataclass(frozen=True)
class Trajectory:
    """A validated trajectory with state arrays mapped to model name order."""

    path: Path
    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    root_body_name: str
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    body_pos_w: np.ndarray
    body_quat_w: np.ndarray
    body_lin_vel_w: np.ndarray
    body_ang_vel_w: np.ndarray
    timestamps: np.ndarray
    contact_names: tuple[str, ...] | None
    contact_state: np.ndarray | None

    @property
    def frame_count(self) -> int:
        """Number of reference frames."""
        return len(self.timestamps)

    @property
    def root_body_index(self) -> int:
        """Index of the explicitly selected root body in model order."""
        return self.body_names.index(self.root_body_name)

    @property
    def has_contact_state(self) -> bool:
        """Whether the source trajectory includes reference contact labels."""
        return self.contact_state is not None

    def require_contact_state(self) -> None:
        """Reject a task that requires contact labels when they are unavailable."""
        if self.contact_state is None:
            raise ValueError(f"{self.path}: reference contact_state is not available")

    def reference_at(self, frame: int) -> ReferenceState:
        """Read one frame; invalid and negative indices are rejected."""
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
            raise TypeError("frame must be an integer")
        if frame < 0 or frame >= self.frame_count:
            raise IndexError(
                f"frame {frame} is outside trajectory bounds [0, {self.frame_count})"
            )
        return ReferenceState(
            frame=int(frame),
            timestamp=float(self.timestamps[frame]),
            joint_pos=self.joint_pos[frame],
            joint_vel=self.joint_vel[frame],
            body_pos_w=self.body_pos_w[frame],
            body_quat_w=self.body_quat_w[frame],
            body_lin_vel_w=self.body_lin_vel_w[frame],
            body_ang_vel_w=self.body_ang_vel_w[frame],
            root_body_name=self.root_body_name,
            root_body_index=self.root_body_index,
            contact_state=(
                None if self.contact_state is None else self.contact_state[frame]
            ),
        )


class MotionLibrary:
    """Load a configured list of trajectories for a robot model."""

    def __init__(self, trajectories: Sequence[Trajectory]):
        if not trajectories:
            raise ValueError("motion.paths must contain at least one trajectory")
        self._trajectories = tuple(trajectories)

    @classmethod
    def from_paths(
        cls,
        paths: Sequence[str | Path],
        joint_names: Sequence[str],
        body_names: Sequence[str],
        root_body_name: str,
    ) -> "MotionLibrary":
        """Load the single `motion.paths` list and map states to model ordering."""
        if isinstance(paths, (str, Path)) or not paths:
            raise ValueError("motion.paths must be a non-empty list of paths")
        model_joints = tuple(joint_names)
        model_bodies = tuple(body_names)
        _validate_model_names(model_joints, "joint")
        _validate_model_names(model_bodies, "body")
        if root_body_name not in model_bodies:
            raise ValueError(f"root body {root_body_name!r} is not in model body_names")

        trajectories = [
            _load_trajectory(Path(path), model_joints, model_bodies, root_body_name)
            for path in paths
        ]
        return cls(trajectories)

    def __len__(self) -> int:
        return len(self._trajectories)

    def __getitem__(self, index: int) -> Trajectory:
        return self._trajectories[index]


def _npz_path(path: Path) -> Path:
    return path / "motion.npz" if path.is_dir() else path


def _load_trajectory(
    path: Path,
    model_joints: tuple[str, ...],
    model_bodies: tuple[str, ...],
    root_body_name: str,
) -> Trajectory:
    npz_path = _npz_path(path)
    _verify_checksum(npz_path)
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            # NPZ entries are lazy: inspect extras too to enforce the file-wide
            # prohibition on object arrays without assigning them semantics.
            for name in archive.files:
                archive[name]
            missing = [field for field in REQUIRED_FIELDS if field not in archive]
            if missing:
                raise ValueError(f"{npz_path}: missing required fields {missing}")
            arrays = {name: archive[name] for name in REQUIRED_FIELDS}
            has_contact_names = "contact_names" in archive
            has_contact_state = "contact_state" in archive
            if has_contact_names:
                arrays["contact_names"] = archive["contact_names"]
            if has_contact_state:
                arrays["contact_state"] = archive["contact_state"]
    except ValueError as exc:
        if str(npz_path) in str(exc):
            raise
        raise ValueError(f"{npz_path}: invalid NPZ data: {exc}") from exc

    source_joints = _validate_names(arrays["joint_names"], "joint_names")
    source_bodies = _validate_names(arrays["body_names"], "body_names")
    if arrays["timestamps"].ndim != 1:
        raise ValueError(f"{npz_path}: timestamps shape must be (T,)")
    frame_count = arrays["timestamps"].shape[0]
    joint_count = len(source_joints)
    body_count = len(source_bodies)
    if frame_count < 2:
        raise ValueError(f"{npz_path}: T must be at least 2")
    if joint_count < 1:
        raise ValueError(f"{npz_path}: J must be at least 1")
    if body_count < 1:
        raise ValueError(f"{npz_path}: B must be at least 1")

    expected_shapes = {
        "joint_pos": (frame_count, joint_count),
        "joint_vel": (frame_count, joint_count),
        "body_pos_w": (frame_count, body_count, 3),
        "body_quat_w": (frame_count, body_count, 4),
        "body_lin_vel_w": (frame_count, body_count, 3),
        "body_ang_vel_w": (frame_count, body_count, 3),
        "timestamps": (frame_count,),
        "fps": (),
    }
    for field, shape in expected_shapes.items():
        dtype = np.float64 if field in ("timestamps", "fps") else np.float32
        _validate_array(arrays[field], field, shape, dtype, npz_path)
    _validate_array(
        arrays["joint_names"], "joint_names", (joint_count,), None, npz_path
    )
    _validate_array(arrays["body_names"], "body_names", (body_count,), None, npz_path)

    numeric_fields = (
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
        "timestamps",
        "fps",
    )
    for field in numeric_fields:
        if not np.isfinite(arrays[field]).all():
            raise ValueError(f"{npz_path}: {field} must contain only finite values")
    if float(arrays["fps"]) != 50.0:
        raise ValueError(f"{npz_path}: fps must equal 50.0")
    timestamps = arrays["timestamps"]
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"{npz_path}: timestamps must be strictly increasing")
    expected_timestamps = np.arange(frame_count, dtype=np.float64) / 50.0
    if np.any(np.abs(timestamps - expected_timestamps) > 1e-8):
        raise ValueError(
            f"{npz_path}: timestamps must equal frame_index / 50.0 within 1e-8 s"
        )
    quaternion_norms = np.linalg.norm(arrays["body_quat_w"].astype(np.float64), axis=-1)
    if np.any(np.abs(quaternion_norms - 1.0) > 1e-5):
        raise ValueError(f"{npz_path}: body_quat_w must contain unit quaternions")

    source_contact_names = None
    if has_contact_names:
        source_contact_names = _validate_names(arrays["contact_names"], "contact_names")
        _validate_array(
            arrays["contact_names"],
            "contact_names",
            (len(source_contact_names),),
            None,
            npz_path,
        )
    contact_state = None
    if has_contact_state:
        if source_contact_names is None:
            raise ValueError(f"{npz_path}: contact_state requires contact_names")
        contact_state = arrays["contact_state"]
        _validate_array(
            contact_state,
            "contact_state",
            (frame_count, len(source_contact_names)),
            np.int8,
            npz_path,
        )
        if not np.isin(contact_state, (0, 1)).all():
            raise ValueError(f"{npz_path}: contact_state values must be 0 or 1")

    joint_order = _name_order(source_joints, model_joints, "joint")
    body_order = _name_order(source_bodies, model_bodies, "body")
    if root_body_name not in source_bodies:
        raise ValueError(
            f"{npz_path}: root body {root_body_name!r} is missing from body_names"
        )
    mapped = {
        name: np.array(arrays[name], copy=True)
        for name in numeric_fields
        if name != "fps"
    }

    mapped["joint_pos"] = mapped["joint_pos"][:, joint_order]
    mapped["joint_vel"] = mapped["joint_vel"][:, joint_order]
    for field in (
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
    ):
        mapped[field] = mapped[field][:, body_order]
    if contact_state is not None:
        contact_state.setflags(write=False)
    for array in mapped.values():
        array.setflags(write=False)

    return Trajectory(
        path=npz_path,
        joint_names=model_joints,
        body_names=model_bodies,
        root_body_name=root_body_name,
        joint_pos=mapped["joint_pos"],
        joint_vel=mapped["joint_vel"],
        body_pos_w=mapped["body_pos_w"],
        body_quat_w=mapped["body_quat_w"],
        body_lin_vel_w=mapped["body_lin_vel_w"],
        body_ang_vel_w=mapped["body_ang_vel_w"],
        timestamps=mapped["timestamps"],
        contact_names=source_contact_names,
        contact_state=contact_state,
    )


def _validate_model_names(names: tuple[str, ...], kind: str) -> None:
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"model {kind}_names must contain non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"model {kind}_names must be unique")


def _validate_names(array: np.ndarray, field: str) -> tuple[str, ...]:
    if array.ndim != 1 or array.dtype.kind != "U":
        raise ValueError(f"{field} must be a one-dimensional NumPy Unicode array")
    names = tuple(str(name) for name in array)
    if not names or any(not name for name in names):
        raise ValueError(f"{field} must contain non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"{field} values must be unique")
    return names


def _validate_array(
    array: np.ndarray,
    field: str,
    shape: tuple[int, ...],
    dtype: type | None,
    path: Path,
) -> None:
    if array.shape != shape:
        raise ValueError(f"{path}: {field} shape must be {shape}, got {array.shape}")
    if dtype is None:
        if array.dtype.kind != "U":
            raise ValueError(f"{path}: {field} dtype must be NumPy Unicode")
    elif array.dtype != np.dtype(dtype):
        raise ValueError(
            f"{path}: {field} dtype must be {np.dtype(dtype)}, got {array.dtype}"
        )


def _verify_checksum(npz_path: Path) -> None:
    checksum_path = npz_path.with_name("motion.sha256")
    if not checksum_path.exists():
        return
    try:
        expected = checksum_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"{checksum_path}: invalid SHA256 sidecar") from exc
    if expected.endswith("\n"):
        expected = expected[:-1]
    if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError(
            f"{checksum_path}: expected 64 lowercase hexadecimal characters"
        )
    actual = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{npz_path}: SHA256 does not match motion.sha256")


def _name_order(
    source_names: tuple[str, ...], model_names: tuple[str, ...], kind: str
) -> np.ndarray:
    if len(set(source_names)) != len(source_names) or any(
        not name for name in source_names
    ):
        raise ValueError(f"{kind}_names must be non-empty and unique")
    if set(source_names) != set(model_names):
        missing = sorted(set(model_names) - set(source_names))
        unexpected = sorted(set(source_names) - set(model_names))
        raise ValueError(
            f"{kind} names do not match model; missing={missing}, "
            f"unexpected={unexpected}"
        )
    source_indices = {name: index for index, name in enumerate(source_names)}
    return np.array([source_indices[name] for name in model_names], dtype=np.intp)
