"""Trajectory generation at the loading layer.

A short one-shot clip that starts and ends at rest is stitched into a longer closed
reference by playing it out and then back (an out-and-back, or mirror, splice). The
base returns to its starting pose, so the sequence wraps on itself and the ordinary
repeat path accepts it: no cycle transform, no consumer changes downstream.

The splice needs no velocity blending and no IK. Mirroring maps the terminal velocity
onto its own negative, so a stationary boundary stays stationary, and the periodic
central difference the runtime already uses to rebuild velocities cancels exactly at
every junction because a junction's two neighbours are mirror images of each other.

Bodies are not mirrored by hand. The generator splices the base pose, the joint angles
and the contact labels, then regenerates every body origin and orientation from that
pair - by forward kinematics when a URDF is supplied, otherwise by mirroring the stored
FK output, which time reversal makes equivalent.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np

from rl_infra.environment.motion.validation import MotionInspection

NONE = "none"
PINGPONG = "pingpong"
MIRROR = "mirror"
CYCLE = "cycle"
MODES = (NONE, PINGPONG, MIRROR, CYCLE)
TOOL = "sim2real-motion-generate"
VERSION = "0.1.0"
# The splice is smooth only when the source is at rest at both boundary frames, so the
# generator refuses a clip that is still moving there instead of silently producing a
# velocity step at the junction.
MAX_BOUNDARY_JOINT_SPEED_RAD_S = 0.20
MAX_BOUNDARY_BASE_SPEED_M_S = 0.05
# `cycle` reads the source as an integer number of gait cycles, averages the repeats it holds into
# one orbit, resynthesises that orbit from a truncated Fourier series and tiles it to the requested
# duration. Base and joints then follow one smooth compound pattern, and the seam carries neither a
# pose nor a velocity step - so, unlike the out-and-back splice, a clip that is still moving at its
# boundaries (a walk cut mid-stride) can be extended.
CYCLE_MIN_PERIOD_S = 0.35
CYCLE_MAX_PERIOD_S = 2.5
CYCLE_MIN_REPEATS = 2
CYCLE_MAX_HARMONICS = 64
DEFAULT_HARMONICS = 12


def frames_per_unit(frame_count: int) -> int:
    """Frames one out-and-back unit advances the cycle, shared endpoints excluded."""
    if frame_count < 3:
        raise ValueError("generation requires at least three source frames")
    return 2 * frame_count - 2


def _palindrome(frame_count: int, repeats: int) -> np.ndarray:
    """Frame indices of `repeats` out-and-back units sharing their endpoints.

    One unit is 0..n-1 followed by n-2..0, so its last index repeats its first and the
    next unit resumes at index 1. The stored sequence therefore ends on a duplicate of
    its first frame, which is exactly what `source_endpoint_included` describes.
    """
    unit = np.concatenate([np.arange(frame_count), np.arange(frame_count - 2, -1, -1)])
    return np.concatenate([unit] + [unit[1:]] * (repeats - 1))


def units_for_duration(frame_count: int, fps: float, duration_s: float) -> int:
    """Fewest out-and-back units whose period reaches `duration_s`."""
    per_unit = frames_per_unit(frame_count)
    if duration_s <= per_unit / fps:
        return 1
    return int(np.ceil(duration_s * fps / per_unit))


# Left-right (sagittal) mirror. The reflection M = diag(1,-1,1) acts on a rotation as
# R' = M R M, so roll and yaw flip while pitch is kept: (w,x,y,z) -> (w,-x,y,-z), and the
# world velocities follow the same rule. A joint keeps its magnitude and takes the sign of
# its axis: +1 on +/-y (pitch), -1 on +/-x or +/-z (roll, yaw).
_LEGS = (("FL", "FR"), ("RL", "RR"))
_NAME_SIGNED = {"hip": -1.0, "thigh": 1.0, "calf": 1.0}


def _partner(name: str) -> str:
    """FL_x <-> FR_x, RL_x <-> RR_x; anything else (the base) is its own partner."""
    for left, right in _LEGS:
        if name.startswith(left):
            return right + name[len(left):]
        if name.startswith(right):
            return left + name[len(right):]
    return name


def mirror_joint_signs(joints, urdf: Path | None = None) -> np.ndarray:
    """Sign each joint takes under the sagittal mirror.

    Read off the URDF axis when a URDF is given, otherwise from the quadruped naming
    convention (hip = roll axis = -1, thigh and calf = pitch = +1). The result is checked
    against the clip's own boundary poses by `_check_mirror_symmetry`, so a wrong sign is
    refused instead of quietly producing a gait that is not a mirror.
    """
    if urdf is None:
        signs = []
        for name in joints:
            part = name.split("_")[1] if "_" in name else ""
            if part not in _NAME_SIGNED:
                raise ValueError(f"cannot infer the mirror sign of {name}; pass a URDF")
            signs.append(_NAME_SIGNED[part])
        return np.array(signs, dtype=np.float64)
    import xml.etree.ElementTree as ET

    axes = {}
    for joint in ET.parse(urdf).getroot().findall("joint"):
        node = joint.find("axis")
        if node is not None:
            axes[joint.get("name")] = np.fromstring(node.get("xyz", "0 0 1"), sep=" ")
    signs = []
    for name in joints:
        if name not in axes:
            raise ValueError(f"{name} is not a joint of {urdf}")
        axis = np.abs(axes[name])
        signs.append(1.0 if axis[1] > max(axis[0], axis[2]) else -1.0)
    return np.array(signs, dtype=np.float64)


def mirrored_arrays(motion: MotionInspection, signs: np.ndarray, plane: float = 0.0) -> dict[str, Any]:
    """Every frame reflected across `y = plane`, with the left and right legs exchanged.

    `plane` is the body's own sagittal plane: a recording's world origin sits wherever the
    robot happened to stand, so reflecting about y = 0 would shift the whole clip sideways.
    """
    a = motion.arrays
    joints = a["joint_names"].tolist()
    bodies = a["body_names"].tolist()
    points = motion.manifest.get("contacts", {}).get("points", [])
    contact_bodies = [point.get("body_name", point.get("name")) for point in points]
    joint_index = [joints.index(_partner(name)) for name in joints]
    body_index = [bodies.index(_partner(name)) for name in bodies]
    contact_index = [contact_bodies.index(_partner(name)) for name in contact_bodies]
    arrays = dict(a)
    arrays["joint_pos"] = (np.asarray(a["joint_pos"], np.float64)[:, joint_index] * signs).astype(a["joint_pos"].dtype)
    arrays["joint_vel"] = (np.asarray(a["joint_vel"], np.float64)[:, joint_index] * signs).astype(a["joint_vel"].dtype)
    position = np.asarray(a["body_pos_w"], np.float64)[:, body_index].copy()
    linear = np.asarray(a["body_lin_vel_w"], np.float64)[:, body_index].copy()
    angular = np.asarray(a["body_ang_vel_w"], np.float64)[:, body_index].copy()
    quat = np.asarray(a["body_quat_w"], np.float64)[:, body_index].copy()
    position[..., 1] = 2.0 * plane - position[..., 1]
    linear[..., 1] *= -1
    angular[..., 0] *= -1
    angular[..., 2] *= -1
    quat[..., 1] *= -1
    quat[..., 3] *= -1
    arrays["body_pos_w"] = position.astype(a["body_pos_w"].dtype)
    arrays["body_lin_vel_w"] = linear.astype(a["body_lin_vel_w"].dtype)
    arrays["body_ang_vel_w"] = angular.astype(a["body_ang_vel_w"].dtype)
    arrays["body_quat_w"] = quat.astype(a["body_quat_w"].dtype)
    arrays["contact_state"] = np.asarray(a["contact_state"])[:, contact_index].copy()
    return arrays


def sagittal_plane(motion: MotionInspection) -> float:
    """The body's sagittal plane, taken from the two boundary stances."""
    a = motion.arrays
    column = a["body_names"].tolist().index(motion.manifest["base_body_name"])
    return float(np.asarray(a["body_pos_w"])[[0, -1], column, 1].mean())


def _check_mirror_symmetry(motion: MotionInspection, mirrored: dict[str, Any],
                           tolerance: float = 0.01) -> None:
    """Both boundary poses have to reflect onto themselves, within the closure tolerance.

    A stance that is symmetric only to within a few tenths of a degree cannot be spliced:
    the residual would land in the junction, and `_check_wrap` would reject the result
    anyway, so it is refused here with a pointer at what to fix.
    """
    a = motion.arrays
    for label, frame in (("first", 0), ("last", -1)):
        joint = float(np.abs(a["joint_pos"][frame] - mirrored["joint_pos"][frame]).max())
        base = float(np.linalg.norm(a["body_pos_w"][frame] - mirrored["body_pos_w"][frame], axis=-1).max())
        if joint > tolerance or base > 0.005:
            raise ValueError(
                f"source does not start and end on a mirror-symmetric stance ({label} frame: "
                f"joint={joint:.6f} rad, base={base:.6f} m); the mirrored half would step at the "
                "junction, so trim the clip to a settled symmetrical stance first")


def _forward(urdf: Path, base_body: str, names, base_pos, base_quat, joints):
    from rl_infra.environment.robot.kinematics import forward

    return forward(urdf, base_body, base_pos, base_quat, names, joints)


def _generate_mirror(motion: MotionInspection, repeats: int,
                     urdf: Path | None = None) -> MotionInspection:
    """Left step followed by its mirrored right step, sharing both settled stances.

    The mirrored half replaces the recorded clip's left and right legs, so the lateral
    travel of the first half is cancelled by the second instead of accumulating: a clip
    that walks one way becomes a cycle that returns to its starting pose.
    """
    a = motion.arrays
    frame_count = len(a["timestamps"])
    fps = float(a["fps"])
    boundary = _check_boundary(motion)
    signs = mirror_joint_signs(a["joint_names"].tolist(), urdf)
    plane = sagittal_plane(motion)
    mirrored = mirrored_arrays(motion, signs, plane)
    _check_mirror_symmetry(motion, mirrored)
    stride = {key: value for key, value in a.items() if value.ndim and len(value) == frame_count}
    unit = {key: np.concatenate([np.asarray(value), np.asarray(mirrored[key])[1:]], axis=0)
            for key, value in stride.items()}
    arrays: dict[str, Any] = {key: value for key, value in a.items() if key not in stride}
    for key, value in unit.items():
        arrays[key] = np.ascontiguousarray(np.concatenate([value] + [value[1:]] * (repeats - 1)))
    total = len(arrays["timestamps"])
    arrays["timestamps"] = np.arange(total, dtype=np.float64) / fps
    base_body = motion.manifest["base_body_name"]
    body_names = a["body_names"].tolist()
    base = body_names.index(base_body)
    if urdf is not None:
        from rl_infra.environment.robot.kinematics import matrix_quaternion

        poses = _forward(urdf, base_body, a["joint_names"].tolist(),
                         arrays["body_pos_w"][:, base].astype(np.float64),
                         arrays["body_quat_w"][:, base].astype(np.float64),
                         arrays["joint_pos"].astype(np.float64))
        for column, name in enumerate(body_names):
            arrays["body_pos_w"][:, column] = np.asarray(poses[name][0], dtype=arrays["body_pos_w"].dtype)
            arrays["body_quat_w"][:, column] = np.asarray(matrix_quaternion(np.asarray(poses[name][1])),
                                                          dtype=arrays["body_quat_w"].dtype)
        quat = arrays["body_quat_w"]
        quat[1:] *= np.where((quat[1:] * quat[:-1]).sum(-1, keepdims=True) < 0, -1, 1)
    _check_wrap(arrays, base_body)
    if urdf is not None:
        _check_fk(urdf, base_body, body_names, arrays)
    manifest = copy.deepcopy(motion.manifest)
    end = total - 1
    manifest["sampling"] = {**manifest["sampling"], "frames": total,
                            "span_s": float(arrays["timestamps"][-1])}
    manifest["loop"] = {"mode": "repeat", "start_frame": 0, "end_frame_exclusive": end,
                        "period_s": end / fps, "cycle_translation_w": [0.0, 0.0, 0.0],
                        "cycle_yaw_rad": 0.0, "source_endpoint_included": True}
    for key, spec in manifest["arrays"].items():
        if len(spec["shape"]) and spec["shape"][0] == frame_count:
            spec["shape"] = [total, *spec["shape"][1:]]
    manifest["processing"] = [*manifest.get("processing", []), {
        "operation": "trajectory_generation", "tool": TOOL, "version": VERSION,
        "input_sampling": {"frames": frame_count, "fps": fps},
        "output_sampling": {"frames": total, "fps": fps},
        "parameters": {"mode": MIRROR, "repeats": repeats,
                       "splice": "left step followed by its mirrored right step",
                       "join": "shared settled stance at both ends",
                       "mirror_plane": "sagittal plane of the boundary stance",
                       "sagittal_plane_y_m": plane,
                       "joint_signs": signs.tolist(),
                       "joint_signs_source": "URDF axis" if urdf is not None else "name convention",
                       "bodies": ("forward kinematics" if urdf is not None
                                  else "reflected and leg-swapped stored FK"),
                       "velocity_reconstruction": "deferred to the periodic runtime derivative",
                       "boundary_speed": boundary,
                       "cycle_translation_w": [0.0, 0.0, 0.0], "cycle_yaw_rad": 0.0}}]
    return MotionInspection(arrays=arrays, manifest=manifest, hashes=motion.hashes)


def _quaternion_multiply(left, right):
    """Hamilton product of two wxyz quaternions, broadcasting over leading axes."""
    lw, lx, ly, lz = (left[..., i] for i in range(4))
    rw, rx, ry, rz = (right[..., i] for i in range(4))
    return np.stack([lw * rw - lx * rx - ly * ry - lz * rz,
                     lw * rx + lx * rw + ly * rz - lz * ry,
                     lw * ry - lx * rz + ly * rw + lz * rx,
                     lw * rz + lx * ry - ly * rx + lz * rw], axis=-1)


def _unit_quaternion(quat):
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    if not np.isfinite(quat).all() or float(norm.min()) <= 1e-9:
        raise ValueError("motion carries a degenerate orientation")
    return quat / norm


def _sign_consistent(quat):
    """Flip each whole quaternion onto the hemisphere of its predecessor."""
    out = np.array(quat, dtype=np.float64, copy=True)
    for index in range(1, len(out)):
        flip = (out[index] * out[index - 1]).sum(-1) < 0
        out[index] = np.where(flip[..., None], -out[index], out[index])
    return out


def _periodic_basis(phase, harmonics):
    """Real Fourier design matrix `[1, cos, sin]` for `phase` measured in turns."""
    columns = [np.ones_like(phase)]
    for order in range(1, harmonics + 1):
        angle = 2 * np.pi * order * phase
        columns.extend((np.cos(angle), np.sin(angle)))
    return np.stack(columns, axis=-1)


def _orbit(values, harmonics):
    """Fourier coefficients of one period of `values`, sampled uniformly over a full turn."""
    count = len(values)
    phase = np.arange(count, dtype=np.float64) / count
    basis = _periodic_basis(phase, harmonics)
    coefficients, *_ = np.linalg.lstsq(basis, np.asarray(values, np.float64), rcond=None)
    return coefficients


def _orbit_at(coefficients, phase, harmonics):
    return _periodic_basis(phase, harmonics) @ coefficients


def estimate_period_frames(motion: MotionInspection,
                           lo_s: float = CYCLE_MIN_PERIOD_S,
                           hi_s: float = CYCLE_MAX_PERIOD_S) -> int:
    """Frames per gait cycle, from the peak of the combined autocorrelation.

    Joint angles and base height share one lag when the clip really is periodic; summing their
    normalised autocorrelations keeps a single noisy channel from deciding on its own.
    """
    a = motion.arrays
    fps = float(a["fps"])
    count = len(a["timestamps"])
    base = a["body_names"].tolist().index(motion.manifest["base_body_name"])
    joints = np.asarray(a["joint_pos"], np.float64)
    height = np.asarray(a["body_pos_w"], np.float64)[:, base, 2]
    rows = [*joints.T, (height - height.mean()) / 0.01]
    lo = max(2, int(round(lo_s * fps)))
    hi = min(int(round(hi_s * fps)), count // 2 - 1)
    if hi <= lo:
        raise ValueError("clip is too short to estimate a cycle period")
    score = np.zeros(hi + 1)
    for row in rows:
        row = row - row.mean()
        power = float((row * row).sum())
        if power <= 0:
            continue
        correlated = np.correlate(row, row, "full")[count - 1:]
        score[1:hi + 1] += correlated[1:hi + 1] / power
    return int(np.argmax(score[lo:hi + 1])) + lo


def _generate_cycle(motion: MotionInspection, *, duration_s: float, repeats: int | None,
                    harmonics: int, keep_travel: bool,
                    period_frames: int | None) -> MotionInspection:
    """Extend a periodic clip by averaging its cycles and resynthesising that orbit.

    Every channel is taken in the base frame: how each body moves relative to the base repeats
    exactly once per cycle, so averaging the repeats is well posed and no forward-kinematics model
    is needed. The base itself splits into a periodic relative orbit plus one constant displacement
    per cycle (`keep_travel`), which is what lets a walking clip keep walking instead of sliding on
    the spot.
    """
    from rl_infra.environment.robot.kinematics import matrix_quaternion, quaternion_matrix
    from rl_infra.environment.motion.prepare import angular_velocity, derivative

    a = motion.arrays
    fps = float(a["fps"])
    count = len(a["timestamps"])
    base_body = motion.manifest["base_body_name"]
    body_names = a["body_names"].tolist()
    base = body_names.index(base_body)
    bodies = len(body_names)
    frames = int(period_frames) if period_frames else estimate_period_frames(motion)
    if frames < 2 or frames > count:
        raise ValueError(f"cycle period {frames} frames does not fit a {count}-frame clip")
    if isinstance(harmonics, bool) or not isinstance(harmonics, int) or not 1 <= harmonics <= CYCLE_MAX_HARMONICS:
        raise ValueError(f"harmonics must be an integer in 1..{CYCLE_MAX_HARMONICS}")
    cycles = count // frames
    if cycles < CYCLE_MIN_REPEATS:
        raise ValueError(f"clip holds {cycles} complete {frames}-frame cycles; at least "
                         f"{CYCLE_MIN_REPEATS} are required to average one orbit")
    if repeats is None:
        repeats = max(1, int(np.ceil(max(float(duration_s), 0.0) * fps / frames)))
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("generation repeats must be a positive integer")

    position = np.asarray(a["body_pos_w"], np.float64)
    quat = np.asarray(a["body_quat_w"], np.float64)
    joints = np.asarray(a["joint_pos"], np.float64)
    labels = np.asarray(a["contact_state"])
    index = np.arange(cycles)[:, None] * frames + np.arange(frames)[None, :]

    joint_orbit = joints[index].mean(0)
    height_orbit = position[index][:, :, base, 2].mean(0)
    base_quat_orbit = _unit_quaternion(_sign_consistent(quat[index][:, :, base]).mean(0))

    base_rotation = np.stack([quaternion_matrix(q) for q in quat[:, base]])
    relative_position = np.einsum("nji,nbj->nbi", base_rotation, position - position[:, [base], :])
    relative_quat = np.stack([
        np.stack([matrix_quaternion(base_rotation[n].T @ quaternion_matrix(quat[n, b]))
                  for b in range(bodies)]) for n in range(count)])
    relative_quat = _sign_consistent(relative_quat)
    relative_position_orbit = relative_position[index].mean(0)
    relative_quat_orbit = _unit_quaternion(relative_quat[index].mean(0))

    travel = np.zeros(3)
    if count > frames:
        travel = (position[frames:, base] - position[:-frames, base]).mean(0)
    if not keep_travel:
        travel = np.zeros(3)
    contact_orbit = (labels[index].astype(np.float64).mean(0) >= 0.5)

    total = repeats * frames + 1
    running = np.arange(total, dtype=np.float64) / frames
    phase = running % 1.0
    joint_out = _orbit_at(_orbit(joint_orbit, harmonics), phase, harmonics)
    height_out = _orbit_at(_orbit(height_orbit.reshape(-1, 1), harmonics), phase, harmonics)[:, 0]
    base_quat_out = _unit_quaternion(_orbit_at(_orbit(base_quat_orbit, harmonics), phase, harmonics))
    relative_position_out = _orbit_at(
        _orbit(relative_position_orbit.reshape(frames, -1), harmonics), phase, harmonics
    ).reshape(total, bodies, 3)
    relative_quat_out = _unit_quaternion(_orbit_at(
        _orbit(relative_quat_orbit.reshape(frames, -1), harmonics), phase, harmonics
    ).reshape(total, bodies, 4))
    base_position = np.zeros((total, 3), np.float64)
    base_position[:, 2] = height_out
    base_position[:, :2] = position[0, base, :2] + running[:, None] * travel[:2]
    base_rotation_out = np.stack([quaternion_matrix(q) for q in base_quat_out])
    body_position = base_position[:, None, :] + np.einsum("nij,nbj->nbi", base_rotation_out,
                                                          relative_position_out)
    body_quat = _unit_quaternion(_quaternion_multiply(base_quat_out[:, None, :], relative_quat_out))

    arrays: dict[str, Any] = {key: value for key, value in a.items()
                              if not (value.ndim and len(value) == count)}
    arrays["timestamps"] = np.arange(total, dtype=np.float64) / fps
    dt = 1.0 / fps
    arrays["joint_pos"] = joint_out.astype(a["joint_pos"].dtype)
    arrays["joint_vel"] = derivative(joint_out, dt, False).astype(a["joint_vel"].dtype)
    arrays["body_pos_w"] = body_position.astype(a["body_pos_w"].dtype)
    arrays["body_quat_w"] = body_quat.astype(a["body_quat_w"].dtype)
    arrays["body_lin_vel_w"] = derivative(body_position, dt, False).astype(a["body_lin_vel_w"].dtype)
    arrays["body_ang_vel_w"] = np.stack(
        [angular_velocity(body_quat[:, i], dt, False) for i in range(bodies)],
        axis=1).astype(a["body_ang_vel_w"].dtype)
    arrays["contact_state"] = np.ascontiguousarray(
        contact_orbit[np.arange(total) % frames]).astype(a["contact_state"].dtype)

    closed = float(np.linalg.norm(travel)) <= 1e-9
    if closed:
        _check_wrap(arrays, base_body)
    manifest = copy.deepcopy(motion.manifest)
    span = float(arrays["timestamps"][-1])
    manifest["sampling"] = {**manifest["sampling"], "frames": total, "span_s": span}
    manifest["loop"] = ({"mode": "repeat", "start_frame": 0, "end_frame_exclusive": total - 1,
                         "period_s": (total - 1) / fps, "cycle_translation_w": [0.0, 0.0, 0.0],
                         "cycle_yaw_rad": 0.0, "source_endpoint_included": True} if closed else
                        {"mode": "none", "start_frame": 0, "end_frame_exclusive": total - 1,
                         "period_s": (total - 1) / fps,
                         "cycle_translation_w": [float(v) for v in travel * repeats],
                         "cycle_yaw_rad": 0.0, "source_endpoint_included": True})
    for spec in manifest["arrays"].values():
        if len(spec["shape"]) and spec["shape"][0] == count:
            spec["shape"] = [total, *spec["shape"][1:]]
    manifest["processing"] = [*manifest.get("processing", []), {
        "operation": "trajectory_generation", "tool": TOOL, "version": VERSION,
        "input_sampling": {"frames": count, "fps": fps},
        "output_sampling": {"frames": total, "fps": fps},
        "parameters": {"mode": CYCLE, "period_frames": frames, "period_s": frames / fps,
                       "source_cycles_averaged": cycles, "repeats": repeats,
                       "harmonics": harmonics, "keep_travel": bool(not closed),
                       "travel_per_cycle_m": [float(v) for v in travel],
                       "orbit_frame": "base-relative (no URDF required)",
                       "velocity_reconstruction": "one-sided differences of the generated samples"}}]
    return MotionInspection(arrays=arrays, manifest=manifest, hashes=motion.hashes)


def generate(motion: MotionInspection, *, mode: str = NONE, duration_s: float = 0.0,
             repeats: int | None = None, urdf: Path | None = None,
             harmonics: int = DEFAULT_HARMONICS, keep_travel: bool = True,
             period_frames: int | None = None) -> MotionInspection:
    """Return `motion` extended into a closed repeat reference, or unchanged.

    `duration_s` picks the fewest units reaching that period; `repeats` overrides it.
    `urdf` regenerates bodies by forward kinematics instead of mirroring stored ones.
    `harmonics`, `keep_travel` and `period_frames` only apply to the `cycle` mode.
    """
    if mode not in MODES:
        raise ValueError(f"unknown generation mode {mode!r}")
    if mode == NONE:
        return motion
    if mode == CYCLE:
        return _generate_cycle(motion, duration_s=duration_s, repeats=repeats,
                               harmonics=harmonics, keep_travel=keep_travel,
                               period_frames=period_frames)
    a = motion.arrays
    frame_count = len(a["timestamps"])
    fps = float(a["fps"])
    if repeats is None:
        repeats = units_for_duration(frame_count, fps, duration_s)
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("generation repeats must be a positive integer")

    if mode == MIRROR:
        return _generate_mirror(motion, repeats, urdf)
    boundary = _check_boundary(motion)
    index = _palindrome(frame_count, repeats)
    total = len(index)
    stride = {key: value for key, value in a.items() if value.ndim and len(value) == frame_count}
    arrays: dict[str, Any] = {key: value for key, value in a.items() if key not in stride}
    for key, value in stride.items():
        arrays[key] = np.ascontiguousarray(value[index]).copy()

    base_body = motion.manifest["base_body_name"]
    body_names = a["body_names"].tolist()
    base = body_names.index(base_body)
    if urdf is not None:
        from rl_infra.environment.robot.kinematics import matrix_quaternion

        poses = _forward(urdf, base_body, a["joint_names"].tolist(),
                         arrays["body_pos_w"][:, base].astype(np.float64),
                         arrays["body_quat_w"][:, base].astype(np.float64),
                         arrays["joint_pos"].astype(np.float64))
        for column, name in enumerate(body_names):
            arrays["body_pos_w"][:, column] = np.asarray(poses[name][0], dtype=arrays["body_pos_w"].dtype)
            arrays["body_quat_w"][:, column] = np.asarray(matrix_quaternion(np.asarray(poses[name][1])),
                                                          dtype=arrays["body_quat_w"].dtype)
        quat = arrays["body_quat_w"]
        quat[1:] *= np.where((quat[1:] * quat[:-1]).sum(-1, keepdims=True) < 0, -1, 1)

    arrays["timestamps"] = np.arange(total, dtype=np.float64) / fps
    span = float(arrays["timestamps"][-1])
    _check_wrap(arrays, base_body)
    if urdf is not None:
        _check_fk(urdf, base_body, body_names, arrays)

    manifest = copy.deepcopy(motion.manifest)
    end = total - 1
    manifest["sampling"] = {**manifest["sampling"], "frames": total, "span_s": span}
    manifest["loop"] = {"mode": "repeat", "start_frame": 0, "end_frame_exclusive": end,
                        "period_s": end / fps, "cycle_translation_w": [0.0, 0.0, 0.0],
                        "cycle_yaw_rad": 0.0, "source_endpoint_included": True}
    for key, spec in manifest["arrays"].items():
        if len(spec["shape"]) and spec["shape"][0] == frame_count:
            spec["shape"] = [total, *spec["shape"][1:]]
    manifest["processing"] = [*manifest.get("processing", []), {
        "operation": "trajectory_generation", "tool": TOOL, "version": VERSION,
        "input_sampling": {"frames": frame_count, "fps": fps},
        "output_sampling": {"frames": total, "fps": fps},
        "parameters": {"mode": mode, "repeats": repeats, "frames_per_unit": frames_per_unit(frame_count),
                       "splice": "out-and-back (mirror) with shared endpoints",
                       "bodies": "forward kinematics" if urdf is not None else "mirrored stored FK output",
                       "velocity_reconstruction": "deferred to the periodic runtime derivative",
                       "boundary_speed": boundary,
                       "cycle_translation_w": [0.0, 0.0, 0.0], "cycle_yaw_rad": 0.0}}]
    return MotionInspection(arrays=arrays, manifest=manifest, hashes=motion.hashes)


def _check_boundary(motion: MotionInspection) -> dict[str, float]:
    """The source must be at rest at both ends, or the junction is a velocity step."""
    a = motion.arrays
    if "joint_vel" not in a or "body_lin_vel_w" not in a:
        raise ValueError("generation requires a training package with stored velocities")
    base = a["body_names"].tolist().index(motion.manifest["base_body_name"])
    joint = max(float(np.abs(a["joint_vel"][0]).max()), float(np.abs(a["joint_vel"][-1]).max()))
    base_speed = max(float(np.linalg.norm(a["body_lin_vel_w"][0, base])),
                     float(np.linalg.norm(a["body_lin_vel_w"][-1, base])))
    if joint > MAX_BOUNDARY_JOINT_SPEED_RAD_S or base_speed > MAX_BOUNDARY_BASE_SPEED_M_S:
        raise ValueError(
            f"source must be stationary at both ends to splice smoothly: joint={joint:.4f} rad/s "
            f"(max {MAX_BOUNDARY_JOINT_SPEED_RAD_S}), base={base_speed:.4f} m/s "
            f"(max {MAX_BOUNDARY_BASE_SPEED_M_S}); trim the clip into a settled stance first")
    return {"max_joint_rad_s": joint, "max_base_m_s": base_speed}


def _check_wrap(arrays, base_body: str) -> None:
    """The generated sequence must close on itself, or the repeat path will reject it."""
    joint = float(np.abs(arrays["joint_pos"][0] - arrays["joint_pos"][-1]).max())
    position = float(np.linalg.norm(arrays["body_pos_w"][0] - arrays["body_pos_w"][-1], axis=-1).max())
    first, last = arrays["body_quat_w"][0].astype(np.float64), arrays["body_quat_w"][-1].astype(np.float64)
    first /= np.linalg.norm(first, axis=-1, keepdims=True)
    last /= np.linalg.norm(last, axis=-1, keepdims=True)
    orientation = float((2 * np.arccos(np.clip(np.abs((first * last).sum(-1)), 0, 1))).max())
    if joint > 0.01 or position > 0.005 or orientation > 0.01:
        raise ValueError(f"generated trajectory does not close: {len(arrays['timestamps'])} frames, "
                         f"base {base_body}, joint={joint:.6f} rad, position={position:.6f} m, "
                         f"orientation={orientation:.6f} rad")


def _check_fk(urdf: Path, base_body: str, body_names, arrays) -> None:
    """Regenerated bodies must still be the FK of the spliced base and joints."""
    base = body_names.index(base_body)
    poses = _forward(urdf, base_body, arrays["joint_names"].tolist(),
                     arrays["body_pos_w"][:, base].astype(np.float64),
                     arrays["body_quat_w"][:, base].astype(np.float64),
                     arrays["joint_pos"].astype(np.float64))
    worst = max(float(np.abs(np.asarray(poses[n][0]) - arrays["body_pos_w"][:, i]).max())
                for i, n in enumerate(body_names))
    if worst > 1e-4:
        raise ValueError(f"generated bodies disagree with forward kinematics by {worst:.6f} m")


def from_config(motion_config) -> dict[str, Any] | None:
    """Read the generator settings off a `motion` config block; None when disabled."""
    read = (motion_config.get if isinstance(motion_config, dict)
            else lambda key, default=None: getattr(motion_config, key, default))
    mode = read("extend_mode", NONE)
    if not mode or mode == NONE:
        return None
    settings = {"mode": str(mode), "duration_s": float(read("extend_duration_s", 0.0) or 0.0)}
    if settings["mode"] == CYCLE:
        settings["harmonics"] = int(read("extend_harmonics", DEFAULT_HARMONICS))
        settings["keep_travel"] = bool(read("extend_keep_travel", True))
    return settings
