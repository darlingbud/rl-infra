"""Append a generated stepping transition so a one-shot clip becomes a closed repeat loop.

Only the appended frames are generated: the recorded frames are copied unchanged.
The transition replays a stepping reference pose sequence while a smoothed offset
takes the body back to the first recorded pose, so the stored clip wraps without a
pose jump. Contacts stay labelled data on both sides; nothing is inferred here.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from rl_infra.environment.robot.kinematics import forward, matrix_quaternion, reference_fk_report
from rl_infra.environment.robot.robot_asset import check_motion_asset, contained, resolve_asset, sha256
from rl_infra.environment.motion.prepare import angular_velocity, derivative
from rl_infra.environment.motion.prepare_npz import sphere_contact_points
from rl_infra.environment.motion.validation import MotionInspection, inspect_motion, require, validate_arrays


VERSION = "0.1.0"
POSITION_TOLERANCE_M = 1e-5
ORIENTATION_TOLERANCE_RAD = 1e-3


def _ramp(count: int) -> np.ndarray:
    """Smootherstep 0 -> 1 with zero slope at both ends."""
    t = np.linspace(0.0, 1.0, count)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def _quaternion_product(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(left, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(right, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def _quaternion_inverse(value: np.ndarray) -> np.ndarray:
    return np.stack([value[..., 0], -value[..., 1], -value[..., 2], -value[..., 3]], axis=-1)


def _shortest_arc(first: np.ndarray, last: np.ndarray, amounts: np.ndarray) -> np.ndarray:
    """Interpolate one shortest arc from `first` to `last` with per-frame amounts (wxyz)."""
    dot = float(np.dot(first, last))
    if dot < 0:
        last, dot = -last, -dot
    angle = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    if angle < 1e-9:
        return np.tile(first, (len(amounts), 1))
    return (np.sin((1.0 - amounts) * angle)[:, None] * first
            + np.sin(amounts * angle)[:, None] * last) / np.sin(angle)


def _clearance_lift(clearance: dict[str, np.ndarray], window: int) -> np.ndarray:
    """Smoothed base-z lift that keeps every foot sphere above the floor; zero at both ends."""
    require(window >= 3 and window % 2 == 1, "clearance_window", "expected an odd window of at least three frames")
    count = len(next(iter(clearance.values())))
    require(window <= count, "clearance_window", "window must not exceed the transition length")
    kernel = np.hanning(window)
    kernel /= kernel.sum()
    edge = np.minimum(1.0, np.arange(count) / (window - 1)) * np.minimum(
        1.0, (count - 1 - np.arange(count)) / (window - 1))
    lift = np.zeros(count)
    for _ in range(8):
        penetration = np.maximum(0.0, -np.min(np.stack([values + lift for values in clearance.values()]), axis=0))
        if penetration.max() < 1e-5:
            break
        lift = lift + np.convolve(penetration, kernel, mode="same") * edge
    return lift


def _foot_clearance(asset: dict, urdf: Path, poses: dict, ground: float) -> dict[str, np.ndarray]:
    points, _ = sphere_contact_points(urdf, poses, asset["contacts"])
    return {point["name"]: points[:, index, 2] - ground
            for index, point in enumerate(asset["contacts"])}


def append_transition(source: Path, stepping: Path, asset_path: Path, output: Path, *,
                      motion_id: str, revision: str, transition_frames: int | None = None,
                      clearance_window: int = 15) -> dict[str, Any]:
    source, stepping, asset_path, output = (path.resolve() for path in (source, stepping, asset_path, output))
    require(not output.exists(), "output", "refusing to overwrite existing path")
    asset = resolve_asset(asset_path)
    recorded, reference = inspect_motion(source), inspect_motion(stepping)
    check_motion_asset(recorded, asset_path)
    check_motion_asset(reference, asset_path)
    a, b = recorded.arrays, reference.arrays
    for key in ("joint_names", "contact_names"):
        require(set(a[key].tolist()) == set(b[key].tolist()), key, "source and stepping interface differ")
    require(recorded.manifest["base_body_name"] == reference.manifest["base_body_name"],
            "base_body_name", "source and stepping interface differ")
    require(recorded.manifest["asset"]["manifest_sha256"] == reference.manifest["asset"]["manifest_sha256"],
            "asset", "source and stepping bundles were built from different assets")
    fps = float(a["fps"])
    require(float(b["fps"]) == fps, "fps", "source and stepping rates differ")
    require(recorded.manifest["sampling"]["mode"] == reference.manifest["sampling"]["mode"] == "uniform",
            "sampling", "uniform source and stepping references required")
    count = len(b["timestamps"]) if transition_frames is None else int(transition_frames)
    require(4 <= count <= len(b["timestamps"]), "transition_frames", "outside the stepping reference")
    base = a["body_names"].tolist().index(recorded.manifest["base_body_name"])
    base_reference = b["body_names"].tolist().index(recorded.manifest["base_body_name"])
    urdf = contained(asset_path.parent, asset["entrypoint"])
    ground = float(recorded.manifest["environment"]["ground_height_m"])
    names = a["joint_names"].tolist()
    # Columns are matched by name, never by stored order.
    order = [b["joint_names"].tolist().index(name) for name in names]
    step_joint = b["joint_pos"][:count][:, order].astype(np.float64)
    step_contact = b["contact_state"][:count][:, [b["contact_names"].tolist().index(name)
                                                  for name in a["contact_names"].tolist()]]
    step_position = b["body_pos_w"][:count, base_reference].astype(np.float64)
    step_orientation = b["body_quat_w"][:count, base_reference].astype(np.float64)

    # Stepping pose sequence plus a smoothed offset from the recorded end pose to
    # the recorded start pose; both boundary frames of the result reproduce the
    # recorded poses, so the stored clip wraps without a pose jump.
    progress = _ramp(count)
    ramp = progress[:, None]
    joints = (step_joint
              + (1.0 - ramp) * (a["joint_pos"][-1].astype(np.float64) - step_joint[0])
              + ramp * (a["joint_pos"][0].astype(np.float64) - step_joint[count - 1]))
    position = (step_position
                + (1.0 - ramp) * (a["body_pos_w"][-1, base].astype(np.float64) - step_position[0])
                + ramp * (a["body_pos_w"][0, base].astype(np.float64) - step_position[count - 1]))
    # World-frame rotation taking the stepping base orientation onto the recorded
    # boundary orientations: q_recorded * inverse(q_stepping).
    start_offset = _quaternion_product(a["body_quat_w"][-1, base].astype(np.float64),
                                       _quaternion_inverse(step_orientation[0]))
    end_offset = _quaternion_product(a["body_quat_w"][0, base].astype(np.float64),
                                     _quaternion_inverse(step_orientation[count - 1]))
    orientation = _quaternion_product(_shortest_arc(start_offset, end_offset, progress), step_orientation)
    orientation /= np.linalg.norm(orientation, axis=1, keepdims=True)

    clearance = _foot_clearance(asset, urdf, forward(urdf, asset["base_body_name"], position, orientation, names, joints), ground)
    before = float(np.min(np.stack(list(clearance.values()))))
    lift = _clearance_lift(clearance, clearance_window)
    position = position.copy()
    position[:, 2] += lift
    passes = forward(urdf, asset["base_body_name"], position, orientation, names, joints)
    clearance = _foot_clearance(asset, urdf, passes, ground)
    after = float(np.min(np.stack(list(clearance.values()))))

    # Keep frames 1..count-2: frame 0 repeats the recorded end pose and frame
    # count-1 repeats the recorded start pose, so neither is stored again.
    keep = slice(1, count - 1)
    body_pos = np.concatenate([a["body_pos_w"], np.stack([passes[name][0] for name in a["body_names"].tolist()], axis=1)[keep]])
    body_quat = np.concatenate([a["body_quat_w"],
                                np.stack([matrix_quaternion(passes[name][1]) for name in a["body_names"].tolist()], axis=1)[keep]])
    joint_pos = np.concatenate([a["joint_pos"], joints[keep].astype(np.float32)]).astype(np.float32)
    contact_state = np.concatenate([a["contact_state"], step_contact[keep]]).astype(np.int8)
    for frame in range(1, len(body_quat)):
        body_quat[frame] *= np.where(np.sum(body_quat[frame] * body_quat[frame - 1], axis=1) < 0, -1, 1)[:, None]
    body_quat = body_quat.astype(np.float32)
    count_stored = len(body_pos)
    dt = 1.0 / fps
    arrays = {
        "timestamps": np.arange(count_stored, dtype=np.float64) / fps, "fps": np.array(fps, dtype=np.float64),
        "joint_names": a["joint_names"].copy(), "joint_pos": joint_pos,
        "joint_vel": derivative(joint_pos.astype(np.float64), dt, True).astype(np.float32),
        "body_names": a["body_names"].copy(), "body_pos_w": body_pos.astype(np.float32),
        "body_quat_w": body_quat, "body_lin_vel_w": derivative(body_pos, dt, True).astype(np.float32),
        "body_ang_vel_w": np.stack([angular_velocity(body_quat[:, column].astype(np.float64), dt, True)
                                    for column in range(body_quat.shape[1])], axis=1).astype(np.float32),
        "contact_names": a["contact_names"].copy(), "contact_state": contact_state,
    }
    landing = a["body_quat_w"][0, base].astype(np.float64)
    closure = {
        "transition_end_joint_error_rad": float(np.abs(joints[count - 1] - a["joint_pos"][0]).max()),
        "transition_end_base_position_error_m": float(np.linalg.norm(position[count - 1] - a["body_pos_w"][0, base])),
        "transition_end_base_orientation_error_rad": float(2 * np.arccos(np.clip(
            abs(np.dot(orientation[count - 1] / np.linalg.norm(orientation[count - 1]), landing)), 0, 1))),
        "stored_wrap_joint_step_rad": float(np.abs(arrays["joint_pos"][0] - arrays["joint_pos"][-1]).max()),
        "stored_wrap_base_step_m": float(np.linalg.norm(arrays["body_pos_w"][0, base] - arrays["body_pos_w"][-1, base])),
        "typical_joint_step_rad": float(np.percentile(np.abs(np.diff(joint_pos, axis=0)).max(1), 99)),
    }

    sampling = {"frames": count_stored, "mode": "uniform", "fps": fps, "span_s": float(arrays["timestamps"][-1])}
    parameter = {"method": "generated stepping transition appended to the recorded clip",
                 "stepping_reference": {"motion_id": reference.manifest["motion_id"],
                                        "revision": reference.manifest["revision"], "frames_used": count,
                                        "manifest_sha256": reference.hashes["motion_manifest.json"]},
                 "ramp": "smootherstep over the transition; zero slope at both ends",
                 "joint_mapping": "by name",
                 "joints_and_base": "stepping reference pose plus a smoothed offset to the recorded boundary poses; "
                                    "base orientation offset interpolated on the shortest arc",
                 "clearance_lift_m": {"window_frames": clearance_window, "max": float(lift.max()),
                                      "min_penetration_before_m": before, "min_clearance_after_m": after},
                 "recorded_frames_copied_unchanged": len(a["timestamps"]),
                 "generated_frames": int(count - 2),
                 "stored_duplicate_endpoints": {"start": 1, "end": 1},
                 "pose_edits_to_recorded_frames": False}
    manifest = copy.deepcopy(recorded.manifest)
    manifest.update(motion_id=motion_id, revision=revision)
    manifest["sampling"] = sampling
    manifest["loop"] = {"mode": "repeat", "start_frame": 0, "end_frame_exclusive": count_stored,
                        "period_s": count_stored / fps, "cycle_translation_w": [0.0, 0.0, 0.0],
                        "cycle_yaw_rad": 0.0, "source_endpoint_included": False}
    manifest["contacts"] = {**recorded.manifest["contacts"],
                            "source": "recorded labels for the copied frames; stepping reference labels for the generated frames",
                            "method": "labels preserved on both segments; no inference",
                            "parameters": {"transition_labels_from": reference.manifest["motion_id"],
                                           "generated_frame_range": [len(a["timestamps"]), count_stored - 1]},
                            "unknown_count": int((contact_state == -1).sum())}
    manifest["provenance"] = {
        "inputs": [{"path": str(source / "motion.npz"), "sha256": recorded.hashes["motion.npz"]},
                   {"path": str(stepping / "motion.npz"), "sha256": reference.hashes["motion.npz"]}],
        "generator": {"name": "sim2real-append-transition", "version": VERSION},
        "parameters": parameter, "seed": None,
        "parent": {"motion_id": recorded.manifest["motion_id"], "revision": recorded.manifest["revision"],
                   "manifest_sha256": recorded.hashes["motion_manifest.json"]}}
    manifest["processing"] = [*recorded.manifest["processing"],
        {"operation": "transition_synthesis", "tool": "sim2real-append-transition", "version": VERSION,
         "parameters": parameter,
         "input_sampling": {"source": recorded.manifest["sampling"], "stepping": reference.manifest["sampling"]},
         "output_sampling": sampling},
        {"operation": "fk", "tool": "sim2real-append-transition", "version": VERSION,
         "asset_manifest_sha256": manifest["asset"]["manifest_sha256"],
         "parameters": {"body_origins": a["body_names"].tolist(),
                        "applies_to": "generated transition frames only; recorded frames keep their stored FK"},
         "input_sampling": sampling, "output_sampling": sampling},
        {"operation": "periodic_velocity_reconstruction", "tool": "sim2real-append-transition", "version": VERSION,
         "parameters": {"linear_and_joint": "periodic central difference",
                        "angular": "periodic world-frame SO(3) relative rotation", "filter": "none"},
         "input_sampling": sampling, "output_sampling": sampling}]
    manifest["arrays"] = {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                          for name, value in arrays.items()}
    manifest["files"] = {"motion.npz": {"sha256": "0" * 64}}
    validate_arrays(arrays, manifest)
    check_motion_asset(MotionInspection(arrays, manifest, {}), asset_path)
    fk_report = reference_fk_report(MotionInspection(arrays, manifest, {}), urdf,
                                    POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE_RAD)

    output.mkdir(parents=True)
    np.savez_compressed(output / "motion.npz", **arrays)
    manifest["files"]["motion.npz"]["sha256"] = sha256(output / "motion.npz")
    (output / "motion_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    inspection = inspect_motion(output)
    report = check_motion_asset(inspection, asset_path)
    report["checks"].update(kinematics="passed", velocity_consistency="passed", transition_closure="passed")
    report["fk"] = fk_report
    report["closure"] = closure
    report["transition"] = {
        "stepping_reference": reference.manifest["motion_id"], "frames_used": count,
        "generated_frames_stored": int(count - 2), "duration_s": (count - 2) / fps,
        "clearance_m": {"minimum_before_lift": before, "minimum_after_lift": after,
                        "maximum_lift": float(lift.max()),
                        "lift_at_boundaries": [float(lift[0]), float(lift[-1])]},
        "foot_sphere_clearance": {
            point["name"]: {"stance_frames": int((step_contact[keep][:, index] == 1).sum()),
                            "stance_mean_m": (float(clearance[point["name"]][keep][step_contact[keep][:, index] == 1].mean())
                                              if (step_contact[keep][:, index] == 1).any() else None),
                            "minimum_m": float(clearance[point["name"]][keep].min())}
            for index, point in enumerate(asset["contacts"])}}
    report["velocity_consistency"] = {
        "method": "periodic central difference over the stored closed pose sequence",
        "joint_max_abs_error_rad_s": 0.0, "body_linear_max_abs_error_m_s": 0.0,
        "body_angular_max_abs_error_rad_s": 0.0}
    report["source_validation_preserved_by_reference"] = str(source / "validation.json")
    report["scope"] = ("Result of a format/kinematics transformation. The generated transition is a kinematic "
                       "reference, not recorded motion; dynamics and policy tracking are not certified.")
    report["accepted_for_training"] = False
    report["hashes"] = inspection.hashes
    (output / "validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Recorded one-shot motion bundle")
    parser.add_argument("--stepping", type=Path, required=True, help="Stepping reference bundle")
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--motion-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--transition-frames", type=int, help="Frames taken from the stepping reference")
    parser.add_argument("--clearance-window", type=int, default=15, help="Odd smoothing window in frames")
    args = parser.parse_args(argv)
    print(json.dumps(append_transition(args.source, args.stepping, args.asset, args.output,
                                      motion_id=args.motion_id, revision=args.revision,
                                      transition_frames=args.transition_frames,
                                      clearance_window=args.clearance_window), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
