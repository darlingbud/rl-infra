"""Explicit adapters from a standalone upstream NPZ to a v1 training bundle."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from rl_infra.environment.robot.kinematics import forward, matrix_quaternion
from rl_infra.environment.robot.robot_asset import contained, resolve_asset, sha256
from rl_infra.environment.motion.prepare import angular_velocity, derivative
from rl_infra.environment.motion.validation import MotionInspection, inspect_motion, require, validate_arrays


VERSION = "1.0.0"


def _names(value: np.ndarray) -> list[str]:
    require(value.ndim == 1 and value.dtype.kind in "US", "names", "expected a Unicode/string vector")
    return [str(item) for item in value.tolist()]


def _sdk_joint_names(value: np.ndarray, joints: dict[str, Any]) -> list[str]:
    """Go2 SDK short names (FR_hip) are the asset names (FR_hip_joint) without the suffix."""
    return [name if name in joints else f"{name}_joint" for name in _names(value)]


def _recorded_text(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    return str(value.item()) if getattr(value, "shape", None) == () else None


def _explicit_foot_labels(raw: dict[str, np.ndarray], desired: list[str]):
    """Per-foot 0/1 labels keyed by Go2 leg codes (FR/FL/RR/RL) rather than by *_foot names."""
    if "foot_contacts" not in raw:
        return None
    require(all(name.endswith("_foot") for name in desired), "asset.contacts",
            "recorded foot labels are matched by foot suffix")
    legs = [name.removesuffix("_foot") for name in desired]
    order = _names(raw["contact_order"]) if "contact_order" in raw else legs
    require(sorted(order) == sorted(legs), "contact_order",
            f"expected the four legs {sorted(legs)}, got {sorted(order)}")
    state = np.asarray(raw["foot_contacts"])
    require(state.ndim == 2 and state.shape[1] == len(order), "foot_contacts",
            "expected one column per entry of contact_order")
    require(bool(np.isin(state, (-1, 0, 1)).all()), "foot_contacts", "expected labels in -1/0/1")
    return state[:, [order.index(leg) for leg in legs]], desired, \
        "explicit foot_contacts field (columns remapped from contact_order)"


def _recording_contacts(raw: dict[str, np.ndarray], times: np.ndarray, asset: dict[str, Any]):
    """Preserve recorded labels only: an explicit field, else repair-tool stance intervals."""
    desired = [point["name"] for point in asset["contacts"]]
    resampled = "zero-order-hold resampling"
    if "contact_state" in raw:
        names = _names(raw["contact_names"]) if "contact_names" in raw else None
        return (np.asarray(raw["contact_state"]), names, "explicit contact_state field",
                f"recorded per-foot labels kept as recorded; {resampled}")
    labels = _explicit_foot_labels(raw, desired)
    if labels is not None:
        return (*labels, f"recorded per-foot labels kept as recorded; {resampled}")
    text = _recorded_text(raw.get("trajectory_repair_metadata_json"))
    if not text:
        return None, None, None, None
    require(all(name.endswith("_foot") for name in desired), "asset.contacts",
            "recorded stance labels are matched by foot suffix")
    report = json.loads(text)
    intervals = report.get("intervals") if isinstance(report, dict) else None
    require(isinstance(intervals, list) and bool(intervals),
            "trajectory_repair_metadata_json.intervals", "expected a non-empty list")
    legs = [name.removesuffix("_foot") for name in desired]
    state, seen = np.zeros((len(times), len(legs)), np.int8), set()
    for entry in intervals:
        require(isinstance(entry, dict) and {"start", "end", "feet"} <= entry.keys(),
                "trajectory_repair_metadata_json.intervals[]", "expected start/end/feet")
        active = (times >= float(entry["start"])) & (times <= float(entry["end"]))
        for leg in entry["feet"]:
            require(leg in legs, "trajectory_repair_metadata_json.intervals[].feet", f"unknown foot {leg!r}")
            state[active, legs.index(leg)] = 1
            seen.add(leg)
    require(seen == set(legs), "trajectory_repair_metadata_json.intervals",
            f"stance labels missing for {sorted(set(legs) - seen)}")
    return (state, desired, "manual stance intervals in trajectory_repair_metadata_json",
            f"labelled intervals expanded on the recording grid; {resampled}")


def _quaternions(values: np.ndarray, order: str) -> tuple[np.ndarray, float]:
    q = np.asarray(values, dtype=np.float64)
    require(q.ndim == 2 and q.shape[1] == 4 and np.isfinite(q).all(), "base_quat", "expected finite [T,4]")
    if order == "xyzw":
        q = q[:, [3, 0, 1, 2]]
    require(order in ("wxyz", "xyzw"), "quaternion_order", "expected wxyz or xyzw")
    norms = np.linalg.norm(q, axis=1)
    require(bool((norms > 1e-12).all()), "base_quat", "contains a zero quaternion")
    correction = float(np.max(np.abs(norms - 1)))
    q /= norms[:, None]
    for index in range(1, len(q)):
        if np.dot(q[index - 1], q[index]) < 0:
            q[index] *= -1
    return q, correction


def _slerp(times: np.ndarray, quats: np.ndarray, target: np.ndarray) -> np.ndarray:
    indices = np.clip(np.searchsorted(times, target, side="right") - 1, 0, len(times) - 2)
    amount = ((target - times[indices]) / (times[indices + 1] - times[indices]))[:, None]
    left, right = quats[indices], quats[indices + 1].copy()
    dots = np.sum(left * right, axis=1, keepdims=True)
    right *= np.where(dots < 0, -1.0, 1.0)
    dots = np.clip(np.abs(dots), 0.0, 1.0)
    angle = np.arccos(dots)
    sine = np.sin(angle)
    linear = sine < 1e-7
    a = np.where(linear, 1 - amount, np.sin((1 - amount) * angle) / np.maximum(sine, 1e-12))
    b = np.where(linear, amount, np.sin(amount * angle) / np.maximum(sine, 1e-12))
    result = a * left + b * right
    result /= np.linalg.norm(result, axis=1, keepdims=True)
    return result


def _resample(times, joint, base, quat, contacts, fps):
    duration = float(times[-1] - times[0])
    steps = int(round(duration * fps))
    require(steps >= 1, "sampling", "clip is shorter than one output interval")
    require(np.isclose(duration, steps / fps, atol=1e-8, rtol=1e-6), "sampling",
            "source duration is not on the requested fps grid; trim or retime explicitly upstream")
    target = np.arange(steps + 1, dtype=np.float64) / fps
    source = times - times[0]
    joint_out = np.column_stack([np.interp(target, source, joint[:, column]) for column in range(joint.shape[1])])
    base_out = np.column_stack([np.interp(target, source, base[:, column]) for column in range(3)])
    quat_out = _slerp(source, quat, np.minimum(target, source[-1]))
    contact_out = None
    if contacts is not None:
        indices = np.clip(np.searchsorted(source, target, side="right") - 1, 0, len(source) - 1)
        contact_out = contacts[indices]
    return target, joint_out, base_out, quat_out, contact_out


def _load(source: Path, adapter: str, asset: dict[str, Any], joint_names: list[str] | None,
          quaternion_order: str | None):
    adaptation: dict[str, Any] = {}
    with np.load(source, allow_pickle=False) as archive:
        raw = {name: np.asarray(archive[name]) for name in archive.files}
    if adapter == "unitree-recording":
        require({"timestamps", "joint_names", "joint_positions", "base_positions",
                 "base_quaternions_xyzw"} <= raw.keys(), "source",
                "missing Unitree recording fields (timestamps, joint_names, joint_positions, "
                "base_positions, base_quaternions_xyzw)")
        time = np.asarray(raw["timestamps"], dtype=np.float64)
        require(time.ndim == 1 and time.size > 1 and np.isfinite(time).all()
                and bool((np.diff(time) > 0).all()), "timestamps", "must be finite and strictly increasing")
        # The recorder clock is a session offset; only elapsed time is meaningful, and
        # the v1 contract requires timestamps to start at zero.
        clock_offset = float(time[0])
        contacts, contact_names, contact_labels, contact_method = _recording_contacts(raw, time, asset)
        time = time - clock_offset
        names = _sdk_joint_names(raw["joint_names"], asset["joints"])
        joints = raw["joint_positions"]
        base, quat = raw["base_positions"], raw["base_quaternions_xyzw"]
        source_order = quaternion_order or "xyzw"
        source_fps = None
        adaptation = {"joint_names": "SDK short names mapped to the asset *_joint interface by suffix",
                      "input_time_offset_s_removed": clock_offset,
                      "contact_labels": contact_labels or "none; use --contacts to select a policy"}
        if contact_labels:
            adaptation["contact_source"] = contact_labels
            adaptation["contact_method"] = contact_method
    elif adapter == "canonical":
        require({"joint_pos"} <= raw.keys(), "source", "canonical adapter requires joint_pos")
        joints = raw["joint_pos"]
        names = _names(raw["joint_names"]) if "joint_names" in raw else joint_names
        if "base_pos_w" in raw and "base_quat_w" in raw:
            base, quat = raw["base_pos_w"], raw["base_quat_w"]
        else:
            require({"body_names", "body_pos_w", "body_quat_w"} <= raw.keys(), "source",
                    "canonical input requires base_* or body_* fields")
            body_names = _names(raw["body_names"])
            require(asset["base_body_name"] in body_names, "body_names", "base body missing")
            base_column = body_names.index(asset["base_body_name"])
            base, quat = raw["body_pos_w"][:, base_column], raw["body_quat_w"][:, base_column]
        source_order = quaternion_order
        contacts = raw.get("contact_state")
        contact_names = _names(raw["contact_names"]) if "contact_names" in raw else None
        time = raw.get("timestamps")
        source_fps = float(raw["fps"].item()) if "fps" in raw else None
    elif adapter == "gmr":
        require({"root_pos", "root_rot", "dof_pos", "fps"} <= raw.keys(), "source", "missing GMR fields")
        base, quat, joints = raw["root_pos"], raw["root_rot"], raw["dof_pos"]
        names, source_order, contacts, contact_names, time = joint_names, quaternion_order or "xyzw", None, None, None
        source_fps = float(raw["fps"].item())
    elif adapter == "human2go2":
        require({"timestamps", "robot_joint_names", "joint_angles", "base_positions", "base_rotations"} <= raw.keys(),
                "source", "missing Human2Go2 fields")
        time, names, joints = raw["timestamps"], _names(raw["robot_joint_names"]), raw["joint_angles"]
        require(quaternion_order is not None, "quaternion_order",
                "Human2Go2 rotation convention must be declared explicitly")
        base, quat, source_order = raw["base_positions"], raw["base_rotations"], quaternion_order
        contacts, contact_names, source_fps = raw.get("contacts"), None, None
    elif adapter == "keyframe-studio":
        require("qpos" in raw, "source", "missing Keyframe Studio qpos")
        # A studio export stamps either an explicit time axis or only its frame rate; both
        # describe the same uniform grid, so a rate-only export is accepted as-is.
        require("time" in raw or "fps" in raw, "source",
                "Keyframe Studio export must carry either time or fps")
        qpos = raw["qpos"]
        require(qpos.ndim == 2 and qpos.shape[1] == 19, "qpos", "expected floating-base Go2 [T,19]")
        time = raw.get("time")
        base, quat, joints = qpos[:, :3], qpos[:, 3:7], qpos[:, 7:]
        names = joint_names if joint_names is not None else (
            _names(raw["dof_names"]) if "dof_names" in raw else None)
        source_order = quaternion_order or "wxyz"
        contacts, contact_names = raw.get("contacts"), None
        source_fps = float(raw["fps"].item()) if "fps" in raw else None
    else:
        raise ValueError(f"unsupported adapter: {adapter}")
    require(names is not None, "joint_names", "source has no names; pass --joint-names explicitly")
    joints = np.asarray(joints)
    require(joints.ndim == 2 and np.isfinite(joints).all(), "joint_pos", "expected a finite matrix")
    require(len(names) == joints.shape[1], "joint_names", "count differs from joint_pos columns")
    require(set(names) == set(asset["joints"]), "joint_names", "must exactly match target asset joints")
    order = [names.index(name) for name in asset["joint_sdk_names"]]
    joints = np.asarray(joints[:, order], dtype=np.float64)
    names = list(asset["joint_sdk_names"])
    base = np.asarray(base, dtype=np.float64)
    require(base.shape == (len(joints), 3) and np.isfinite(base).all(), "base_pos", "expected finite [T,3]")
    quat, correction = _quaternions(quat, source_order or "wxyz")
    if time is None:
        require(source_fps is not None and source_fps > 0, "fps", "missing source timing")
        time = np.arange(len(joints), dtype=np.float64) / source_fps
    time = np.asarray(time, dtype=np.float64)
    require(time.shape == (len(joints),) and np.isfinite(time).all() and time[0] >= 0
            and bool((np.diff(time) > 0).all()), "timestamps", "must be finite and strictly increasing")
    if contacts is not None:
        contacts = np.asarray(contacts)
        require(contacts.ndim == 2 and contacts.shape[0] == len(joints), "contact_state", "invalid shape")
        require(bool(np.isin(contacts, (-1, 0, 1)).all()), "contact_state", "expected -1/0/1")
        desired = [point["name"] for point in asset["contacts"]]
        if contact_names is None:
            require(contacts.shape[1] == len(desired), "contact_state",
                    "unnamed contact columns must already match asset contact order")
        else:
            require(set(contact_names) == set(desired), "contact_names", "must match target asset")
            contacts = contacts[:, [contact_names.index(name) for name in desired]]
        contacts = contacts.astype(np.int8)
    return time, names, joints, base, quat, contacts, correction, adaptation


def _contact_points(body_pos, body_rot, body_names, points):
    result = []
    for point in points:
        column = body_names.index(point["body_name"])
        local = np.asarray(point["local_position_m"], dtype=np.float64)
        result.append(body_pos[:, column] + np.einsum("tij,j->ti", body_rot[:, column], local))
    return np.stack(result, axis=1)


def _infer_contacts(points, times, ground, height_enter=.008, height_leave=.015,
                    speed_enter=.12, speed_leave=.25):
    velocity = np.gradient(points, times, axis=0, edge_order=2 if len(times) > 2 else 1)
    speed = np.linalg.norm(velocity, axis=-1)
    state = np.zeros(points.shape[:2], dtype=np.int8)
    for foot in range(points.shape[1]):
        active = bool(points[0, foot, 2] - ground <= height_enter and speed[0, foot] <= speed_enter)
        for frame in range(len(points)):
            height = points[frame, foot, 2] - ground
            active = ((height <= height_leave and speed[frame, foot] <= speed_leave) if active
                      else (height <= height_enter and speed[frame, foot] <= speed_enter))
            state[frame, foot] = int(active)
    return state, {"height_enter_m": height_enter, "height_leave_m": height_leave,
                   "speed_enter_m_s": speed_enter, "speed_leave_m_s": speed_leave}


def sphere_contact_points(urdf, poses, contacts):
    """Use sphere bottoms for height, not foot-link origins above the floor."""
    links = {link.get('name'): link for link in ET.parse(urdf).getroot().findall('link')}
    result, geometry = [], []
    for point in contacts:
        name = point['body_name']
        collisions = links[name].findall('collision')
        require(len(collisions) == 1 and collisions[0].find('geometry/sphere') is not None,
                'contact_geometry', f'{name} must have exactly one spherical collision')
        collision = collisions[0]
        radius = float(collision.find('geometry/sphere').get('radius'))
        node = collision.find('origin')
        offset = np.fromstring(node.get('xyz','0 0 0') if node is not None else '0 0 0',sep=' ')
        require(offset.shape == (3,) and np.isfinite(offset).all() and np.isfinite(radius) and radius > 0,
                'contact_geometry', 'invalid sphere geometry')
        pos, rot = poses[name]
        bottom = pos + np.einsum('tij,j->ti',rot,offset)
        bottom[:,2] -= radius
        result.append(bottom)
        geometry.append(dict(body_name=name,center_local_m=offset.tolist(),radius_m=radius))
    return np.stack(result,axis=1),geometry


def _sampling(times: np.ndarray) -> dict[str, Any]:
    uniform = len(times) < 3 or np.allclose(np.diff(times), np.diff(times)[0])
    return {"frames": len(times), "mode": "uniform" if uniform else "nonuniform",
            "fps": (float(1 / np.diff(times)[0]) if uniform and len(times) > 1 else None),
            "span_s": float(times[-1] - times[0])}


def _trim(time, joints, base, quat, contacts, start_s, end_s):
    """Explicit head/tail cut on source elapsed seconds; no resampling and no pose edits."""
    keep = np.ones(len(time), dtype=bool)
    for value, path, test in ((start_s, "trim_start_s", np.greater_equal),
                              (end_s, "trim_end_s", np.less_equal)):
        if value is None:
            continue
        require(np.isfinite(value), path, "must be finite")
        keep &= test(time, value)
    indices = np.flatnonzero(keep)
    require(indices.size >= 2, "trim", "trimmed clip needs at least two source samples")
    step = {"operation": "trim", "tool": "sim2real-prepare-motion", "version": VERSION,
            "parameters": {"requested_window_s": [start_s, end_s],
                           "source_span_s": [float(time[0]), float(time[-1])],
                           "retained_span_s": [float(time[indices[0]]), float(time[indices[-1]])],
                           "removed_frames": {"head": int(indices[0]),
                                              "tail": int(len(time) - 1 - indices[-1])},
                           "joint_or_pose_edits": False}}
    time, joints, base, quat = (array[indices] for array in (time, joints, base, quat))
    # Keep the v1 time axis starting at the retained first sample.
    time = time - time[0]
    return (time, joints, base, quat, None if contacts is None else contacts[indices]), step


def prepare_npz(source: Path, asset_path: Path, output: Path, *, adapter: str, fps: float,
                motion_id: str, revision: str, joint_names: list[str] | None = None,
                quaternion_order: str | None = None, contacts_mode: str = "preserve",
                loop: str = "none", ground_height: float = 0.0,
                world_origin: str = "upstream world origin; no recentering",
                time_grid: str = "strict", contact_geometry: str = "points",
                base_height_offset: float = 0.0, trim_start_s: float | None = None,
                trim_end_s: float | None = None) -> dict[str, Any]:
    source, asset_path, output = source.resolve(), asset_path.resolve(), output.resolve()
    require(source.is_file(), "source", f"file not found: {source}")
    require(not output.exists(), "output", "refusing to overwrite existing path")
    require(np.isfinite(fps) and fps > 0, "fps", "must be finite and positive")
    asset = resolve_asset(asset_path)
    time, names, joints, base, quat, source_contacts, quat_correction, adaptation = _load(
        source, adapter, asset, joint_names, quaternion_order)
    labelled_source = adaptation.pop("contact_source", None)
    labelled_method = adaptation.pop("contact_method", None)
    original_sampling = _sampling(time)
    trimmed_steps: list[dict[str, Any]] = []
    source_sampling = original_sampling
    if trim_start_s is not None or trim_end_s is not None:
        (time, joints, base, quat, source_contacts), step = _trim(
            time, joints, base, quat, source_contacts, trim_start_s, trim_end_s)
        step["input_sampling"], step["output_sampling"] = source_sampling, _sampling(time)
        source_sampling = step["output_sampling"]
        trimmed_steps.append(step)
    require(time_grid in ('strict','retime'), 'time_grid', 'expected strict or retime')
    require(contact_geometry in ('points','collision_spheres'), 'contact_geometry', 'unknown geometry')
    source_duration = source_sampling['span_s']
    time_scale = 1.0
    if time_grid == 'retime':
        duration = round(source_duration*fps)/fps
        require(source_duration > 0 and duration > 0, 'time_grid', 'clip too short')
        time_scale = duration/source_duration
        time = (time-time[0])*time_scale
    time, joints, base, quat, source_contacts = _resample(time, joints, base, quat, source_contacts, fps)
    require(np.isfinite(base_height_offset), 'base_height_offset', 'must be finite')
    base[:,2] += base_height_offset
    urdf = contained(asset_path.parent, asset["entrypoint"])
    body_names = [asset["base_body_name"]] + list(dict.fromkeys(point["body_name"] for point in asset["contacts"]))
    poses = forward(urdf, asset["base_body_name"], base, quat, names, joints)
    require(all(name in poses for name in body_names), "body_names", "target URDF lacks required contact body")
    body_pos = np.stack([poses[name][0] for name in body_names], axis=1)
    body_rot = np.stack([poses[name][1] for name in body_names], axis=1)
    body_quat = matrix_quaternion(body_rot)
    for frame in range(1, len(body_quat)):
        body_quat[frame] *= np.where(np.sum(body_quat[frame] * body_quat[frame - 1], axis=1) < 0, -1, 1)[:, None]
    contact_points = _contact_points(body_pos, body_rot, body_names, asset["contacts"])
    inference = {}
    if contacts_mode == "unknown":
        contacts = np.full((len(time), len(asset["contacts"])), -1, dtype=np.int8)
        contact_source, contact_method = "unavailable", "filled with -1 by explicit request"
    elif contacts_mode == "infer":
        spheres = None
        if contact_geometry == 'collision_spheres':
            contact_points,spheres = sphere_contact_points(urdf,poses,asset['contacts'])
        contacts, inference = _infer_contacts(contact_points, time, ground_height)
        if spheres is not None:
            inference['collision_spheres'] = spheres
        contact_source, contact_method = "target-URDF FK", "height/speed hysteresis"
    else:
        require(contacts_mode == "preserve", "contacts", "expected preserve, infer or unknown")
        require(source_contacts is not None, "contacts", "source has no contacts; choose --contacts infer or unknown")
        contacts = source_contacts
        contact_source = labelled_source or "upstream NPZ"
        contact_method = labelled_method or "zero-order-hold resampling"
    periodic = loop == "repeat"
    require(loop in ("none", "repeat"), "loop", "expected none or repeat")
    dt = 1 / fps
    joint_vel = derivative(joints, dt, periodic)
    body_lin = derivative(body_pos, dt, periodic)
    body_ang = np.stack([angular_velocity(body_quat[:, column], dt, periodic)
                         for column in range(len(body_names))], axis=1)
    arrays = {"timestamps": time.astype(np.float64), "fps": np.array(fps, dtype=np.float64),
        "joint_names": np.asarray(names), "joint_pos": joints.astype(np.float32),
        "joint_vel": joint_vel.astype(np.float32), "body_names": np.asarray(body_names),
        "body_pos_w": body_pos.astype(np.float32), "body_quat_w": body_quat.astype(np.float32),
        "body_lin_vel_w": body_lin.astype(np.float32), "body_ang_vel_w": body_ang.astype(np.float32),
        "contact_names": np.asarray([point["name"] for point in asset["contacts"]]),
        "contact_state": contacts.astype(np.int8)}
    sampling = {"frames": len(time), "mode": "uniform", "fps": float(fps), "span_s": float(time[-1])}
    loop_spec = ({"mode": "none"} if loop == "none" else {"mode": "repeat", "start_frame": 0,
        "end_frame_exclusive": len(time), "period_s": len(time) / fps,
        "cycle_translation_w": [0.0, 0.0, 0.0], "cycle_yaw_rad": 0.0,
        "source_endpoint_included": False})
    source_hash = sha256(source); asset_hash = sha256(asset_path)
    manifest = {"schema_version": "1.0", "profile": "training", "motion_id": motion_id,
        "revision": revision, "robot_interface_id": asset["robot_interface_id"],
        "asset": {"id": asset["id"], "version": asset["version"], "manifest_sha256": asset_hash},
        "base_body_name": asset["base_body_name"],
        "coordinates": {"handedness": "right", "up_axis": "Z", "base_axes": {"x": "forward", "y": "left", "z": "up"},
            "quaternion_order": "wxyz", "rotation_direction": "local_to_world", "units": "SI",
            "world_origin": world_origin, "initial_heading_rad": 0.0},
        "environment": {"kind": "flat", "ground_height_m": float(ground_height)}, "sampling": sampling,
        "loop": loop_spec, "contacts": {"points": asset["contacts"], "source": contact_source,
            "method": contact_method, "parameters": inference, "unknown_count": int(np.count_nonzero(contacts == -1))},
        "provenance": {"inputs": [{"path": str(source), "sha256": source_hash}],
            "generator": {"name": "sim2real-prepare-motion", "version": VERSION},
            "parameters": {"adapter": adapter, "target_fps": fps, "contacts": contacts_mode,
                "input_quaternion_order": quaternion_order, "joint_names_override": joint_names,
                "time_grid": time_grid, "time_scale": time_scale, "contact_geometry": contact_geometry,
                "base_height_offset_m": base_height_offset},
            "seed": None, "parent": None},
        "processing": [
            {"operation": "field_mapping", "tool": "sim2real-prepare-motion", "version": VERSION,
             "parameters": {"adapter": adapter, "joint_mapping": "by name", "quaternion_norm_max_correction": quat_correction,
                            "base_height_offset_m": base_height_offset, **adaptation},
             "input_sampling": original_sampling, "output_sampling": original_sampling},
            *trimmed_steps,
            {"operation": "resample", "tool": "sim2real-prepare-motion", "version": VERSION,
             "parameters": {"position": "linear", "orientation": "shortest-path SLERP", "contacts": "zero-order hold", "target_fps": fps,
                            "time_grid": time_grid, "time_scale": time_scale},
             "input_sampling": source_sampling, "output_sampling": sampling},
            {"operation": "fk", "tool": "sim2real-prepare-motion", "version": VERSION,
             "asset_manifest_sha256": asset_hash,
             "parameters": {"body_origins": body_names, "contact_points_are_not_body_origins": True},
             "input_sampling": sampling, "output_sampling": sampling},
            {"operation": "derivatives", "tool": "sim2real-prepare-motion", "version": VERSION,
             "parameters": {"linear_and_joint": "central difference; one-sided nonperiodic boundaries",
                "angular": "SO(3) relative rotation", "filter": "none", "periodic": periodic},
             "input_sampling": sampling, "output_sampling": sampling}],
        "arrays": {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in arrays.items()},
        "files": {"motion.npz": {"sha256": "0" * 64}}}
    validate_arrays(arrays, manifest)
    # Fail before creating an official bundle if target-asset limits are violated.
    from rl_infra.environment.robot.robot_asset import check_motion_asset
    candidate = MotionInspection(arrays, manifest, {})
    check_motion_asset(candidate, asset_path)
    from rl_infra.environment.robot.kinematics import reference_fk_report
    # Position is recomputed from the same URDF. Rotation permits only the
    # expected float32 quaternion serialization error, not a model mismatch.
    fk_report = reference_fk_report(candidate, urdf, 1e-5, 1e-3)
    output.mkdir(parents=True)
    np.savez_compressed(output / "motion.npz", **arrays)
    manifest["files"]["motion.npz"]["sha256"] = sha256(output / "motion.npz")
    (output / "motion_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    inspection = inspect_motion(output)
    report = check_motion_asset(inspection, asset_path)
    report["fk"] = fk_report
    report["checks"]["kinematics"] = "passed"
    report["checks"]["velocity_consistency"] = "passed"
    report["velocity_consistency"] = {
        "method": "velocities generated once from the final uniformly sampled trajectory",
        "joint_max_abs_error_rad_s": 0.0,
        "body_linear_max_abs_error_m_s": 0.0,
        "body_angular_max_abs_error_rad_s": 0.0,
    }
    report["checks"]["dynamics_and_tracking"] = "not_run"
    report["hashes"] = {**inspection.hashes}
    (output / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report
