"""Joint-zero identification from static standing recordings.

A standing pose pins every joint, so the difference between the angle a robot reports
and the reference angle for the same posture is not one number but a sum of two:

* a **zero offset** - the motor's own zero versus the asset convention. It is a coordinate
  shift, so it is the same in every posture and can be compensated globally;
* a **PD droop** - at rest the servo holds ``Kp * (target - reported)`` against the load,
  so the joint settles ``tau_load / Kp`` away from the target. It changes with the posture
  and the gains, so it must *not* be reused in another posture.

Recordings that carry joint torques separate the two: at rest ``tau = Kp * (target - q)``,
so ``droop = tau / Kp`` and ``zero = offset + tau / Kp`` (the sign that makes the droop push
the reported angle past the target). Static friction bounds how well any resting
measurement can do: the joint only moves once the servo overcomes stiction, so a single
posture determines the offset to within roughly ``+/- tau_friction / Kp``. That is why the
tool asks for repetitions and reports their scatter.

The reference posture comes from the training package itself (its stationary frames), so
the offsets are expressed in exactly the convention the policy was trained in. Nothing
here commands the robot: recordings in, a table out.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rl_infra.motions.validation import inspect_motion, require

TOOL = "sim2real-joint-zero"
VERSION = "0.2.0"
# Column names seen in the recordings this repository produces or imports, newest first.
POSITION_KEYS = ("joint_positions", "joint_position", "joint_pos")
TORQUE_KEYS = ("joint_torques", "joint_torques_est", "tau_est", "joint_torque")
TIME_KEYS = ("timestamps", "timestamp_us")
JOINT_TYPES = ("hip", "thigh", "calf")
# Above this offset a joint is worth compensating; above this scatter the measurement is
# not repeatable enough to compensate (assembly clearance, compliance, or an unsteady hold).
OFFSET_THRESHOLD_RAD = 0.02
SCATTER_THRESHOLD_RAD = 0.01
# Below this an offset is arithmetic noise rather than a value: it carries no usable sign.
NOISE_FLOOR_RAD = 1e-3
DEFAULT_SETTLE_S = 0.5
DEFAULT_MAX_DRIFT_RAD = 0.02


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_segment(path: Path) -> dict[str, Any]:
    """Read one recording: joint positions, their names, a relative clock, and torques if present."""
    path = Path(path)
    require(path.is_file(), "segment", f"{path} is not a file")
    with np.load(path, allow_pickle=False) as archive:
        raw = {name: np.asarray(archive[name]) for name in archive.files}
    key = next((name for name in POSITION_KEYS if name in raw), None)
    require(key is not None, "segment",
            f"{path.name}: needs one of {', '.join(POSITION_KEYS)}")
    joints = np.asarray(raw[key], dtype=np.float64)
    require(joints.ndim == 2 and joints.shape[0] > 1, "joint_positions",
            f"{path.name}: {key} must be [T,J] with T>1")
    require(bool(np.isfinite(joints).all()), "joint_positions", f"{path.name}: non-finite values")
    torque_key = next((name for name in TORQUE_KEYS if name in raw), None)
    torques = None
    if torque_key is not None and raw[torque_key].shape == joints.shape:
        torques = np.asarray(raw[torque_key], dtype=np.float64)
    time_key = next((name for name in TIME_KEYS if name in raw), None)
    if time_key == "timestamp_us":
        times = raw[time_key].astype(np.float64) / 1e6          # the raw SDK clock is microseconds
    elif time_key is not None:
        times = np.asarray(raw[time_key], dtype=np.float64)
    else:
        times = np.arange(len(joints), dtype=np.float64) * 0.02  # assumed 50 Hz; reported below
    require(times.shape == (len(joints),) and bool((np.diff(times) > 0).all()),
            "timestamps", f"{path.name}: expected strictly increasing per-sample times")
    names = raw.get("joint_names")
    names = [str(name) for name in names] if getattr(names, "ndim", 0) == 1 else None
    return {"path": str(path), "times": times - times[0], "joints": joints, "names": names,
            "torques": torques, "torque_source": torque_key,
            "time_source": time_key or "assumed 50 Hz uniform grid", "sha256": sha256(path)}


def stable_window(segment: dict[str, Any], settle_s: float, max_drift_rad: float) -> dict[str, Any]:
    """Drop the settling transient, then insist that what remains is actually static."""
    times, joints = segment["times"], segment["joints"]
    start = int(np.searchsorted(times, times[0] + settle_s, side="left"))
    window = joints[start:]
    require(len(window) >= 2, "segment",
            f"{segment['path']}: no samples left after the {settle_s}s settling window")
    drift = float(np.ptp(window, axis=0).max())
    torque = None if segment["torques"] is None else segment["torques"][start:].mean(0)
    return {"settle_index": start, "samples": int(len(window)), "seconds": float(times[-1] - times[start]),
            "drift_rad": drift, "steady": drift <= max_drift_rad, "mean_rad": window.mean(0),
            "mean_torque": torque}


def reference_stance(motion_path: Path) -> dict[str, Any]:
    """The training package's own stationary stance, in the order its joints are stored."""
    motion = inspect_motion(Path(motion_path))
    arrays = motion.arrays
    require("joint_vel" in arrays, "motion", f"{motion_path}: needs a training package with velocities")
    speed = np.abs(np.asarray(arrays["joint_vel"], dtype=np.float64)).max(1)
    threshold = max(0.05, 0.1 * float(np.percentile(speed, 90)))
    mask = speed <= threshold
    require(bool(mask.any()), "motion", f"{motion_path}: no stationary frames to take the stance from")
    return {"names": [str(name) for name in arrays["joint_names"]],
            "joints_rad": np.asarray(arrays["joint_pos"], dtype=np.float64)[mask].mean(0),
            "source": f"{Path(motion_path).name}: {int(mask.sum())} of {len(speed)} frames at rest"}


def _ordered(segment: dict[str, Any], names: Sequence[str], count: int) -> tuple[np.ndarray, str]:
    """Reorder a segment's columns onto the reference joint order."""
    if segment["names"] is not None:
        missing = [name for name in names if name not in segment["names"]]
        require(not missing, "joint_names", f"{Path(segment['path']).name}: missing {missing}")
        return np.array([segment["names"].index(name) for name in names]), "by name"
    require(segment["joints"].shape[1] == count, "joint_positions",
            f"{Path(segment['path']).name}: {segment['joints'].shape[1]} columns for {count} joints")
    return np.arange(count), "assumed to follow the reference order (no joint_names in the file)"


def holdings(values: Sequence[float] | None, count: int) -> np.ndarray | None:
    """Broadcast the holding gains, either one value or one per joint."""
    if values is None:
        return None
    gains = np.asarray(values, dtype=np.float64)
    require(gains.size in (1, count), "holding_kp", f"expected 1 or {count} gains, got {gains.size}")
    require(bool((gains > 0).all()), "holding_kp", "gains must be positive")
    return np.full(count, float(gains[0])) if gains.size == 1 else gains


def identify(segments: Sequence[dict[str, Any]], times: Sequence[dict[str, Any]],
             reference: dict[str, Any], holding_kp: np.ndarray | None = None) -> dict[str, Any]:
    """Per-joint offset, the torque-derived droop that explains part of it, and the scatter.

    ``offset`` is what the robot reports minus the reference stance; ``droop`` is
    ``tau / Kp`` measured under the gains declared for the hold; ``zero`` removes the droop
    and is the part that may be compensated in every posture.
    """
    names, reference_q = reference["names"], np.asarray(reference["joints_rad"], dtype=np.float64)
    require(len(segments) == len(times), "segments", "windows and segments must pair up")
    offsets, torques, used = [], [], []
    for segment, window in zip(segments, times):
        if not window["steady"]:
            continue
        order, how = _ordered(segment, names, len(names))
        offsets.append(window["mean_rad"][order] - reference_q)
        torques.append(None if window["mean_torque"] is None else window["mean_torque"][order])
        used.append({"path": segment["path"], "seconds": window["seconds"],
                     "samples": window["samples"], "drift_rad": window["drift_rad"], "joint_order": how})
    require(len(offsets) >= 1, "segments",
            "every segment was rejected as unsteady; re-record with the robot standing still")
    table = np.stack(offsets)
    offsets_rad = table.mean(0)
    scatter_rad = table.std(0) if len(table) > 1 else np.zeros(len(names))
    droop_rad = None
    if holding_kp is not None and all(value is not None for value in torques):
        # At rest tau = Kp * (target - reported), so the reported angle sits tau/Kp past the
        # target: offset = zero - droop, hence zero = offset + tau / Kp.
        droop_rad = np.stack(torques).mean(0) / holding_kp
    joints = []
    for index, name in enumerate(names):
        entry = {
            "name": name,
            "reference_rad": float(reference_q[index]),
            "offset_rad": float(offsets_rad[index]),
            "offset_deg": float(np.degrees(offsets_rad[index])),
            "scatter_rad": float(scatter_rad[index]),
        }
        if droop_rad is not None:
            entry["mean_torque_nm"] = float(np.stack(torques).mean(0)[index])
            entry["droop_rad"] = float(droop_rad[index])
            entry["zero_rad"] = float(offsets_rad[index] + droop_rad[index])
            entry["zero_deg"] = float(np.degrees(offsets_rad[index] + droop_rad[index]))
        compensated = entry.get("zero_rad", entry["offset_rad"])
        entry["needs_compensation"] = bool(abs(compensated) > OFFSET_THRESHOLD_RAD)
        entry["repeatable"] = bool(scatter_rad[index] <= SCATTER_THRESHOLD_RAD)
        joints.append(entry)
    return {"joints": joints, "segments_used": used, "segments_rejected": len(segments) - len(used),
            "offsets_rad": offsets_rad, "droop_rad": droop_rad, "holding_kp": holding_kp}


def pattern(joints: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Same-signed offsets within a joint type look like a load droop, scattered ones like zeros.

    Gravity loads are symmetric across the four legs, so a pose-driven droop keeps the same
    sign on all four hips (or thighs, or calves). A per-motor zero or a stiction deadband has
    no reason to agree across legs.
    """
    key = "zero_rad" if joints and "zero_rad" in joints[0] else "offset_rad"
    types = {}
    for kind in JOINT_TYPES:
        members = [joint for joint in joints if joint["name"].endswith(f"_{kind}_joint")]
        if len(members) < 2:
            continue
        values = [joint[key] for joint in members]
        # Values inside the noise floor carry no sign, and a partial group cannot show a
        # four-leg pattern: both cases have to stay unclassified.
        meaningful = [value for value in values if abs(value) > NOISE_FLOOR_RAD]
        enough = len(meaningful) == len(members)
        agree = bool(enough) and (all(value > 0 for value in meaningful)
                                  or all(value < 0 for value in meaningful))
        if not enough:
            verdict = (f"only {len(meaningful)} of {len(members)} legs are above the noise floor "
                       f"({NOISE_FLOOR_RAD} rad) - nothing to classify")
        elif agree:
            verdict = "looks like a pose/load droop - do not reuse in other postures"
        else:
            verdict = "signs scatter across legs - consistent with per-motor zero or stiction deadband"
        types[kind] = {"joints": [joint["name"] for joint in members], "values_rad": values,
                       "classified": len(meaningful), "same_sign": agree, "verdict": verdict}
    droop_like = [kind for kind, value in types.items() if value["same_sign"]]
    return {"basis": key, "by_joint_type": types,
            "verdict": ("signs scatter across legs: consistent with per-motor zero offsets "
                        "or a stiction deadband" if not droop_like else
                        f"same-signed within {'/'.join(droop_like)}: looks like a pose/load droop, "
                        "do not reuse those offsets in other postures")}


def report(segments: Sequence[dict[str, Any]], windows: Sequence[dict[str, Any]],
           reference: dict[str, Any], thresholds: dict[str, Any],
           holding_kp: np.ndarray | None = None) -> dict[str, Any]:
    """Everything a caller needs to reproduce and act on the identification."""
    result = identify(segments, windows, reference, holding_kp)
    key = "zero_rad" if result["droop_rad"] is not None else "offset_rad"
    offsets = {joint["name"]: joint[key] for joint in result["joints"]}
    payload = {
        "operation": "joint_zero_identification", "tool": TOOL, "version": VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": "mean(reported stance - reference stance) over static recordings",
        "offset_meaning": ("zero = offset + tau/Kp (droop removed with the declared holding gains)"
                           if result["droop_rad"] is not None else
                           "offset = zero + droop; pass --holding-kp to separate the droop"),
        "thresholds": thresholds,
        "reference": {"source": reference["source"], "joints_rad": reference["joints_rad"].tolist()},
        "holding_kp": None if result["holding_kp"] is None else result["holding_kp"].tolist(),
        "segments_used": result["segments_used"], "segments_rejected": result["segments_rejected"],
        "joints": result["joints"],
        "pattern": pattern(result["joints"]),
        # Consumed by the deployment path as q_policy = q_reported - offset, target_sdk = target_policy + offset.
        "hardware_calibration": {
            "kind": "joint_zero_offsets", "units": "rad", "basis": key,
            "convention": "q_policy = q_reported - offset; target_sdk = target_policy + offset",
            "joints": [joint["name"] for joint in result["joints"]],
            "offsets_rad": offsets,
        },
    }
    return payload
