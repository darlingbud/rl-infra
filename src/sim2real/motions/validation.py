"""Backend-independent structural inspection of motion protocol v1.

This module does not certify assets, kinematics, dynamics or training readiness.
It never repairs input data and never rewrites the inspected package.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np


class MotionValidationError(ValueError):
    """A protocol error with a field path suitable for CLI diagnostics."""


def require(condition: bool, path: str, message: str) -> None:
    if not condition:
        raise MotionValidationError(f"{path}: {message}")


def fields(value: Any, path: str, names: str) -> dict:
    require(isinstance(value, dict), path, "expected object")
    for name in names.split():
        require(name in value, f"{path}.{name}", "required field missing")
    return value


def nonempty(value: Any, path: str) -> None:
    require(isinstance(value, str) and bool(value.strip()), path, "expected nonempty string")


def number(value: Any, path: str) -> None:
    require(type(value) in (int, float) and math.isfinite(value), path, "expected finite number")


def digest(value: Any, path: str) -> None:
    require(isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value), path, "expected lowercase SHA256")


def vector(value: Any, path: str) -> None:
    require(isinstance(value, list) and len(value) == 3, path, "expected three numbers")
    for item in value:
        number(item, path)


def _pairs(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, f"manifest.{key}", "duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise MotionValidationError(f"manifest: non-finite JSON constant {value}")


def _manifest_schema(m: dict) -> None:
    fields(m, "manifest", "schema_version profile motion_id revision robot_interface_id asset "
           "base_body_name coordinates environment sampling loop contacts provenance processing arrays files")
    require(m["schema_version"] == "1.0", "schema_version", "only 1.0 is supported")
    require(m["profile"] in ("source", "training"), "profile", "expected source or training")
    for name in ("motion_id", "revision", "robot_interface_id", "base_body_name"):
        nonempty(m[name], name)
    asset = fields(m["asset"], "asset", "id version manifest_sha256")
    nonempty(asset["id"], "asset.id")
    nonempty(asset["version"], "asset.version")
    digest(asset["manifest_sha256"], "asset.manifest_sha256")
    c = fields(m["coordinates"], "coordinates", "handedness up_axis base_axes quaternion_order "
               "rotation_direction units world_origin initial_heading_rad")
    for key, expected in {"handedness": "right", "up_axis": "Z", "quaternion_order": "wxyz",
                          "rotation_direction": "local_to_world", "units": "SI"}.items():
        require(c[key] == expected, f"coordinates.{key}", f"expected {expected}")
    require(c["base_axes"] == {"x": "forward", "y": "left", "z": "up"},
            "coordinates.base_axes", "expected x forward, y left, z up")
    nonempty(c["world_origin"], "coordinates.world_origin")
    number(c["initial_heading_rad"], "coordinates.initial_heading_rad")
    ground = fields(m["environment"], "environment", "kind")
    require(ground["kind"] in ("flat", "terrain"), "environment.kind", "expected flat or terrain")
    if ground["kind"] == "flat":
        fields(ground, "environment", "ground_height_m")
        number(ground["ground_height_m"], "environment.ground_height_m")
    else:
        fields(ground, "environment", "terrain_id sha256")
        nonempty(ground["terrain_id"], "environment.terrain_id")
        digest(ground["sha256"], "environment.sha256")
    p = fields(m["provenance"], "provenance", "inputs generator parameters seed parent")
    require(isinstance(p["inputs"], list), "provenance.inputs", "expected list")
    for entry in p["inputs"]:
        fields(entry, "provenance.inputs[]", "path sha256")
        nonempty(entry["path"], "provenance.inputs[].path")
        digest(entry["sha256"], "provenance.inputs[].sha256")
    g = fields(p["generator"], "provenance.generator", "name version")
    nonempty(g["name"], "provenance.generator.name")
    nonempty(g["version"], "provenance.generator.version")
    require(isinstance(p["parameters"], dict), "provenance.parameters", "expected object")
    require(p["seed"] is None or type(p["seed"]) is int, "provenance.seed", "expected integer or null")
    if p["parent"] is not None:
        parent = fields(p["parent"], "provenance.parent", "motion_id revision manifest_sha256")
        nonempty(parent["motion_id"], "provenance.parent.motion_id")
        nonempty(parent["revision"], "provenance.parent.revision")
        digest(parent["manifest_sha256"], "provenance.parent.manifest_sha256")
    require(isinstance(m["processing"], list), "processing", "expected ordered list")
    for step in m["processing"]:
        fields(step, "processing[]", "operation tool version parameters input_sampling output_sampling")
        for key in ("operation", "tool", "version"):
            nonempty(step[key], f"processing[].{key}")
        for key in ("parameters", "input_sampling", "output_sampling"):
            require(isinstance(step[key], dict), f"processing[].{key}", "expected object")
        if step["operation"] == "fk":
            fields(step, "processing[fk]", "asset_manifest_sha256")
            require(step["asset_manifest_sha256"] == asset["manifest_sha256"],
                    "processing[fk].asset_manifest_sha256", "asset mismatch")


def validate_arrays(arrays: dict[str, np.ndarray], manifest: dict) -> None:
    """Validate in-memory data without interpreting or modifying its values."""
    m = manifest
    _manifest_schema(m)
    training = m["profile"] == "training"
    expected = set("timestamps joint_names joint_pos contact_names contact_state".split())
    expected.update(("fps joint_vel body_names body_pos_w body_quat_w body_lin_vel_w body_ang_vel_w"
                     if training else "base_pos_w base_quat_w").split())
    require(expected <= arrays.keys(), "arrays", f"missing {sorted(expected - arrays.keys())}")
    extra = arrays.keys() - expected
    require(all(key.startswith("ext_") for key in extra), "arrays", f"unsupported fields {sorted(extra)}")
    require(isinstance(m["arrays"], dict) and m["arrays"].keys() == arrays.keys(),
            "manifest.arrays", "must describe exactly the NPZ fields")
    for key, value in arrays.items():
        require(isinstance(value, np.ndarray), key, "expected ndarray")
        require(value.dtype.kind in "fiubU", key, "unsupported dtype or object array")
        if value.dtype.kind != "U":
            require(bool(np.isfinite(value).all()), key, "contains non-finite values")
        spec = fields(m["arrays"][key], f"arrays.{key}", "shape dtype")
        require(spec["shape"] == list(value.shape) and spec["dtype"] == str(value.dtype),
                f"arrays.{key}", "shape/dtype differs from manifest")
        if key in extra:
            nonempty(spec.get("description"), f"arrays.{key}.description")

    def array(key: str, shape: tuple, dtypes: tuple[str, ...]) -> np.ndarray:
        value = arrays[key]
        require(value.shape == shape, key, f"expected shape {shape}, got {value.shape}")
        require(str(value.dtype) in dtypes, key, f"expected dtype in {dtypes}, got {value.dtype}")
        return value

    def names(key: str) -> list[str]:
        value = arrays[key]
        require(value.ndim == 1 and value.size > 0 and value.dtype.kind == "U", key,
                "expected nonempty 1D Unicode names")
        result = value.tolist()
        require(all(x.strip() for x in result) and len(set(result)) == len(result), key,
                "names must be nonempty and unique")
        return result

    t = arrays["timestamps"]
    require(t.ndim == 1 and t.size >= 2, "timestamps", "expected at least two frames")
    array("timestamps", (t.size,), ("float64",))
    require(t[0] == 0 and bool((np.diff(t) > 0).all()), "timestamps", "must start at 0 and strictly increase")
    joints, contacts = names("joint_names"), names("contact_names")
    floats = ("float32",) if training else ("float32", "float64")
    array("joint_pos", (len(t), len(joints)), floats)
    states = array("contact_state", (len(t), len(contacts)), ("int8",))
    require(bool(np.isin(states, (-1, 0, 1)).all()), "contact_state", "expected -1, 0 or 1")
    if training:
        bodies = names("body_names")
        require(m["base_body_name"] in bodies, "body_names", "base_body_name is missing")
        array("joint_vel", (len(t), len(joints)), floats)
        for key in ("body_pos_w", "body_lin_vel_w", "body_ang_vel_w"):
            array(key, (len(t), len(bodies), 3), floats)
        quat = array("body_quat_w", (len(t), len(bodies), 4), floats)
        fps = float(array("fps", (), ("float64",)))
    else:
        array("base_pos_w", (len(t), 3), floats)
        quat = array("base_quat_w", (len(t), 4), floats)
        fps = None
    require(bool((np.abs(np.linalg.norm(quat.astype(np.float64), axis=-1) - 1) <= 1e-5).all()),
            "quaternion", "must have unit norm within 1e-5")
    require(bool((np.sum(quat[1:].astype(np.float64) * quat[:-1], axis=-1) >= 0).all()),
            "quaternion", "adjacent signs are discontinuous")

    s = fields(m["sampling"], "sampling", "frames mode fps span_s")
    require(type(s["frames"]) is int and s["frames"] == len(t), "sampling.frames", "frame count mismatch")
    number(s["span_s"], "sampling.span_s")
    require(np.isclose(s["span_s"], t[-1], atol=1e-8, rtol=1e-6), "sampling.span_s", "time span mismatch")
    require(s["mode"] in ("uniform", "nonuniform"), "sampling.mode", "unknown sampling mode")
    require(not training or s["mode"] == "uniform", "sampling.mode", "training requires uniform sampling")
    if s["mode"] == "uniform":
        number(s["fps"], "sampling.fps")
        require(s["fps"] > 0, "sampling.fps", "must be positive")
        require(bool(np.allclose(t, np.arange(len(t)) / s["fps"], atol=1e-8, rtol=1e-6)),
                "sampling.fps", "timestamps do not match fps")
        require(fps is None or fps == s["fps"], "fps", "array and manifest differ")
    else:
        require(s["fps"] is None, "sampling.fps", "nonuniform source requires null")

    c = fields(m["contacts"], "contacts", "points source method parameters unknown_count")
    require(isinstance(c["points"], list) and len(c["points"]) == len(contacts), "contacts.points", "count mismatch")
    for name, point in zip(contacts, c["points"]):
        fields(point, "contacts.points[]", "name body_name local_position_m")
        require(point["name"] == name, "contacts.points[].name", "order differs from contact_names")
        nonempty(point["body_name"], "contacts.points[].body_name")
        vector(point["local_position_m"], "contacts.points[].local_position_m")
    for key in ("source", "method"):
        nonempty(c[key], f"contacts.{key}")
    require(isinstance(c["parameters"], dict), "contacts.parameters", "expected object")
    require(type(c["unknown_count"]) is int and c["unknown_count"] == int((states == -1).sum()),
            "contacts.unknown_count", "unknown label count mismatch")
    loop = fields(m["loop"], "loop", "mode")
    require(loop["mode"] in ("none", "repeat"), "loop.mode", "expected none or repeat")
    if loop["mode"] == "repeat":
        fields(loop, "loop", "start_frame end_frame_exclusive period_s cycle_translation_w cycle_yaw_rad source_endpoint_included")
        start, end = loop["start_frame"], loop["end_frame_exclusive"]
        require(type(start) is int and type(end) is int and 0 <= start < end <= len(t), "loop", "invalid frame interval")
        number(loop["period_s"], "loop.period_s")
        require(loop["period_s"] > 0, "loop.period_s", "must be positive")
        vector(loop["cycle_translation_w"], "loop.cycle_translation_w")
        number(loop["cycle_yaw_rad"], "loop.cycle_yaw_rad")
        require(type(loop["source_endpoint_included"]) is bool, "loop.source_endpoint_included", "expected boolean")
        if training:
            require(np.isclose(loop["period_s"], (end - start) / fps, atol=1e-8, rtol=1e-6),
                    "loop.period_s", "must equal interval frame count / fps")
    events = m.get("events", [])
    require(isinstance(events, list), "events", "expected list")
    for event in events:
        fields(event, "events[]", "name time_s source")
        nonempty(event["name"], "events[].name")
        nonempty(event["source"], "events[].source")
        number(event["time_s"], "events[].time_s")
        require(0 <= event["time_s"] <= t[-1], "events[].time_s", "outside sampled time range")
        if "frame_index" in event:
            index = event["frame_index"]
            require(type(index) is int and 0 <= index < len(t), "events[].frame_index", "invalid index")
            require(np.isclose(event["time_s"], t[index], atol=1e-8, rtol=1e-6), "events[]", "frame and time differ")


@dataclass
class MotionInspection:
    arrays: dict[str, np.ndarray]
    manifest: dict
    hashes: dict[str, str]

    def report(self) -> dict:
        return {
            "schema_version": "1.0", "tool": "sim2real-motion", "tool_version": "0.1.0",
            "status": "partial", "training_ready": False,
            "motion_id": self.manifest["motion_id"], "revision": self.manifest["revision"],
            "profile": self.manifest["profile"], "hashes": self.hashes,
            "checks": {"structure": "passed", "time_and_rotation": "passed",
                       "asset_resolution": "not_run", "kinematics": "not_run",
                       "task_requirements": "not_run", "dynamics_and_tracking": "not_run"},
            "tolerances": {"time_atol_s": 1e-8, "time_rtol": 1e-6, "quaternion_norm_atol": 1e-5},
        }


def inspect_motion(directory: str | Path) -> MotionInspection:
    """Read a package for inspection only; success is not training admission."""
    root = Path(directory)
    try:
        raw = (root / "motion_manifest.json").read_bytes()
        manifest = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_invalid_constant)
        _manifest_schema(manifest)
        file_spec = fields(manifest["files"], "files", "motion.npz")["motion.npz"]
        fields(file_spec, "files.motion.npz", "sha256")
        digest(file_spec["sha256"], "files.motion.npz.sha256")
        # Hash and parse the same opened file, rather than reopening a replaced path.
        with (root / "motion.npz").open("rb") as stream:
            sha = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(chunk)
            require(sha.hexdigest() == file_spec["sha256"], "motion.npz.sha256", "checksum mismatch")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                require(len(set(archive.files)) == len(archive.files), "motion.npz", "duplicate array names")
                arrays = {name: archive[name] for name in archive.files}
        validate_arrays(arrays, manifest)
        for value in arrays.values():
            value.setflags(write=False)
        return MotionInspection(arrays, manifest, {"motion.npz": sha.hexdigest(),
                                "motion_manifest.json": hashlib.sha256(raw).hexdigest()})
    except MotionValidationError:
        raise
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as exc:
        raise MotionValidationError(f"{root}: {exc}") from exc
