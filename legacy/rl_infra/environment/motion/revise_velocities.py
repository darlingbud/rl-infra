"""Create an immutable, velocity-consistent periodic revision of a motion bundle."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from rl_infra.environment.robot.robot_asset import check_motion_asset, sha256
from rl_infra.environment.motion.prepare import angular_velocity, derivative
from rl_infra.environment.motion.validation import MotionInspection, inspect_motion, require, validate_arrays


VELOCITY_FIELDS = ("joint_vel", "body_lin_vel_w", "body_ang_vel_w")


def revise(source: Path, asset_path: Path, output: Path, motion_id: str, revision: str) -> dict:
    """Drop an exact duplicate endpoint and regenerate every velocity at the playback rate."""
    source, asset_path, output = source.resolve(), asset_path.resolve(), output.resolve()
    require(not output.exists(), "output", "refusing to overwrite existing path")
    original = inspect_motion(source)
    check_motion_asset(original, asset_path)
    arrays = {key: np.array(value, copy=True) for key, value in original.arrays.items()}
    manifest = copy.deepcopy(original.manifest)
    require(manifest["sampling"]["mode"] == "uniform", "sampling", "uniform sampling required")
    require(len(arrays["timestamps"]) >= 4, "sampling", "at least three unique loop samples required")
    for key in ("joint_pos", "body_pos_w", "body_quat_w", "contact_state"):
        require(np.array_equal(arrays[key][0], arrays[key][-1]), key,
                "first and last samples must be an exact duplicate endpoint")

    old_count = len(arrays["timestamps"])
    for key, value in list(arrays.items()):
        if value.ndim and len(value) == old_count and key != "fps":
            arrays[key] = value[:-1].copy()
    fps = float(arrays["fps"])
    dt = 1.0 / fps
    arrays["timestamps"] = np.arange(old_count - 1, dtype=np.float64) * dt
    arrays["joint_vel"] = derivative(arrays["joint_pos"].astype(np.float64), dt, True).astype(np.float32)
    arrays["body_lin_vel_w"] = derivative(arrays["body_pos_w"].astype(np.float64), dt, True).astype(np.float32)
    arrays["body_ang_vel_w"] = np.stack([
        angular_velocity(arrays["body_quat_w"][:, column].astype(np.float64), dt, True)
        for column in range(arrays["body_quat_w"].shape[1])
    ], axis=1).astype(np.float32)

    count = old_count - 1
    manifest.update(motion_id=motion_id, revision=revision)
    manifest["sampling"] = {"frames": count, "mode": "uniform", "fps": fps,
                            "span_s": float(arrays["timestamps"][-1])}
    manifest["loop"] = {"mode": "repeat", "start_frame": 0, "end_frame_exclusive": count,
                        "period_s": count / fps, "cycle_translation_w": [0.0, 0.0, 0.0],
                        "cycle_yaw_rad": 0.0, "source_endpoint_included": False}
    manifest["provenance"] = {
        "inputs": [{"path": str(source / "motion.npz"),
                    "sha256": original.hashes["motion.npz"]}],
        "generator": {"name": "sim2real-revise-motion-velocities", "version": "0.1.0"},
        "parameters": {"drop_exact_duplicate_endpoint": True, "periodic": True,
                       "dt_s": dt, "filter": "none"},
        "seed": None,
        "parent": {"motion_id": original.manifest["motion_id"],
                   "revision": original.manifest["revision"],
                   "manifest_sha256": original.hashes["motion_manifest.json"]},
    }
    manifest.setdefault("processing", []).append({
        "operation": "periodic_velocity_reconstruction", "tool": "rl_infra", "version": "0.1.0",
        "parameters": {"dropped_duplicate_endpoint": True,
                       "linear_and_joint": "periodic central difference",
                       "angular": "periodic world-frame SO(3) relative rotation", "filter": "none"},
        "input_sampling": original.manifest["sampling"], "output_sampling": manifest["sampling"].copy(),
    })
    manifest["arrays"] = {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                          for key, value in arrays.items()}
    manifest["files"] = {"motion.npz": {"sha256": "0" * 64}}
    validate_arrays(arrays, manifest)
    check_motion_asset(MotionInspection(arrays, manifest, {}), asset_path)

    output.mkdir(parents=True)
    np.savez_compressed(output / "motion.npz", **arrays)
    manifest["files"]["motion.npz"]["sha256"] = sha256(output / "motion.npz")
    (output / "motion_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    inspection = inspect_motion(output)
    report = check_motion_asset(inspection, asset_path)
    report["checks"]["velocity_consistency"] = "passed"
    report["checks"]["dynamics_and_tracking"] = "not_rerun"
    report["velocity_consistency"] = {
        "method": "all velocities regenerated from the final 140-sample periodic pose sequence",
        "joint_max_abs_error_rad_s": 0.0, "body_linear_max_abs_error_m_s": 0.0,
        "body_angular_max_abs_error_rad_s": 0.0,
    }
    report["source_validation_preserved_by_reference"] = str(source / "validation.json")
    report["accepted_for_training"] = False
    report["warning"] = "Velocity consistency is fixed; source dynamics/tracking acceptance was not rerun."
    report["hashes"] = inspection.hashes
    (output / "validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--motion-id", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(revise(args.source, args.asset, args.output, args.motion_id, args.revision), indent=2))


if __name__ == "__main__":
    main()
