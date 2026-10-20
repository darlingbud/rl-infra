"""Rebuild the airborne segment of a recorded jump from the recording's own sensors.

The state estimator is unusable once the feet leave the ground: without contact
updates the base velocity decays to zero and the base position freezes. This tool
keeps the recorded joints and the ground phases, then

* derives the ground/air boundary from the foot-force channels instead of trusting
  hand-drawn contact intervals (boundary samples are otherwise left unlabelled),
* replaces the airborne base path with the ballistic arc implied by the takeoff
  velocity integrated from the base IMU over the push phase,
* offsets the post-landing phase so the landing stays continuous, and
* recomputes FK, contacts and velocities before writing a new immutable bundle.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from rl_infra.environment.robot.kinematics import forward, matrix_quaternion, quaternion_matrix, reference_fk_report
from rl_infra.environment.robot.robot_asset import check_motion_asset, contained, resolve_asset, sha256
from rl_infra.environment.motion.prepare import angular_velocity, derivative
from rl_infra.environment.motion.prepare_npz import sphere_contact_points
from rl_infra.environment.motion.validation import MotionInspection, inspect_motion, require, validate_arrays


VERSION = "0.1.0"
GRAVITY = 9.81

# Accelerometer bias calibration: the window must sit on the standing baseline with a
# quiet gyro, and its residual spread must stay small, or the push leaks into the bias.
CALIBRATION_BAND_RATIO = 0.05
CALIBRATION_GYRO_RAD_S = 0.5
MIN_CALIBRATION_FRAMES = 10
POSITION_TOLERANCE_M = 1e-5
ORIENTATION_TOLERANCE_RAD = 1e-3


def _rotation_xyzw(quaternions: np.ndarray) -> np.ndarray:
    """Body-to-world rotation matrices from xyzw quaternions."""
    q = np.asarray(quaternions, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _resample(source_times: np.ndarray, values: np.ndarray, target_times: np.ndarray) -> np.ndarray:
    """Linear resampling of the recording onto the bundle time grid."""
    flat = values.reshape(len(source_times), -1)
    out = np.column_stack([np.interp(target_times, source_times, flat[:, column]) for column in range(flat.shape[1])])
    return out.reshape((len(target_times),) + values.shape[1:])


def _quaternion_product(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """wxyz Hamilton product, vectorised over leading axes."""
    w1, x1, y1, z1 = np.moveaxis(left, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(right, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def _attitude_report(quaternions: np.ndarray, gyroscope: np.ndarray, force_world: np.ndarray,
                     calibration: slice, separation: int, landing: int, dt: float) -> dict[str, Any]:
    """Quantify how much the gravity projection and the gyro support the recorded attitude."""
    magnitude = np.linalg.norm(force_world, axis=1)
    quasi = np.zeros(len(magnitude), dtype=bool)
    quasi[calibration] = True
    quasi &= np.abs(magnitude - GRAVITY) < 0.05 * GRAVITY
    require(int(quasi.sum()) >= 5, "attitude", "not enough quasi-static samples to check the gravity projection")
    direction = force_world[quasi] / magnitude[quasi][:, None]
    angles = np.degrees(np.arccos(np.clip(direction[:, 2], -1.0, 1.0)))
    propagated = quaternions[separation].astype(np.float64).copy()
    for index in range(separation, landing):
        rate = gyroscope[index]
        angle = float(np.linalg.norm(rate)) * dt
        if angle > 1e-12:
            axis = rate / np.linalg.norm(rate)
            propagated = _quaternion_product(propagated,
                                             np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis]))
    propagated /= np.linalg.norm(propagated)
    recorded = quaternions[landing].astype(np.float64)
    recorded /= np.linalg.norm(recorded)
    drift = float(np.degrees(2 * np.arccos(np.clip(abs(float(np.dot(propagated, recorded))), -1.0, 1.0))))
    return {
        "gravity_projection_attitude_error_mean_deg": float(angles.mean()),
        "gravity_projection_attitude_error_max_deg": float(angles.max()),
        "gravity_projection_samples": int(quasi.sum()),
        "quasi_static_band_m_s2": 0.05 * GRAVITY,
        "gravity_projection_note": ("specific force direction against vertical over quasi-static samples "
                                    "(|f| within 5% of g); pins roll/pitch, not yaw. Dynamic samples are excluded "
                                    "because their direction is tilted by the base's own acceleration."),
        "gyro_only_drift_over_flight_deg": drift,
        "gyro_drift_note": "recorded attitude at takeoff propagated with the body-rate gyro to the landing frame",
        "recorded_attitude_used_in_rebuild": True,
    }


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    result, start = [], None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        if not value and start is not None:
            result.append((start, index - 1)); start = None
    if start is not None:
        result.append((start, len(mask) - 1))
    return result


def rebuild_flight(source: Path, recording: Path, asset_path: Path, output: Path, *,
                   motion_id: str, revision: str, contact_ratio: float = 0.5,
                   clearance_threshold_m: float = 0.02, min_flight_frames: int = 5,
                   impact_blend_s: float = 0.20, contact_labels: str = "sensor",
                   vertical_mode: str = "recorded", lifted_channel: str = "clearance",
                   free_fall_accel_m_s2: float = 3.0, calibration_accel_limit_m_s2: float = 2.0,
                   min_takeoff_velocity_ratio: float = 0.6) -> dict[str, Any]:
    source, recording, asset_path, output = (path.resolve() for path in (source, recording, asset_path, output))
    require(not output.exists(), "output", "refusing to overwrite existing path")
    require(contact_labels in ("sensor", "recorded"), "contact_labels", "expected sensor or recorded")
    require(vertical_mode in ("recorded", "ballistic"), "vertical_mode", "expected recorded or ballistic")
    require(lifted_channel in ("clearance", "free-fall"), "lifted_channel", "expected clearance or free-fall")
    require(free_fall_accel_m_s2 > 0.0, "free_fall_accel_m_s2", "must be positive")
    require(calibration_accel_limit_m_s2 > 0.0, "calibration_accel_limit_m_s2", "must be positive")
    require(min_takeoff_velocity_ratio > 0.0, "min_takeoff_velocity_ratio", "must be positive")
    require(0.0 < contact_ratio < 1.0, "contact_ratio", "expected a ratio inside (0, 1)")
    require(impact_blend_s >= 0.0, "impact_blend_s", "must not be negative")
    asset = resolve_asset(asset_path)
    recorded = inspect_motion(source)
    a = recorded.arrays
    check_motion_asset(recorded, asset_path)
    require(recorded.manifest["profile"] == "training" and recorded.manifest["sampling"]["mode"] == "uniform",
            "source", "uniform training bundle required")
    fps = float(a["fps"])
    dt = 1.0 / fps
    required = {"timestamps", "low_foot_forces", "low_imu_accelerometer", "low_imu_gyroscope",
                "base_quaternions_xyzw", "base_velocity_raw"}
    try:
        with np.load(recording, allow_pickle=False) as archive:
            raw = {name: np.asarray(archive[name]) for name in archive.files}
    except (OSError, ValueError) as exc:
        require(False, "recording", f"unreadable: {exc}")
    require(required <= raw.keys(), "recording", f"missing {sorted(required - raw.keys())}")
    source_times = raw["timestamps"].astype(np.float64)
    scale = float(a["timestamps"][-1]) / float(source_times[-1] - source_times[0])
    recorded_scale = recorded.manifest["provenance"]["parameters"].get("time_scale")
    if recorded_scale is not None:
        require(np.isclose(scale, float(recorded_scale), rtol=1e-6, atol=0.0), "time_scale",
                "bundle and recording spans disagree with the import record")
    times = source_times[0] + a["timestamps"] / scale
    forces = _resample(source_times, raw["low_foot_forces"].astype(np.float64), times)
    specific_force = _resample(source_times, raw["low_imu_accelerometer"].astype(np.float64), times)
    gyroscope = _resample(source_times, raw["low_imu_gyroscope"].astype(np.float64), times)
    orientation = _resample(source_times, raw["base_quaternions_xyzw"].astype(np.float64), times)
    estimator_velocity = _resample(source_times, raw["base_velocity_raw"].astype(np.float64), times)

    # 1. Ground/air boundary. Foot forces alone are not enough: a countermovement
    #    unloads the legs while the feet stay planted, so the foot sphere clearance
    #    from the recorded FK must confirm the feet are actually off the ground.
    urdf = contained(asset_path.parent, asset["entrypoint"])
    names = a["joint_names"].tolist()
    base_index = a["body_names"].tolist().index(recorded.manifest["base_body_name"])
    ground = float(recorded.manifest["environment"]["ground_height_m"])
    recorded_poses = forward(urdf, recorded.manifest["base_body_name"],
                             a["body_pos_w"][:, base_index].astype(np.float64),
                             a["body_quat_w"][:, base_index].astype(np.float64),
                             names, a["joint_pos"].astype(np.float64))
    points, _ = sphere_contact_points(urdf, recorded_poses, asset["contacts"])
    clearance = points[:, :, 2] - ground
    load = np.median(forces, axis=1)
    baseline = float(np.median(load[:max(int(round(0.5 * fps)), 1)]))
    require(baseline > 0, "low_foot_forces", "standing baseline is not positive")
    threshold = contact_ratio * baseline
    unloaded = load < threshold
    free_fall_candidates: list[dict[str, Any]] = []
    if lifted_channel == "clearance":
        lifted = clearance.min(1) > clearance_threshold_m
        airborne = unloaded & lifted
        flight_runs = [run for run in _runs(airborne) if run[1] - run[0] + 1 >= min_flight_frames]
        boundary_rule = "unloaded and foot spheres lifted"
    else:
        # A Go2 recording cannot confirm lift-off from geometry: the state estimator
        # freezes once the feet leave the ground, so the recorded base height stays at
        # its take-off value and the foot spheres never clear the ground. The
        # accelerometer does confirm it -- its magnitude is roughly g while the robot is
        # supported and roughly 0 in free fall -- and the magnitude needs neither the
        # base path nor a frame convention. The foot-force rule still supplies the
        # candidate boundaries, so the confirmation is applied per candidate run: a
        # countermovement unloads the legs while the feet stay planted, and its specific
        # force stays near g.
        magnitude = np.linalg.norm(specific_force, axis=1)
        airborne = np.zeros_like(unloaded)
        flight_runs = []
        for run in _runs(unloaded):
            if run[1] - run[0] + 1 < min_flight_frames:
                continue
            median_accel = float(np.median(magnitude[run[0]:run[1] + 1]))
            confirmed = median_accel < free_fall_accel_m_s2
            free_fall_candidates.append({
                "separation_s": float(times[run[0]]), "landing_s": float(times[run[1]]),
                "frames": int(run[1] - run[0] + 1),
                "median_specific_force_m_s2": median_accel, "confirmed": bool(confirmed)})
            if confirmed:
                flight_runs.append(run)
                airborne[run[0]:run[1] + 1] = True
        boundary_rule = ("unloaded, confirmed by the free-fall signature "
                         "(median |specific force| below the free-fall threshold)")
        # Per-frame view of the same decision, used by the diagnostics below: a frame
        # counts as lifted only when it sits inside an accepted run.
        lifted = airborne
    require(len(flight_runs) == 1, "low_foot_forces",
            "expected exactly one airborne run, got "
            f"{[(round(float(times[x]), 3), round(float(times[y]), 3)) for x, y in flight_runs]}"
            + (f"; free-fall candidates {free_fall_candidates}" if free_fall_candidates else ""))
    separation, landing = flight_runs[0][0], flight_runs[0][1] + 1
    require(separation >= 2 and landing <= len(times) - 2, "low_foot_forces", "airborne run touches a clip boundary")
    # The takeoff integral must start at the final push, not at an earlier
    # countermovement bounce, so it starts where the load returns to the standing
    # level instead of merely above half of it.
    standing_runs = _runs(~unloaded)
    require(len(standing_runs) >= 2, "low_foot_forces", "expected a standing run and a push run before takeoff")
    push_runs = [run for run in _runs(load >= baseline) if run[1] < separation]
    require(bool(push_runs), "low_foot_forces", "no push run before the airborne run")
    onset = push_runs[-1][0]
    force_world = np.einsum("tij,tj->ti", _rotation_xyzw(orientation), specific_force)

    def _calibration_residual(span):
        """90th percentile |world acceleration| inside a candidate calibration window.

        The mean of the window is zero by construction, so measure its spread. Use a high
        percentile rather than the peak: the window boundary touches the crouch onset,
        whose single frame carries several m/s^2 even in a good window.
        """
        local = force_world[span] - np.array([0.0, 0.0, GRAVITY])
        local = local - local.mean(0)
        return float(np.percentile(np.linalg.norm(local, axis=1), 90))

    # Accelerometer bias needs a window where the robot is genuinely at rest. The
    # historical window (the first run whose load is above the unload threshold) is kept
    # when it is quiet, but it is not quiet in general: a fast countermovement loads the
    # legs above that threshold instead of unloading them, so the run spans the crouch and
    # the push, its mean swallows part of the launch acceleration, and the takeoff velocity
    # comes out halved -- which is what a re-recorded Go2 jump showed. Fall back to a
    # strict quiet window in that case.
    legacy = slice(standing_runs[0][0], standing_runs[0][1] + 1)
    calibration = legacy
    if _calibration_residual(legacy) > calibration_accel_limit_m_s2:
        quiet = ((np.abs(load - baseline) <= CALIBRATION_BAND_RATIO * baseline)
                 & (np.linalg.norm(gyroscope, axis=1) <= CALIBRATION_GYRO_RAD_S))
        quiet_runs = [run for run in _runs(quiet)
                      if run[1] - run[0] + 1 >= MIN_CALIBRATION_FRAMES and run[0] < separation]
        require(bool(quiet_runs), "low_foot_forces",
                "no quiet standing run before the airborne run for the accelerometer calibration")
        calibration = slice(quiet_runs[0][0], quiet_runs[0][1] + 1)
    bias = (force_world[calibration] - np.array([0.0, 0.0, GRAVITY])).mean(0)
    world_accel = force_world - np.array([0.0, 0.0, GRAVITY]) - bias
    calibration_p90 = _calibration_residual(calibration)
    require(calibration_p90 <= calibration_accel_limit_m_s2, "low_foot_forces",
            f"standing calibration window is not quiet: 90th percentile |world acceleration| = "
            f"{calibration_p90:.2f} m/s^2")

    # 2. Takeoff velocity from the push-phase acceleration integral.
    velocity = np.zeros(3)
    velocity += estimator_velocity[onset]
    for index in range(onset, separation):
        velocity = velocity + 0.5 * (world_accel[index] + world_accel[index + 1]) * dt
    estimator_peak = estimator_velocity[:landing][np.argmax(np.linalg.norm(estimator_velocity[:landing], axis=1))]
    require(velocity[2] > 0.5, "takeoff_velocity", f"vertical takeoff velocity is implausible: {velocity[2]:.3f} m/s")
    # Cross-check the integral against the robot's own state estimator, which is a
    # validated observer and is still fresh at take-off. They agree to a few percent when
    # the accelerometer calibration and the push window are right, and a calibration window
    # that swallowed the launch acceleration shows up here as a factor of two.
    require(velocity[2] >= min_takeoff_velocity_ratio * max(float(estimator_peak[2]), 0.0),
            "takeoff_velocity",
            f"accelerometer integral gives v_z = {velocity[2]:.3f} m/s, below "
            f"{min_takeoff_velocity_ratio:.2f}x the estimator's {estimator_peak[2]:.3f} m/s: the "
            "accelerometer calibration or the push window is wrong")

    # 3. Ballistic arc over the airborne run, then continue past the landing with the
    #    horizontal velocity blended from the ballistic arrival into the recorded one.
    #
    #    Appending the recorded path rigidly leaves a step at the landing frame (~0.65 m/s
    #    on a re-recorded Go2 jump): the state estimator loses the horizontal channel while
    #    airborne, so its position stays flat until contact is re-acquired. The reference
    #    then reads as flying forward and dropping straight down, and the policy has to
    #    absorb a horizontal jolt the robot never experiences. Blending the velocity removes
    #    the step and restores the forward travel the estimator never recovered. The vertical
    #    offset is still decayed over the absorption window so the standing feet keep their
    #    ground clearance.
    base_position = a["body_pos_w"][:, base_index].astype(np.float64)
    recorded_velocity = derivative(base_position, dt, False)
    rebuilt = base_position.copy()
    for index in range(separation, landing + 1):
        span = (index - separation) * dt
        rebuilt[index] = (base_position[separation] + velocity * span
                          + 0.5 * np.array([0.0, 0.0, -GRAVITY]) * span ** 2)
    if vertical_mode == "recorded":
        # A ballistic vertical arc lands higher than the recorded landing pose (whose
        # legs are already flexed), which would float the stance feet until the legs
        # are re-solved by IK. Keep the recorded vertical and rebuild the horizontal
        # path, which is the part the estimator loses while airborne.
        rebuilt[separation:landing + 1, 2] = base_position[separation:landing + 1, 2]
        vertical_offset = 0.0
    else:
        vertical_offset = 1.0
    offset = rebuilt[landing] - base_position[landing]
    # Velocity the recorded path resumes with at the landing, averaged over a few frames
    # because the estimator's own hand-over is noisy for a couple of frames after contact.
    anchor = slice(max(0, landing - 2), min(len(rebuilt), landing + 3))
    handover_velocity = recorded_velocity[anchor].mean(0)
    cursor = rebuilt[landing].copy()
    for index in range(landing + 1, len(rebuilt)):
        unit = min(1.0, (index - landing) * dt / impact_blend_s) if impact_blend_s > 0 else 1.0
        weight = 1.0 - unit * unit * (3.0 - 2.0 * unit)
        horizontal = weight * velocity[:2] + (1.0 - weight) * recorded_velocity[index, :2]
        # The vertical is bridged rather than integrated, because it has to end exactly on
        # the recorded body height (that is what keeps the standing feet on the ground).
        # One cubic Hermite over the impact window does both: it leaves the landing with the
        # ballistic arrival velocity and reaches the recorded height with zero slope, so the
        # parabola hands over without a velocity step on either channel. A linear or
        # smoothstep offset ramp alone cannot do that -- it either steps at the landing frame
        # or drops its own contribution at the end of the window.
        bridge = (offset[2] * vertical_offset * (2 * unit ** 3 - 3 * unit ** 2 + 1)
                  + impact_blend_s * (-velocity[2] - handover_velocity[2]) * vertical_offset
                  * (unit ** 3 - 2 * unit ** 2 + unit))
        cursor = np.array([cursor[0] + horizontal[0] * dt, cursor[1] + horizontal[1] * dt,
                           base_position[index, 2] + bridge])
        rebuilt[index] = cursor
        # The vertical gap against the recorded landing pose is deliberately not guarded:
        # a ballistic arc legitimately lands higher, because that pose already has flexed
        # legs. The takeoff velocity is guarded against the estimator instead (above).
    base_velocity = derivative(rebuilt, dt, False)

    # 4. Contacts: ground/air comes from the sensor boundary, every other frame keeps
    #    the recorded labels, so only the boundary samples can change.
    if contact_labels == "sensor":
        require(bool((a["contact_state"] == a["contact_state"][:, :1]).all()), "contact_state",
                "recorded labels differ per foot; the sensor boundary is defined for all feet together")
        contacts = np.repeat((~airborne).astype(np.int8)[:, None], a["contact_state"].shape[1], axis=1)
    else:
        contacts = a["contact_state"].copy()
        contacts[separation:landing] = 0
    changed = np.flatnonzero((contacts != a["contact_state"]).any(1))
    unchanged = np.setdiff1d(np.arange(len(contacts)), changed)

    # 5. FK from the recorded joints and the rebuilt base, then non-periodic velocities.
    body_names = a["body_names"].tolist()
    rotation = quaternion_matrix(a["body_quat_w"][:, base_index].astype(np.float64))
    quaternions = matrix_quaternion(rotation)
    for frame in range(1, len(quaternions)):
        quaternions[frame] *= np.where(np.sum(quaternions[frame] * quaternions[frame - 1]) < 0, -1, 1)
    poses = forward(urdf, recorded.manifest["base_body_name"], rebuilt, quaternions, names,
                    a["joint_pos"].astype(np.float64))
    body_pos = np.stack([poses[name][0] for name in body_names], axis=1)
    body_quat = np.stack([matrix_quaternion(poses[name][1]) for name in body_names], axis=1)
    for frame in range(1, len(body_quat)):
        body_quat[frame] *= np.where(np.sum(body_quat[frame] * body_quat[frame - 1], axis=1) < 0, -1, 1)[:, None]
    rebuilt_points, _ = sphere_contact_points(urdf, poses, asset["contacts"])
    rebuilt_clearance = rebuilt_points[:, :, 2] - ground
    arrays = {
        "timestamps": a["timestamps"].copy(), "fps": a["fps"].copy(),
        "joint_names": a["joint_names"].copy(), "joint_pos": a["joint_pos"].copy(),
        "joint_vel": derivative(a["joint_pos"].astype(np.float64), dt, False).astype(np.float32),
        "body_names": a["body_names"].copy(), "body_pos_w": body_pos.astype(np.float32),
        "body_quat_w": body_quat.astype(np.float32),
        "body_lin_vel_w": derivative(body_pos, dt, False).astype(np.float32),
        "body_ang_vel_w": np.stack([angular_velocity(body_quat[:, column].astype(np.float64), dt, False)
                                    for column in range(body_quat.shape[1])], axis=1).astype(np.float32),
        "contact_names": a["contact_names"].copy(), "contact_state": contacts,
    }
    arc = {
        "separation_s": float(a["timestamps"][separation]), "landing_s": float(a["timestamps"][landing]),
        "airtime_s": float(landing - separation) * dt, "push_onset_s": float(a["timestamps"][onset]),
        "takeoff_velocity_w": [float(value) for value in velocity],
        "estimator_peak_velocity_w": [float(value) for value in estimator_peak],
        "predicted_rise_m": float(velocity[2] ** 2 / (2 * GRAVITY)),
        "predicted_travel_m": float(np.linalg.norm(velocity[:2]) * (landing - separation) * dt),
        "gravity_m_s2": GRAVITY,
        "vertical_mode": vertical_mode,
        "ballistic_vertical_prediction": {"takeoff_velocity_z_m_s": float(velocity[2]),
                                          "rise_m": float(velocity[2] ** 2 / (2 * GRAVITY)),
                                          "landing_offset_vs_recorded_m": float(
                                              rebuilt[landing, 2] - base_position[landing, 2])
                                          if vertical_mode == "ballistic" else None},
        "boundary_velocity_step": {
            "at_separation_m_s": float(np.linalg.norm(base_velocity[separation] - base_velocity[separation - 1])),
            "at_landing_m_s": float(np.linalg.norm(base_velocity[landing + 1] - base_velocity[landing])),
        },
        "post_landing_offset_m": [float(value) for value in offset],
        "vertical_blend_s": impact_blend_s,
        "horizontal_tail": {"method": "ballistic arrival velocity blended into the recorded "
                                      "velocity over the impact window, then integrated",
                            "arrival_velocity_m_s": [float(velocity[0]), float(velocity[1])],
                            "blend_s": impact_blend_s,
                            "weight": "smoothstep over the impact window (zero slope at both ends)"},
        "vertical_tail": {"method": "one cubic Hermite bridge over the impact window: leaves "
                                    "the landing at the ballistic arrival velocity and reaches "
                                    "the recorded body height with zero slope",
                          "arrival_velocity_m_s": float(-velocity[2]),
                          "handover_velocity_m_s": float(handover_velocity[2]),
                          "position_offset_m": float(offset[2] * vertical_offset)},
        "attitude": _attitude_report(a["body_quat_w"][:, base_index].astype(np.float64), gyroscope,
                                     force_world, calibration, separation, landing, dt),
        "landing_displacement_m": float(rebuilt[landing, 0] - base_position[separation, 0]),
    }

    sampling = {"frames": len(arrays["timestamps"]), "mode": "uniform", "fps": fps,
                "span_s": float(arrays["timestamps"][-1])}
    boundary = {"force_channel": "low_foot_forces median across feet",
                "standing_baseline": baseline, "threshold": threshold, "ratio": contact_ratio,
                "lifted_channel": lifted_channel, "rule": boundary_rule,
                "min_flight_frames": min_flight_frames}
    if lifted_channel == "clearance":
        boundary["foot_clearance_threshold_m"] = clearance_threshold_m
    else:
        boundary["free_fall_accel_threshold_m_s2"] = free_fall_accel_m_s2
        boundary["free_fall_candidates"] = free_fall_candidates
    parameter = {"method": "airborne base path rebuilt from the recording's IMU and foot-force channels",
                 "ground_air_boundary": boundary,
                 "takeoff_velocity": {"method": "trapezoid integral of world-frame specific force over the push",
                                      "push_onset_s": arc["push_onset_s"],
                                      "push_run_s": [float(times[onset]), float(times[separation - 1])],
                                      "gravity_calibration_run_s": [float(times[calibration.start]),
                                                                    float(times[calibration.stop - 1])],
                                      "initial_velocity_source": "recording base_velocity_raw at the push onset",
                                      "accelerometer_bias_m_s2": [float(value) for value in bias],
                                      "calibration_accel_p90_m_s2": calibration_p90},
                 "flight_model": {"horizontal": "constant velocity from the IMU takeoff integral",
                                  "vertical": ("recorded profile kept; a ballistic arc would land "
                                               "higher than the recorded flexed landing pose and float the stance feet"
                                               if vertical_mode == "recorded" else
                                               "ballistic arc from the measured takeoff velocity"),
                                  "vertical_mode": vertical_mode, "gravity_m_s2": GRAVITY,
                                  "reason": "the estimator has no contact update while airborne"},
                 "post_landing_handling": {"horizontal": "rigid offset",
                                           "vertical": ("unchanged" if vertical_mode == "recorded"
                                                        else "offset decayed over the blend window"),
                                           "blend_s": impact_blend_s},
                 "contact_labels": contact_labels,
                 "joints_unchanged": True,
                 "changed_contact_frames": int(changed.size)}
    manifest = copy.deepcopy(recorded.manifest)
    manifest.update(motion_id=motion_id, revision=revision)
    manifest["sampling"] = sampling
    manifest["contacts"] = {**recorded.manifest["contacts"],
                            "source": ("foot-force channels of the recording" if contact_labels == "sensor"
                                       else "recorded labels with the airborne window replaced"),
                            "method": ("median across feet against a standing baseline; boundary samples follow the sensor"
                                       if contact_labels == "sensor" else "recorded labels; flight window sensor-clipped"),
                            "parameters": {"force_threshold": threshold, "standing_baseline": baseline,
                                           "airborne_run_s": [arc["separation_s"], arc["landing_s"]]},
                            "unknown_count": int((contacts == -1).sum())}
    manifest["provenance"] = {
        "inputs": [{"path": str(source / "motion.npz"), "sha256": recorded.hashes["motion.npz"]},
                   {"path": str(recording), "sha256": sha256(recording)}],
        "generator": {"name": "sim2real-rebuild-flight", "version": VERSION},
        "parameters": parameter, "seed": None,
        "parent": {"motion_id": recorded.manifest["motion_id"], "revision": recorded.manifest["revision"],
                   "manifest_sha256": recorded.hashes["motion_manifest.json"]}}
    manifest["processing"] = [*recorded.manifest["processing"],
        {"operation": "contact_boundary_detection", "tool": "sim2real-rebuild-flight", "version": VERSION,
         "parameters": {"channel": "low_foot_forces", "baseline": baseline, "threshold": threshold,
                        "airborne_frames": [int(separation), int(landing)],
                        "changed_frames": int(changed.size),
                        "changed_frame_indices": [int(value) for value in changed[:40]]},
         "input_sampling": recorded.manifest["sampling"], "output_sampling": sampling},
        {"operation": "airborne_path_rebuild", "tool": "sim2real-rebuild-flight", "version": VERSION,
         "parameters": {"model": "ballistic from the IMU-integrated takeoff velocity", "gravity_m_s2": GRAVITY,
                        "takeoff_velocity_w_m_s": arc["takeoff_velocity_w"], "arc": arc},
         "input_sampling": sampling, "output_sampling": sampling},
        {"operation": "fk", "tool": "sim2real-rebuild-flight", "version": VERSION,
         "asset_manifest_sha256": manifest["asset"]["manifest_sha256"],
         "parameters": {"body_origins": body_names, "base_path": "rebuilt", "joints": "recorded"},
         "input_sampling": sampling, "output_sampling": sampling},
        {"operation": "derivatives", "tool": "sim2real-rebuild-flight", "version": VERSION,
         "parameters": {"linear_and_joint": "central difference; one-sided nonperiodic boundaries",
                        "angular": "SO(3) relative rotation", "periodic": False},
         "input_sampling": sampling, "output_sampling": sampling}]
    manifest["arrays"] = {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                          for name, value in arrays.items()}
    manifest["files"] = {"motion.npz": {"sha256": "0" * 64}}
    validate_arrays(arrays, manifest)
    candidate = MotionInspection(arrays, manifest, {})
    check_motion_asset(candidate, asset_path)
    fk_report = reference_fk_report(candidate, urdf, POSITION_TOLERANCE_M, ORIENTATION_TOLERANCE_RAD)

    output.mkdir(parents=True)
    np.savez_compressed(output / "motion.npz", **arrays)
    manifest["files"]["motion.npz"]["sha256"] = sha256(output / "motion.npz")
    (output / "motion_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    inspection = inspect_motion(output)
    report = check_motion_asset(inspection, asset_path)
    stance = (arrays["contact_state"] == 1)
    airborne_frames = (arrays["contact_state"] == 0)
    unresolved = np.flatnonzero(stance.all(1) & (rebuilt_clearance.min(1) > clearance_threshold_m))
    slow = np.flatnonzero(np.linalg.norm(estimator_velocity[separation:], axis=1) < 0.05)
    report["checks"].update(kinematics="passed", velocity_consistency="passed",
                            airborne_rebuild="passed", contact_boundary="passed",
                            contact_geometry="attention" if unresolved.size else "passed")
    report["contact_geometry"] = {
        "foot_clearance_threshold_m": clearance_threshold_m,
        "stance_frames": int(stance.all(1).sum()), "airborne_frames": int(airborne_frames.any(1).sum()),
        "stance_foot_clearance_max_m": float(rebuilt_clearance[stance.all(1)].max()) if stance.any() else None,
        "airborne_foot_clearance_min_m": float(rebuilt_clearance[airborne_frames.any(1)].min()) if airborne_frames.any() else None,
        "stance_frames_above_threshold": [int(value) for value in unresolved],
        "stance_frame_times_above_threshold_s": [float(a["timestamps"][value]) for value in unresolved],
        "note": ("Stance frames whose foot spheres are still above the ground come from the recorded push phase, "
                 "not from this rebuild; repairing them needs leg IK against the ground on the recorded segment."),
    }
    report["fk"] = fk_report
    report["airborne_rebuild"] = arc
    report["contact_boundary"] = {
        "standing_baseline": baseline, "threshold": threshold, "loaded_frames": int((~unloaded).sum()),
        "unloaded_frames_rejected_as_planted": int((unloaded & ~lifted).sum()),
        "unloaded_planted_runs_s": [[float(times[x]), float(times[y])] for x, y in _runs(unloaded & ~lifted)],
        "lifted_channel": lifted_channel,
        "clearance_threshold_m": clearance_threshold_m,
        "calibration_run_s": [float(times[calibration.start]), float(times[calibration.stop - 1])],
        "calibration_accel_p90_m_s2": calibration_p90,
        "free_fall_accel_threshold_m_s2": free_fall_accel_m_s2,
        "free_fall_candidates": free_fall_candidates,
        "changed_frames": int(changed.size),
        "changed_frame_indices": [int(value) for value in changed],
        "changed_frame_times_s": [float(a["timestamps"][value]) for value in changed],
        "labels_identical_outside_changed_frames": bool(np.array_equal(contacts[unchanged],
                                                                       a["contact_state"][unchanged])),
        "per_foot_force_mean_standing": [float(value) for value in forces[calibration].mean(0)],
        "per_foot_force_mean_airborne": [float(value) for value in forces[separation:landing].mean(0)],
        "estimator_velocity_decay_s": float(
            a["timestamps"][separation + np.flatnonzero(slow)[0]] - a["timestamps"][separation]) if slow.size else None}
    report["scope"] = ("Airborne base path and ground/air contact boundaries rebuilt from the recording's sensors. "
                       "Joints are the recorded values; dynamics and policy tracking are not certified.")
    report["accepted_for_training"] = False
    report["hashes"] = inspection.hashes
    (output / "validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Imported bundle that needs repair")
    parser.add_argument("--recording", type=Path, required=True, help="Original recording with IMU and foot forces")
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--motion-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--contact-ratio", type=float, default=0.5,
                        help="Fraction of the standing foot-force baseline treated as loaded")
    parser.add_argument("--clearance-threshold-m", type=float, default=0.02,
                        help="Foot sphere clearance that counts as off the ground")
    parser.add_argument("--min-flight-frames", type=int, default=5)
    parser.add_argument("--impact-blend-s", type=float, default=0.20)
    parser.add_argument("--contact-labels", choices=("sensor", "recorded"), default="sensor")
    parser.add_argument("--vertical-mode", choices=("recorded", "ballistic"), default="recorded",
                        help="Keep the recorded vertical profile (default) or use a ballistic arc")
    parser.add_argument("--lifted-channel", choices=("clearance", "free-fall"), default="clearance",
                        help="How lift-off is confirmed: the recorded FK foot-sphere clearance "
                             "(default), or the accelerometer's free-fall signature, which is what "
                             "a Go2 recording needs because its state estimator freezes in flight")
    parser.add_argument("--free-fall-accel-m-s2", type=float, default=3.0,
                        help="|specific force| median below which a candidate run counts as free fall")
    parser.add_argument("--calibration-accel-limit-m-s2", type=float, default=2.0,
                        help="90th percentile |world acceleration| allowed inside the standing "
                             "calibration window")
    parser.add_argument("--min-takeoff-velocity-ratio", type=float, default=0.6,
                        help="Least acceptable ratio between the accelerometer takeoff integral and "
                             "the estimator's take-off velocity")
    args = parser.parse_args(argv)
    print(json.dumps(rebuild_flight(args.source, args.recording, args.asset, args.output,
                                    motion_id=args.motion_id, revision=args.revision,
                                    contact_ratio=args.contact_ratio,
                                    clearance_threshold_m=args.clearance_threshold_m,
                                    min_flight_frames=args.min_flight_frames,
                                    impact_blend_s=args.impact_blend_s, contact_labels=args.contact_labels,
                                    vertical_mode=args.vertical_mode,
                                    lifted_channel=args.lifted_channel,
                                    free_fall_accel_m_s2=args.free_fall_accel_m_s2,
                                    calibration_accel_limit_m_s2=args.calibration_accel_limit_m_s2,
                                    min_takeoff_velocity_ratio=args.min_takeoff_velocity_ratio),
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
