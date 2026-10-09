from pathlib import Path
import tempfile
import unittest

import numpy as np

from rl_infra.cli import joint_zero
from rl_infra.collection.calibration import (holdings, load_segment, pattern, reference_stance,
                                             report, stable_window)

ROOT = Path(__file__).resolve().parents[2]
# Any tracked training package works as the reference stance; this one is a small stepping
# reference that has always been in the repository.
REFERENCE = ROOT / "assets/motions/zuoyou_kuabu_16_11"


def write_segment(path, times, joints, names=None, key="joint_positions", time_key="timestamps",
                  torques=None, torque_key="joint_torques"):
    payload = {key: joints, time_key: times}
    if names is not None:
        payload["joint_names"] = np.array(names)
    if torques is not None:
        payload[torque_key] = torques
    np.savez_compressed(path, **payload)
    return path


class Segments:
    """Synthetic repetitions of one stance: a known offset plus small sensor noise."""

    def __init__(self, directory, stance, names, offset, noise=1e-4, count=10, order=None):
        self.paths = []
        rng = np.random.default_rng(4)
        order = np.arange(len(names)) if order is None else np.asarray(order)
        for index in range(count):
            names_in_file = [names[position] for position in order]
            joints = np.tile(stance[order] + offset[order], (60, 1))
            joints += rng.normal(0.0, noise, joints.shape)
            times = np.arange(60, dtype=np.float64) / 50.0
            self.paths.append(write_segment(Path(directory) / f"stand_{index:02d}.npz",
                                            times, joints, names_in_file))


class JointZeroTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = reference_stance(REFERENCE)
        cls.names = cls.reference["names"]
        cls.stance = np.asarray(cls.reference["joints_rad"], dtype=np.float64)

    def _report(self, paths, gains=None, **kwargs):
        segments = [load_segment(path) for path in paths]
        windows = [stable_window(segment, kwargs.get("settle", 0.5), kwargs.get("max_drift", 0.02))
                   for segment in segments]
        for segment, window in zip(segments, windows):
            if not window["steady"]:
                print(f"[skip] {Path(segment['path']).name}")
        return report(segments, windows, self.reference,
                      {"settle_s": 0.5, "max_drift_rad": 0.02,
                       "offset_threshold_rad": 0.02, "scatter_threshold_rad": 0.01}, gains)

    def test_offsets_are_recovered_across_ten_repetitions(self):
        offset = np.zeros(len(self.names))
        offset[0], offset[5] = 0.03, -0.015
        # A shuffled column order in the files must not disturb the mapping.
        order = np.roll(np.arange(len(self.names)), 3)
        with tempfile.TemporaryDirectory() as temporary:
            paths = Segments(temporary, self.stance, self.names, offset, order=order).paths
            payload = self._report(paths)
            recovered = np.array([joint["offset_rad"] for joint in payload["joints"]])
            self.assertLess(np.abs(recovered - offset).max(), 2e-3)
            self.assertEqual(payload["segments_rejected"], 0)
            joints = {joint["name"]: joint for joint in payload["joints"]}
            self.assertTrue(joints[self.names[0]]["needs_compensation"])      # +0.03 rad
            self.assertFalse(joints[self.names[5]]["needs_compensation"])     # -0.015 rad
            self.assertTrue(all(joint["repeatable"] for joint in payload["joints"]))
            self.assertEqual(payload["segments_used"][0]["joint_order"], "by name")
            self.assertEqual(set(payload["hardware_calibration"]["offsets_rad"]), set(self.names))

    def test_a_moving_recording_is_rejected_without_biasing_the_average(self):
        offset = np.zeros(len(self.names))
        offset[2] = 0.04
        with tempfile.TemporaryDirectory() as temporary:
            paths = Segments(temporary, self.stance, self.names, offset).paths
            moving = Path(temporary) / "moving.npz"
            ramp = np.tile(self.stance + offset, (60, 1))
            ramp[:, 2] += np.linspace(0.0, 0.3, 60)                            # clearly not standing
            write_segment(moving, np.arange(60, dtype=np.float64) / 50.0, ramp, self.names)
            payload = self._report(paths + [moving])
            recovered = np.array([joint["offset_rad"] for joint in payload["joints"]])
            self.assertEqual(payload["segments_rejected"], 1)
            self.assertLess(np.abs(recovered - offset).max(), 2e-3)

    def test_unnamed_columns_follow_the_declared_order(self):
        offset = np.zeros(len(self.names))
        offset[7] = -0.025
        with tempfile.TemporaryDirectory() as temporary:
            paths = Segments(temporary, self.stance, self.names, offset).paths
            unnamed = []
            for index, path in enumerate(paths[:3]):
                with np.load(path, allow_pickle=False) as archive:
                    joints = np.asarray(archive["joint_positions"])
                unnamed.append(write_segment(Path(temporary) / f"unnamed_{index}.npz",
                                             np.arange(len(joints), dtype=np.float64) / 50.0,
                                             joints, None))
            payload = self._report(unnamed)
            recovered = np.array([joint["offset_rad"] for joint in payload["joints"]])
            self.assertLess(np.abs(recovered - offset).max(), 2e-3)
            self.assertIn("assumed to follow the reference order",
                          payload["segments_used"][0]["joint_order"])

    def test_raw_sdk_layout_with_microsecond_clock_is_accepted(self):
        offset = np.zeros(len(self.names))
        offset[1] = 0.05
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "raw.npz"
            joints = np.tile(self.stance + offset, (40, 1))
            write_segment(path, np.arange(40, dtype=np.float64) * 20000.0, joints, self.names,
                          key="joint_position", time_key="timestamp_us")
            segment = load_segment(path)
            self.assertAlmostEqual(segment["times"][-1], 39 * 0.02, places=6)
            payload = self._report([path])
            recovered = np.array([joint["offset_rad"] for joint in payload["joints"]])
            self.assertLess(np.abs(recovered - offset).max(), 2e-3)

    def test_a_recording_shorter_than_the_settling_window_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "short.npz"
            write_segment(path, np.arange(10, dtype=np.float64) / 50.0,
                          np.tile(self.stance, (10, 1)), self.names)
            with self.assertRaisesRegex(Exception, "settling window"):
                stable_window(load_segment(path), 0.5, 0.02)

    def test_declared_holding_gains_separate_the_pd_droop_from_the_zero(self):
        """The recorded angle sits a droop past the target; the tool has to hand back the zero."""
        zero = np.zeros(len(self.names))
        zero[4] = 0.03
        gains = np.full(len(self.names), 40.0)
        load = np.full(len(self.names), 2.0)                      # a steady holding torque
        droop = load / gains
        offset = zero - droop                                     # what the stance comparison sees
        with tempfile.TemporaryDirectory() as temporary:
            paths = []
            for index in range(4):
                joints = np.tile(self.stance + offset, (40, 1))
                torques = np.tile(load, (40, 1))
                paths.append(write_segment(Path(temporary) / f"hold_{index}.npz",
                                           np.arange(40, dtype=np.float64) / 50.0, joints, self.names,
                                           torques=torques))
            plain = self._report(paths)
            recovered = np.array([joint["offset_rad"] for joint in plain["joints"]])
            self.assertLess(np.abs(recovered - offset).max(), 2e-3)
            self.assertNotIn("zero_rad", plain["joints"][0])
            separated = self._report(paths, gains=holdings([40.0], len(self.names)))
            zeros = np.array([joint["zero_rad"] for joint in separated["joints"]])
            droops = np.array([joint["droop_rad"] for joint in separated["joints"]])
            self.assertLess(np.abs(zeros - zero).max(), 2e-3)      # the zero survives the droop removal
            self.assertLess(np.abs(droops - droop).max(), 1e-6)
            self.assertEqual(separated["hardware_calibration"]["basis"], "zero_rad")
            self.assertEqual(separated["hardware_calibration"]["joints"], self.names)

    def test_pattern_tells_a_load_droop_from_scattered_zeros(self):
        def joints(values):
            return [{"name": name, "offset_rad": value, "zero_rad": value}
                    for name, value in zip(self.names, values)]
        same_sign = np.full(len(self.names), -0.02)               # gravity loads are symmetric
        verdict = pattern(joints(same_sign))
        self.assertTrue(all(entry["same_sign"] for entry in verdict["by_joint_type"].values()))
        self.assertIn("droop", verdict["verdict"])
        scattered = same_sign.copy()
        scattered[[0, 4, 8]] *= -1                                 # one leg disagrees
        verdict = pattern(joints(scattered))
        self.assertFalse(verdict["by_joint_type"]["hip"]["same_sign"])
        self.assertIn("scatter", verdict["verdict"])

    def test_pattern_ignores_values_below_the_noise_floor(self):
        """Arithmetic noise has no usable sign and must not be read as a four-leg droop."""
        def joints(values):
            return [{"name": name, "offset_rad": value, "zero_rad": value}
                    for name, value in zip(self.names, values)]
        verdict = pattern(joints(np.full(len(self.names), 1e-9)))
        self.assertEqual(verdict["by_joint_type"]["hip"]["classified"], 0)
        self.assertFalse(verdict["by_joint_type"]["hip"]["same_sign"])
        self.assertIn("noise floor", verdict["by_joint_type"]["hip"]["verdict"])
        self.assertIn("scatter", verdict["verdict"])

    def test_holding_gains_must_be_positive_and_the_right_length(self):
        with self.assertRaisesRegex(Exception, "expected 1 or 12"):
            holdings([1.0, 2.0], 12)
        with self.assertRaisesRegex(Exception, "positive"):
            holdings([0.0], 12)
        self.assertEqual(holdings([30.0], 12).shape, (12,))

    def test_cli_writes_both_reports_and_refuses_to_overwrite(self):
        offset = np.zeros(len(self.names))
        offset[3] = 0.035
        with tempfile.TemporaryDirectory() as temporary:
            paths = Segments(temporary, self.stance, self.names, offset).paths
            output = Path(temporary) / "out"
            self.assertEqual(0, joint_zero.main([
                *(str(path) for path in paths), "--motion", str(REFERENCE),
                "--project-root", str(ROOT), "--output", str(output)]))
            self.assertTrue((output / "joint_zero_offsets.json").is_file())
            self.assertTrue((output / "hardware_calibration.json").is_file())
            with self.assertRaises(FileExistsError):
                joint_zero.main([str(paths[0]), "--motion", str(REFERENCE),
                                 "--project-root", str(ROOT), "--output", str(output)])


if __name__ == "__main__":
    unittest.main()
