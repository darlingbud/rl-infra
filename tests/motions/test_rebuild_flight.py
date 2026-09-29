from pathlib import Path
import tempfile
import unittest

import numpy as np

from sim2real.motions.rebuild_flight import rebuild_flight
from sim2real.motions.validation import inspect_motion


ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "assets/robots/go2/isaaclab/asset_manifest.json"
# The re-recorded Go2 frontjump (2026-09-22) with the two stages it goes through: the raw
# import, and the clip rebuilt from the recording's own sensors. The take is the whole
# movement -- stand, crouch, hold, launch, flight, recovery, stand -- so the flight sits at
# 1.84 s and the crouch that precedes it is part of the clip.
SOURCE = ROOT / "assets/motions/frontjump_rerecord_20260922_raw"
RECORDING = ROOT / "imports/legacy/frontjump_rerecord_20260922_source/recording.npz"
# A fast countermovement unweights the body for ~0.14 s while the feet stay planted, so a
# flight has to last longer than that before the sensor boundary accepts it.
MIN_FLIGHT_FRAMES = 10


def rebuild(output, **kwargs):
    kwargs.setdefault("lifted_channel", "free-fall")
    kwargs.setdefault("min_flight_frames", MIN_FLIGHT_FRAMES)
    return rebuild_flight(SOURCE, RECORDING, ASSET, output, **kwargs)


class RebuildFlightTests(unittest.TestCase):
    @unittest.skipUnless(RECORDING.is_file() and SOURCE.is_dir(),
                         "re-recorded frontjump archive is not available locally")
    def test_airborne_segment_and_contacts_come_from_the_sensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "rebuilt"
            report = rebuild(output, motion_id="rebuilt-test", revision="test-v1")
            source, motion = inspect_motion(SOURCE), inspect_motion(output)
            base = source.arrays["body_names"].tolist().index(source.manifest["base_body_name"])
            arc = report["airborne_rebuild"]
            self.assertEqual(report["checks"]["airborne_rebuild"], "passed")
            self.assertEqual(report["checks"]["contact_boundary"], "passed")
            self.assertAlmostEqual(arc["separation_s"], 1.84, places=2)
            self.assertAlmostEqual(arc["landing_s"], 2.26, places=2)
            self.assertAlmostEqual(arc["airtime_s"], 0.42, places=2)
            self.assertAlmostEqual(arc["takeoff_velocity_w"][0], 1.38, places=1)
            self.assertAlmostEqual(arc["takeoff_velocity_w"][2], 1.96, places=1)
            # The vertical channel has to agree with the robot's own estimator, which is
            # still fresh at take-off; the guard that protects it is vertical only.
            self.assertAlmostEqual(arc["takeoff_velocity_w"][2] / arc["estimator_peak_velocity_w"][2],
                                   1.0, delta=0.15)
            self.assertAlmostEqual(arc["landing_displacement_m"], 0.58, places=2)
            # the whole take: the deep crouch is in the clip and the base stays above the floor
            self.assertGreater(float(motion.arrays["body_pos_w"][:, base, 2].min()), 0.10)
            self.assertLessEqual(len(motion.arrays["timestamps"]), 260)
            # vertical profile is preserved, so the apex and the standing height do not change
            np.testing.assert_allclose(motion.arrays["body_pos_w"][:, base, 2],
                                       source.arrays["body_pos_w"][:, base, 2])
            # joints are untouched; only the contact labels change
            np.testing.assert_array_equal(motion.arrays["joint_pos"], source.arrays["joint_pos"])
            # The raw import carries no labels (--contacts unknown), so the sensor boundary
            # is what the rebuilt bundle ends up with, on every frame.
            self.assertEqual(set(np.unique(source.arrays["contact_state"])), {-1})
            self.assertTrue(set(np.unique(motion.arrays["contact_state"])) <= {0, 1})
            self.assertEqual(report["contact_boundary"]["changed_frames"],
                             len(motion.arrays["timestamps"]))
            self.assertTrue(report["contact_boundary"]["labels_identical_outside_changed_frames"])
            self.assertEqual(motion.manifest["provenance"]["parent"]["motion_id"],
                             source.manifest["motion_id"])
            self.assertEqual(motion.manifest["loop"]["mode"], "none")
            with self.assertRaisesRegex(Exception, "refusing to overwrite"):
                rebuild(output, motion_id="again", revision="test-v1")
            ballistic = Path(tmp) / "ballistic"
            other = rebuild(ballistic, motion_id="ballistic", revision="test-v1",
                            vertical_mode="ballistic")
            self.assertGreater(other["airborne_rebuild"]["predicted_rise_m"], 0.15)
            rebuilt = inspect_motion(ballistic)
            self.assertGreater(float(rebuilt.arrays["body_pos_w"][:, base, 2].max()), 0.50)

    @unittest.skipUnless(RECORDING.is_file() and SOURCE.is_dir(),
                         "re-recorded frontjump archive is not available locally")
    def test_free_fall_channel_confirms_the_flight_where_clearance_cannot(self):
        """A Go2 recording needs the accelerometer channel, and here is why.

        Once the feet leave the ground the state estimator freezes, so the recorded base
        height never rises, the foot spheres stay below the ground, and the clearance rule
        that a repaired recording could use finds nothing at all.
        """
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(Exception, r"expected exactly one airborne run, got \[\]"):
                rebuild(Path(tmp) / "clearance", motion_id="clr", revision="test-v1",
                        lifted_channel="clearance")
            report = rebuild(Path(tmp) / "free-fall", motion_id="ff", revision="test-v1")
            boundary = report["contact_boundary"]
            self.assertEqual(boundary["lifted_channel"], "free-fall")
            self.assertEqual(len(boundary["free_fall_candidates"]), 1)
            candidate = boundary["free_fall_candidates"][0]
            self.assertTrue(candidate["confirmed"])
            self.assertLess(candidate["median_specific_force_m_s2"], 3.0)
            self.assertAlmostEqual(report["airborne_rebuild"]["airtime_s"], 0.42, places=2)

    @unittest.skipUnless(RECORDING.is_file() and SOURCE.is_dir(),
                         "re-recorded frontjump archive is not available locally")
    def test_calibration_and_takeoff_velocity_guards_reject_bad_windows(self):
        """A calibration window that swallowed the launch halves the takeoff velocity.

        Selecting "the first run whose load is above the unload threshold" spans the crouch
        and the push whenever a countermovement loads the legs instead of unloading them, and
        the mean of that window then removes the launch acceleration. Both guards must fire.
        """
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(Exception, "not quiet"):
                rebuild(Path(tmp) / "cal", motion_id="cal", revision="test-v1",
                        calibration_accel_limit_m_s2=1e-9)
            with self.assertRaisesRegex(Exception, "below"):
                rebuild(Path(tmp) / "ratio", motion_id="ratio", revision="test-v1",
                        min_takeoff_velocity_ratio=5.0)


if __name__ == "__main__":
    unittest.main()
