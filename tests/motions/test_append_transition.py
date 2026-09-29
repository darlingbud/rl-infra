from pathlib import Path
import tempfile
import unittest

import numpy as np

from sim2real.motions.append_transition import append_transition
from sim2real.motions.loop import effective_loop, runtime_reference_arrays
from sim2real.motions.prepare import derivative
from sim2real.motions.validation import inspect_motion


ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "assets/robots/go2/isaaclab/asset_manifest.json"
SOURCE = ROOT / "assets/motions/yuandi_diandi_chazhen"
STEPPING = ROOT / "assets/motions/kuabu_freebase_dynamics_velocity_v1"


class AppendTransitionTests(unittest.TestCase):
    def test_recorded_frames_are_copied_and_the_clip_becomes_repeatable(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "closed"
            report = append_transition(SOURCE, STEPPING, ASSET, output,
                                       motion_id="closed-test", revision="test-v1")
            recorded, motion = inspect_motion(SOURCE), inspect_motion(output)
            source_frames = len(recorded.arrays["timestamps"])
            stepping_frames = len(inspect_motion(STEPPING).arrays["timestamps"])
            self.assertEqual(set(path.name for path in output.iterdir()),
                             {"motion.npz", "motion_manifest.json", "validation.json"})
            self.assertEqual(motion.manifest["loop"]["mode"], "repeat")
            self.assertEqual(motion.manifest["loop"]["end_frame_exclusive"], source_frames + stepping_frames - 2)
            self.assertFalse(motion.manifest["loop"]["source_endpoint_included"])
            self.assertEqual(motion.manifest["provenance"]["parent"]["motion_id"], recorded.manifest["motion_id"])
            for key in ("joint_pos", "body_pos_w", "body_quat_w", "contact_state"):
                np.testing.assert_array_equal(motion.arrays[key][:source_frames], recorded.arrays[key])
            np.testing.assert_array_equal(
                motion.arrays["joint_vel"],
                derivative(motion.arrays["joint_pos"].astype(np.float64), .02, True).astype(np.float32))
            loop = effective_loop(motion, "repeat", 0.0)
            arrays = runtime_reference_arrays(motion, loop)
            self.assertEqual(len(arrays["timestamps"]), motion.manifest["loop"]["end_frame_exclusive"])
            wrap = float(np.abs(arrays["joint_pos"][0] - arrays["joint_pos"][-1]).max())
            self.assertLess(wrap, report["closure"]["typical_joint_step_rad"])
            self.assertEqual(report["checks"]["transition_closure"], "passed")
            self.assertGreaterEqual(report["transition"]["clearance_m"]["minimum_after_lift"], -0.001)
            self.assertEqual(report["transition"]["stepping_reference"],
                             inspect_motion(STEPPING).manifest["motion_id"])
            self.assertEqual(report["transition"]["generated_frames_stored"], stepping_frames - 2)

    def test_transition_length_and_existing_output_are_controlled(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "closed"
            append_transition(SOURCE, STEPPING, ASSET, output, motion_id="closed-test", revision="test-v1")
            with self.assertRaisesRegex(Exception, "refusing to overwrite"):
                append_transition(SOURCE, STEPPING, ASSET, output, motion_id="again", revision="test-v1")
            short = Path(tmp) / "short"
            report = append_transition(SOURCE, STEPPING, ASSET, short, motion_id="short", revision="test-v1",
                                       transition_frames=30)
            self.assertEqual(report["transition"]["generated_frames_stored"], 28)
            self.assertEqual(len(inspect_motion(short).arrays["timestamps"]),
                             len(inspect_motion(SOURCE).arrays["timestamps"]) + 28)
            with self.assertRaisesRegex(Exception, "transition_frames"):
                append_transition(SOURCE, STEPPING, ASSET, Path(tmp) / "tiny", motion_id="tiny", revision="1",
                                  transition_frames=2)


if __name__ == "__main__":
    unittest.main()
