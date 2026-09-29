from pathlib import Path
import unittest

import numpy as np

from sim2real.motions import generate as trajectory
from sim2real.motions.loop import effective_loop, runtime_reference_arrays
from sim2real.motions.validation import inspect_motion


ROOT = Path(__file__).resolve().parents[2]
# The splice tests need a one-shot clip that is stationary at both ends. The fixture is a
# tracked asset so the suite also runs on a fresh clone; UNSETTLED just has to be a clip that
# is still moving at an end, so any such asset works and it is deliberately not drawn from the
# same family as SOURCE.
SOURCE = ROOT / "assets/motions/kaihetiao_ik"
UNSETTLED = ROOT / "assets/motions/kaihe0915"
ASSET = ROOT / "assets/robots/go2/isaaclab/asset_manifest.json"


class Settings:
    def __init__(self, **values):
        self.__dict__.update(values)


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = inspect_motion(SOURCE)
        cls.frames = len(cls.source.arrays["timestamps"])
        cls.fps = float(cls.source.arrays["fps"])

    def period_s(self, repeats):
        return repeats * trajectory.frames_per_unit(self.frames) / self.fps

    def test_splice_closes_on_itself_and_declares_a_repeat_loop(self):
        motion = trajectory.generate(self.source, mode="pingpong")
        frames = len(motion.arrays["timestamps"])
        self.assertEqual(frames, trajectory.frames_per_unit(self.frames) + 1)
        np.testing.assert_array_equal(motion.arrays["joint_pos"][0], motion.arrays["joint_pos"][-1])
        np.testing.assert_array_equal(motion.arrays["body_pos_w"][0], motion.arrays["body_pos_w"][-1])
        np.testing.assert_array_equal(motion.arrays["body_quat_w"][0], motion.arrays["body_quat_w"][-1])
        np.testing.assert_array_equal(motion.arrays["contact_state"][0], motion.arrays["contact_state"][-1])
        loop = motion.manifest["loop"]
        self.assertEqual(loop["mode"], "repeat")
        self.assertEqual(loop["end_frame_exclusive"], frames - 1)
        self.assertTrue(loop["source_endpoint_included"])
        self.assertAlmostEqual(loop["period_s"], (frames - 1) / self.fps)
        self.assertEqual(loop["cycle_translation_w"], [0.0, 0.0, 0.0])
        self.assertEqual(loop["cycle_yaw_rad"], 0.0)
        self.assertEqual(motion.manifest["sampling"]["frames"], frames)
        self.assertEqual(motion.manifest["arrays"]["timestamps"]["shape"], [frames])

    def test_the_ordinary_repeat_path_accepts_the_generated_clip(self):
        motion = trajectory.generate(self.source, mode="pingpong", duration_s=10.0)
        loop = effective_loop(motion, "repeat", 0.0)
        self.assertEqual(loop["mode"], "repeat")
        self.assertEqual(loop["end_frame_exclusive"], len(motion.arrays["timestamps"]) - 1)
        arrays = runtime_reference_arrays(motion, loop)
        self.assertEqual(len(arrays["joint_vel"]), loop["end_frame_exclusive"])

    def test_mirror_vertices_cancel_exactly_and_the_wrap_stays_negligible(self):
        motion = trajectory.generate(self.source, mode="pingpong", duration_s=10.0)
        loop = effective_loop(motion, "repeat", 0.0)
        joint_vel = np.asarray(runtime_reference_arrays(motion, loop)["joint_vel"])
        unit = trajectory.frames_per_unit(self.frames)
        vertex = self.frames - 1
        while vertex < len(joint_vel):
            self.assertEqual(float(np.abs(joint_vel[vertex]).max()), 0.0)
            vertex += unit
        typical = float(np.percentile(np.abs(joint_vel).max(1), 99))
        self.assertLess(float(np.abs(joint_vel[0]).max()), 0.01 * typical)
        self.assertLess(float(np.abs(joint_vel[-1]).max()), 0.01 * typical)

    def test_forward_kinematics_rebuild_matches_mirrored_stored_bodies(self):
        from sim2real.artifacts.robot_asset import contained, resolve_asset

        urdf = contained(ASSET.parent, resolve_asset(ASSET)["entrypoint"])
        mirrored = trajectory.generate(self.source, mode="pingpong", repeats=2)
        rebuilt = trajectory.generate(self.source, mode="pingpong", repeats=2, urdf=urdf)
        for key in ("joint_pos", "body_pos_w", "body_quat_w"):
            np.testing.assert_allclose(mirrored.arrays[key], rebuilt.arrays[key], rtol=1e-6, atol=1e-6)
        quat = rebuilt.arrays["body_quat_w"]
        self.assertTrue(bool((np.sum(quat[1:] * quat[:-1], axis=-1) >= 0).all()))

    def test_repeats_follow_the_requested_period(self):
        # Durations are expressed in units of one out-and-back cycle, so the expectations do
        # not silently depend on how long the source clip happens to be.
        unit_s = trajectory.frames_per_unit(self.frames) / self.fps
        for duration, repeats in ((0.0, 1), (0.5 * unit_s, 1), (1.5 * unit_s, 2), (3.5 * unit_s, 4)):
            motion = trajectory.generate(self.source, mode="pingpong", duration_s=duration)
            achieved = motion.manifest["loop"]["period_s"]
            self.assertAlmostEqual(achieved, self.period_s(repeats))
            self.assertGreaterEqual(achieved, duration)
        self.assertEqual(trajectory.units_for_duration(self.frames, self.fps, 2.0 * unit_s), 2)
        self.assertEqual(trajectory.units_for_duration(self.frames, self.fps, 0.0), 1)

    def test_clip_that_is_still_moving_at_its_ends_is_refused(self):
        with self.assertRaisesRegex(ValueError, "must be stationary at both ends"):
            trajectory.generate(inspect_motion(UNSETTLED), mode="pingpong")

    def test_unknown_mode_and_invalid_repeats_are_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown generation mode"):
            trajectory.generate(self.source, mode="loop")
        with self.assertRaisesRegex(ValueError, "positive integer"):
            trajectory.generate(self.source, mode="pingpong", repeats=0)

    def test_disabled_by_default_and_read_off_the_motion_config(self):
        self.assertIsNone(trajectory.from_config(Settings(extend_mode="none", extend_duration_s=0.0)))
        self.assertIsNone(trajectory.from_config({}))
        expected = {"mode": "pingpong", "duration_s": 7.0}
        self.assertEqual(trajectory.from_config(Settings(extend_mode="pingpong", extend_duration_s=7.0)), expected)
        self.assertEqual(trajectory.from_config({"extend_mode": "pingpong", "extend_duration_s": 3}), 
                         {"mode": "pingpong", "duration_s": 3.0})
        self.assertIs(trajectory.generate(self.source), self.source)

    def test_the_loop_carries_the_generation_spec_for_the_runtime_arrays(self):
        loop = effective_loop(self.source, "repeat", 0.0,
                              motion_config=Settings(extend_mode="pingpong", extend_duration_s=10.0))
        self.assertEqual(loop["generation"], {"mode": "pingpong", "duration_s": 10.0})
        units = trajectory.units_for_duration(self.frames, self.fps, 10.0)
        self.assertEqual(loop["period_s"], self.period_s(units))
        arrays = runtime_reference_arrays(self.source, loop)
        self.assertEqual(len(arrays["timestamps"]), loop["end_frame_exclusive"])

WALK_SOURCE = ROOT / "assets/motions/panda_walk_roll08"


class CycleGenerationTests(unittest.TestCase):
    """`cycle` reads a periodic clip, averages its repeats and resynthesises one orbit.

    Its source is a mid-stride walk: both ends are still moving, which is exactly the case the
    out-and-back splice refuses, and the clip holds three whole 60-frame strides at 50 Hz.
    """

    @classmethod
    def setUpClass(cls):
        cls.walk = inspect_motion(WALK_SOURCE)
        cls.frames = len(cls.walk.arrays["timestamps"])
        cls.fps = float(cls.walk.arrays["fps"])
        cls.period = trajectory.estimate_period_frames(cls.walk)
        cls.base = cls.walk.arrays["body_names"].tolist().index("base")

    def test_period_estimate_matches_the_authored_stride(self):
        self.assertEqual(self.period, 60)
        self.assertEqual(self.frames // self.period, 3)

    def test_cycle_tiles_whole_cycles_and_returns_to_its_first_pose(self):
        motion = trajectory.generate(self.walk, mode="cycle", duration_s=10.0)
        frames = len(motion.arrays["timestamps"])
        cycles = int(np.ceil(10.0 * self.fps / self.period))
        self.assertEqual(frames, cycles * self.period + 1)
        np.testing.assert_allclose(motion.arrays["joint_pos"][0], motion.arrays["joint_pos"][-1], atol=1e-9)
        np.testing.assert_allclose(motion.arrays["body_quat_w"][0], motion.arrays["body_quat_w"][-1], atol=1e-9)
        np.testing.assert_array_equal(motion.arrays["contact_state"][0], motion.arrays["contact_state"][-1])
        travel = (motion.arrays["body_pos_w"][-1, self.base, 0]
                  - motion.arrays["body_pos_w"][0, self.base, 0])
        per_cycle = ((self.walk.arrays["body_pos_w"][-1, self.base, 0]
                      - self.walk.arrays["body_pos_w"][0, self.base, 0])
                     / (self.frames // self.period))
        self.assertAlmostEqual(travel, cycles * per_cycle, delta=0.02)
        # A travelling extension cannot wrap onto itself, so it stays a one-shot clip.
        self.assertEqual(motion.manifest["loop"]["mode"], "none")
        self.assertEqual(motion.manifest["processing"][-1]["parameters"]["mode"], "cycle")

    def test_cycle_in_place_declares_a_closed_repeat_loop(self):
        motion = trajectory.generate(self.walk, mode="cycle", duration_s=6.0, keep_travel=False)
        loop = motion.manifest["loop"]
        self.assertEqual(loop["mode"], "repeat")
        self.assertEqual(loop["end_frame_exclusive"], len(motion.arrays["timestamps"]) - 1)
        self.assertEqual(loop["cycle_translation_w"], [0.0, 0.0, 0.0])
        self.assertTrue(loop["source_endpoint_included"])

    def test_cycle_refuses_a_clip_that_holds_too_few_repeats(self):
        with self.assertRaisesRegex(ValueError, "required to average one orbit"):
            trajectory.generate(self.walk, mode="cycle", duration_s=5.0, period_frames=self.frames)

    def test_cycle_is_reachable_from_the_motion_config_and_reaches_the_runtime(self):
        settings = Settings(extend_mode="cycle", extend_duration_s=4.0,
                            extend_harmonics=8, extend_keep_travel=False)
        self.assertEqual(trajectory.from_config(settings),
                         {"mode": "cycle", "duration_s": 4.0, "harmonics": 8, "keep_travel": False})
        loop = effective_loop(self.walk, "repeat", 0.0, motion_config=settings)
        self.assertEqual(loop["mode"], "repeat")
        arrays = runtime_reference_arrays(self.walk, loop)
        cycles = int(np.ceil(4.0 * self.fps / self.period))
        self.assertEqual(len(arrays["timestamps"]), cycles * self.period)
        np.testing.assert_allclose(arrays["joint_pos"][0], arrays["joint_pos"][self.period], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
