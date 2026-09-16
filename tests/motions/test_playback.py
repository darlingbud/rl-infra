import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from sim2real.motions.playback import PlaybackClock, ReferenceSampler, slerp


class ClockTests(unittest.TestCase):
    def test_end_hold_and_repeat(self):
        clock = PlaybackClock(2.8)
        clock.advance(2.8)
        self.assertTrue(clock.holding)
        clock.advance(0.75)
        self.assertEqual(clock.position, 2.8)
        clock.advance(0.25)
        self.assertEqual(clock.position, 0)
        self.assertEqual(clock.cycles, 1)

    def test_hold_is_wall_time_not_scaled(self):
        for speed in (0.1, 0.5, 1, 2, 4):
            clock = PlaybackClock(2, speed=speed)
            clock.advance(2/speed)
            clock.advance(0.9)
            self.assertTrue(clock.holding)
            clock.advance(0.11)
            self.assertAlmostEqual(clock.position, 0.01*speed)

    def test_pause_in_motion_and_hold(self):
        clock = PlaybackClock(2)
        clock.advance(0.5)
        clock.paused = True
        clock.advance(99)
        self.assertEqual(clock.position, 0.5)
        clock.paused = False
        clock.advance(1.75)
        clock.paused = True
        clock.advance(99)
        self.assertEqual(clock.held, 0.25)
        clock.paused = False
        clock.advance(0.75)
        self.assertEqual(clock.cycles, 1)

    def test_speed_changes_restart_and_delayed_update(self):
        clock = PlaybackClock(2)
        clock.advance(0.5)
        clock.set_speed(2)
        clock.advance(0.5)
        self.assertEqual(clock.position, 1.5)
        clock.paused = True
        clock.restart()
        self.assertEqual(clock.position, 0)
        self.assertTrue(clock.paused)
        self.assertEqual(clock.speed, 2)
        clock.paused = False
        clock.advance(2000.25)
        self.assertEqual(clock.cycles, 1000)
        self.assertEqual(clock.position, 0.5)

    def test_invalid_arguments_and_zero_hold(self):
        for kwargs in ({'duration': 0}, {'duration': 2, 'speed': 0},
                       {'duration': 2, 'hold': -1}, {'duration': 2, 'speed': float('nan')}):
            with self.assertRaises(ValueError):
                PlaybackClock(**kwargs)
        clock = PlaybackClock(2, hold=0)
        clock.advance(4.5)
        self.assertEqual(clock.cycles, 2)
        self.assertEqual(clock.position, 0.5)


class SamplingTests(unittest.TestCase):
    def fixture(self, profile):
        positions = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=float)
        quaternions = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, -1]], dtype=float)
        arrays = {'timestamps': np.array([0., 0.2, 1.]),
                  'joint_names': np.array(['b', 'a']), 'joint_pos': np.array([[0., 1], [2, 3], [4, 5]])}
        if profile == 'source':
            arrays.update(base_pos_w=positions, base_quat_w=quaternions)
        else:
            arrays.update(body_names=np.array(['base']), body_pos_w=positions[:, None],
                          body_quat_w=quaternions[:, None])
        return SimpleNamespace(arrays=arrays, manifest={'profile': profile, 'base_body_name': 'base'})

    def test_nonuniform_interpolation_and_joint_mapping_both_profiles(self):
        for profile in ('source', 'training'):
            sampler = ReferenceSampler(self.fixture(profile), ['a', 'b'])
            position, quaternion, joints = sampler.sample(0.1)
            np.testing.assert_allclose(position, [0.5, 0, 0])
            np.testing.assert_allclose(joints, [2, 1])
            np.testing.assert_allclose(quaternion, [2**-0.5, 0, 0, 2**-0.5])
            np.testing.assert_allclose(sampler.sample(0.6)[0], [2, 0, 0])
            np.testing.assert_allclose(sampler.sample(1)[2], [5, 4])
            with self.assertRaisesRegex(ValueError, 'joint names'):
                ReferenceSampler(self.fixture(profile), ['a', 'c'])

    def test_quaternion_double_cover(self):
        q = np.array([1., 0, 0, 0])
        np.testing.assert_allclose(slerp(q, -q, 0.5), q)

    def test_duplicate_endpoint_is_not_played(self):
        motion = self.fixture('source')
        for key in ('base_pos_w', 'base_quat_w', 'joint_pos'):
            motion.arrays[key][-1] = motion.arrays[key][0]
        sampler = ReferenceSampler(motion, ['a', 'b'])
        self.assertTrue(sampler.skipped_duplicate_endpoint)
        self.assertEqual(len(sampler.timestamps), 2)
        self.assertEqual(sampler.duration, 1.0)
        # The final interval closes smoothly to frame zero; t=duration is frame zero.
        np.testing.assert_allclose(sampler.sample(.6)[0], [.5, 0, 0])
        np.testing.assert_allclose(sampler.sample(1.0)[0], [0, 0, 0])

    def test_nonduplicate_endpoint_is_preserved(self):
        sampler = ReferenceSampler(self.fixture('source'), ['a', 'b'])
        self.assertFalse(sampler.skipped_duplicate_endpoint)
        self.assertEqual(len(sampler.timestamps), 3)
        np.testing.assert_allclose(sampler.sample(1.0)[0], [3, 0, 0])

    def test_manifest_without_source_endpoint_keeps_close_last_frame(self):
        motion=self.fixture('source')
        for key in ('base_pos_w','base_quat_w','joint_pos'):
            motion.arrays[key][-1]=motion.arrays[key][0]
        motion.manifest['loop']={'mode':'repeat','period_s':1.2,'source_endpoint_included':False}
        sampler=ReferenceSampler(motion,['a','b'])
        self.assertFalse(sampler.skipped_duplicate_endpoint)
        self.assertEqual(len(sampler.timestamps),3)

    def test_periodic_manifest_uses_period_not_last_timestamp(self):
        motion=self.fixture('source'); motion.arrays['fps']=np.array(5.)
        motion.manifest['loop']={'mode':'repeat','period_s':1.2,'source_endpoint_included':False}
        sampler=ReferenceSampler(motion,['a','b'])
        self.assertEqual(sampler.duration,1.2)
        np.testing.assert_allclose(sampler.sample(1.1)[0],[1.5,0,0])
        np.testing.assert_allclose(sampler.sample(1.2)[0],[0,0,0])

    def test_stationary_seconds_extend_cycle_on_the_sampling_grid(self):
        motion=self.fixture('source'); motion.arrays['fps']=np.array(5.)
        sampler=ReferenceSampler(motion,['a','b'],.4)
        self.assertEqual(sampler.stationary_frames,2)
        self.assertEqual(sampler.duration,1.4)
        np.testing.assert_allclose(sampler.sample(1.2)[0],[3,0,0])
        with self.assertRaisesRegex(ValueError,'align'):
            ReferenceSampler(motion,['a','b'],.3)


@unittest.skipUnless(importlib.util.find_spec('mujoco'), 'MuJoCo not installed')
class MujocoPlaybackTests(unittest.TestCase):
    def test_viewer_controls_without_opening_window(self):
        from contextlib import nullcontext
        from unittest.mock import patch
        import glfw
        import mujoco.viewer
        from sim2real.backends.mujoco.playback import ReferencePlayer
        root = Path(__file__).resolve().parents[2]
        player = ReferencePlayer(root / 'assets/motions/side_step_keyframe',
                                 root / 'assets/robots/go2/mujoco_grounded/asset_manifest.json', 0.005)
        clock = PlaybackClock(2.8)
        observed = []
        events = [glfw.KEY_SPACE, glfw.KEY_UP, glfw.KEY_SPACE, glfw.KEY_DOWN, glfw.KEY_R]

        class Viewer:
            cam = SimpleNamespace(lookat=np.zeros(3), distance=0, azimuth=0, elevation=0)
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def is_running(self): return len(observed) < 6
            def lock(self): return nullcontext()
            def set_texts(self, texts): self.texts = texts
            def sync(self):
                observed.append((clock.paused, clock.speed, clock.position))
                if events:
                    self.callback(events.pop(0))
        viewer = Viewer()
        def launch(model, data, key_callback):
            viewer.callback = key_callback
            return viewer
        with patch.object(mujoco.viewer, 'launch_passive', side_effect=launch), \
             patch('sim2real.backends.mujoco.playback.time.sleep'), \
             patch('sim2real.backends.mujoco.playback.time.monotonic', side_effect=[i*0.1 for i in range(7)]):
            player.show(clock)
        self.assertTrue(observed[1][0])
        self.assertEqual(observed[2][1], 1.25)
        self.assertEqual(observed[1][2], observed[2][2])
        self.assertFalse(observed[3][0])
        self.assertEqual(observed[4][1], 1)
        self.assertEqual(observed[5][2], 0)

    def test_both_real_clips_all_frames_and_interpolation(self):
        from sim2real.backends.mujoco.playback import ReferencePlayer
        from sim2real.artifacts.robot_asset import sha256
        root = Path(__file__).resolve().parents[2]
        asset = root / 'assets/robots/go2/mujoco_grounded/asset_manifest.json'
        for relative in ('side_step_keyframe', 'side_step_keyframe_opposite'):
            motion = root / 'assets/motions' / relative
            original = sha256(motion / 'motion.npz')
            player = ReferencePlayer(motion, asset, 0.005)
            self.assertEqual(player.check()['samples_checked'], 281)
            player.apply(0.123)
            np.testing.assert_allclose(player.data.qpos[player.mapping['qpos_indices']], player.sampler.sample(0.123)[2])
            self.assertEqual(original, sha256(motion / 'motion.npz'))
