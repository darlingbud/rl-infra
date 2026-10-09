"""Closed-loop wrapping retains phase progression beyond a randomly sampled start."""
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from rl_infra.config.runtime import compose_experiment
from rl_infra.motions.loop import effective_loop, runtime_reference_arrays, advance_frames
from rl_infra.motions.validation import inspect_motion

ROOT = Path(__file__).resolve().parents[2]


class LoopTests(unittest.TestCase):
    def test_current_clips_close_without_modifying_assets(self):
        for name in ('side_step_keyframe','side_step_keyframe_opposite'):
            motion = inspect_motion(ROOT/'assets/motions'/name)
            self.assertEqual(effective_loop(motion,'manifest')['mode'],'none')
            loop = effective_loop(motion,'repeat')
            self.assertEqual(loop['mode'],'repeat')
            self.assertAlmostEqual(loop['period_s'],2.8)
            self.assertEqual(loop['end_frame_exclusive'],140)
            self.assertTrue(loop['source_endpoint_included'])
            self.assertLess(loop['seam']['max_body_position_m'],.0001)
            self.assertGreater(loop['seam']['max_joint_velocity_difference_rad_s'],.1)
            self.assertEqual(motion.manifest['loop']['mode'],'none')

    def test_runtime_reference_skips_duplicate_and_rebuilds_all_velocities(self):
        motion = inspect_motion(ROOT/'assets/motions/kuabu_freebase_dynamics_experimental')
        loop = effective_loop(motion,'repeat')
        arrays = runtime_reference_arrays(motion,loop)
        self.assertEqual(len(arrays['timestamps']),140)
        dt = 1/float(arrays['fps'])
        from rl_infra.motions.prepare import derivative,angular_velocity
        np.testing.assert_array_equal(arrays['joint_vel'],derivative(arrays['joint_pos'].astype(float),dt,True).astype(np.float32))
        np.testing.assert_array_equal(arrays['body_lin_vel_w'],derivative(arrays['body_pos_w'].astype(float),dt,True).astype(np.float32))
        expected=np.stack([angular_velocity(arrays['body_quat_w'][:,i].astype(float),dt,True)
                           for i in range(arrays['body_quat_w'].shape[1])],axis=1).astype(np.float32)
        np.testing.assert_array_equal(arrays['body_ang_vel_w'],expected)

    def test_stationary_seconds_append_zero_velocity_first_pose(self):
        motion=inspect_motion(ROOT/'assets/motions/kuabu_freebase_dynamics_experimental')
        loop=effective_loop(motion,'repeat',.4)
        arrays=runtime_reference_arrays(motion,loop)
        self.assertEqual(loop['motion_end_frame_exclusive'],140)
        self.assertEqual(loop['stationary_frames'],20)
        self.assertEqual(loop['end_frame_exclusive'],160)
        self.assertAlmostEqual(loop['period_s'],3.2)
        self.assertEqual(len(arrays['timestamps']),160)
        for key in ('joint_pos','body_pos_w','body_quat_w','contact_state'):
            np.testing.assert_array_equal(arrays[key][140:],np.repeat(arrays[key][:1],20,axis=0))
        for key in ('joint_vel','body_lin_vel_w','body_ang_vel_w'):
            np.testing.assert_array_equal(arrays[key][140:],np.zeros_like(arrays[key][140:]))
        with self.assertRaisesRegex(ValueError,'align'):
            effective_loop(motion,'repeat',.011)

    def test_random_starts_wrap_and_keep_advancing(self):
        initial = torch.tensor([0,70,139,140])
        frames = initial.clone()
        for _ in range(141):
            frames = advance_frames(frames,141,True)
        torch.testing.assert_close(frames,initial)
        for _ in range(359):
            frames = advance_frames(frames,141,True)
        torch.testing.assert_close(frames,(initial+500)%141)
        torch.testing.assert_close(advance_frames(initial,141,False),torch.tensor([1,71,140,140]))

    def test_nonclosed_clip_is_rejected(self):
        source = inspect_motion(ROOT/'assets/motions/side_step_keyframe')
        motion = SimpleNamespace(manifest=copy.deepcopy(source.manifest),
                                 arrays={k:np.array(v,copy=True) for k,v in source.arrays.items()})
        motion.arrays['body_pos_w'][-1,:,1] += .28
        with self.assertRaisesRegex(ValueError,'not a closed pose loop'):
            effective_loop(motion,'repeat')

    def test_loop_configuration(self):
        from rl_infra.config.schema import Motion
        self.assertEqual(Motion().loop_mode,'manifest')
        self.assertEqual(Motion().loop_stationary_s,0.)
        c = compose_experiment(ROOT).config
        self.assertEqual(c.motion.loop_mode,'repeat')
        self.assertEqual(c.task.episode_length_s,10.)


if __name__ == '__main__':
    unittest.main()
