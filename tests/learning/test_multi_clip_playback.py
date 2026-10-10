"""多条轨迹的采样闭环：RSI 抽到的起点 → (轨迹, 轨迹内帧号) → 参考状态必须来自那条轨迹。

这是"训练支持多条轨迹播放 + RSI 范围覆盖所有轨迹"的核心行为，且完全不需要仿真器。
"""
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch

from rl_infra.motions.library import MotionLibrary
from rl_infra.motions.sampling import AdaptiveFrameSampler
from rl_infra.motions.validation import inspect_motion
from rl_infra.policy.observations import (clip_batches, merge_clip_batches, motion_end_mask,
                                          sample_motion_state)

ROOT = Path(__file__).resolve().parents[2]
CLIPS = [ROOT/'assets/motions/side_step_keyframe',
         ROOT/'assets/motions/side_step_keyframe/wbto_kuabu_trial']
SAMPLE_DT = 0.02


def rsi_config(**overrides):
    values = dict(start_mode='adaptive', bin_length=5, initial_failure=0., alpha=.005,
                  base_temperature=1., uniform_floor_weight=.15)
    values.update(overrides)
    return NS(**values)


def motion_config():
    return NS(loop_mode='manifest', loop_stationary_s=0.0, extend_mode='none',
              extend_duration_s=0.0, extend_harmonics=12, extend_keep_travel=True)


class MultiClipPlaybackTests(unittest.TestCase):
    def setUp(self):
        paths = [(path.name, inspect_motion(path)) for path in CLIPS]
        self.library = MotionLibrary.from_motions(paths, motion_config())
        self.reference = {key: torch.cat([torch.tensor(clip.arrays[key], dtype=torch.float32)
                                          for clip in self.library.clips], dim=0)
                          for key in ('joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w',
                                      'body_lin_vel_w', 'body_ang_vel_w', 'contact_state')}
        self.sampler = AdaptiveFrameSampler(self.library.layout(), 1./SAMPLE_DT,
                                            rsi_config(), 'cpu')

    def test_sampling_covers_every_clip_and_stays_inside_it(self):
        torch.manual_seed(0)
        sampled = self.sampler.sample(500)
        clip_ids, frames = self.library.locate(sampled)
        layout = self.library.layout()
        self.assertEqual(set(clip_ids.tolist()), set(range(len(layout))))
        for index, count in enumerate(layout):
            inside = frames[clip_ids == index]
            if inside.numel():
                self.assertTrue(bool((inside >= 0).all() and (inside < count).all()))

    def test_sampled_start_frame_yields_that_clips_pose(self):
        # 每条轨迹各取一个"与另一条确实不同"的帧号，比对采样出的参考状态等于本轨迹该帧、
        # 而不等于另一条轨迹同帧（否则就是串了轨迹）。两条轨迹同源、前几帧可能逐位相同，
        # 所以先在关节位姿上找到第一处差异，用那一帧做判据。
        left = self.library.clips[0].arrays['joint_pos']
        right = self.library.clips[1].arrays['joint_pos']
        differing = next(index for index in range(min(len(left), len(right)))
                         if not torch.allclose(torch.tensor(left[index], dtype=torch.float32),
                                               torch.tensor(right[index], dtype=torch.float32)))
        for index in range(len(CLIPS)):
            start = int(self.library.clip_starts[index])+differing
            sampled = torch.tensor([start])
            clip_ids, frames = self.library.locate(sampled)
            self.assertEqual((int(clip_ids[0]), int(frames[0])), (index, differing))
            state = {}
            for _, mask, clip_reference in clip_batches(self.reference, clip_ids,
                                                        self.library.clip_starts, self.library.layout()):
                merge_clip_batches(state, mask, sample_motion_state(clip_reference,
                                                                   frames.float()*SAMPLE_DT, SAMPLE_DT))
            torch.testing.assert_close(state['joint_pos'][0], self.reference['joint_pos'][start])
            other = int(self.library.clip_starts[1-index])+differing
            self.assertFalse(bool(torch.allclose(state['joint_pos'][0],
                                                 self.reference['joint_pos'][other])))

    def test_each_env_keeps_its_own_clip_in_one_batch(self):
        # 同一批 env 里同时存在两条轨迹时，采样要各取各的（按掩码分批再合并）。
        clip_ids = torch.tensor([0, 1, 1, 0])
        frames = torch.tensor([0, 0, 1, 2])
        times = frames.float()*SAMPLE_DT
        state = {}
        for _, mask, clip_reference in clip_batches(self.reference, clip_ids,
                                                    self.library.clip_starts, self.library.layout()):
            merge_clip_batches(state, mask, sample_motion_state(clip_reference, times[mask], SAMPLE_DT))
        for row in range(len(clip_ids)):
            start = int(self.library.clip_starts[int(clip_ids[row])])+int(frames[row])
            torch.testing.assert_close(state['joint_pos'][row], self.reference['joint_pos'][start])
        self.assertEqual(len(state), len(self.reference))

    def test_motion_end_is_per_env_and_respects_looping(self):
        # 闭合轨迹环绕、一次性轨迹播到末帧结束；同库里混着两种时各按各的收尾。
        counts = torch.tensor([3, 4])
        periodic = torch.tensor([True, False])
        clip_ids = torch.tensor([0, 1])
        last = torch.tensor([2, 3])
        self.assertEqual(motion_end_mask(last, clip_ids, counts, periodic).tolist(), [False, True])
        self.assertEqual(motion_end_mask(torch.tensor([0, 0]), clip_ids, counts, periodic).tolist(),
                         [False, False])
        # 强制"只播一遍"：闭合轨迹也在末帧结束。
        self.assertEqual(motion_end_mask(last, clip_ids, counts, periodic,
                                         terminate_at_motion_end=True).tolist(), [True, True])
        # 纯闭合库：任何帧都不会因参考播完而结束（环绕）。
        self.assertEqual(motion_end_mask(torch.tensor([2, 0]),
                                         torch.tensor([0, 0]),
                                         torch.tensor([3]), torch.tensor([True])).tolist(),
                         [False, False])

    def test_failure_updates_land_on_the_clip_that_was_sampled(self):
        # 覆盖统计：每条轨迹的失败只更新自己那一段桶（分桶按轨迹边界切开）。
        sampled = torch.tensor([0, int(self.library.clip_starts[1])])
        self.sampler.record(sampled, torch.tensor([.2, .6]))
        bins = self.sampler.frame_to_bin[sampled]
        touched = set(self.sampler.bin_clips[bins].tolist())
        self.assertEqual(touched, {0, 1})
        for index in range(len(CLIPS)):
            own = (self.sampler.bin_clips == index) & (self.sampler.counts > 0)
            if index in touched:
                self.assertTrue(bool(own.any()))


if __name__ == '__main__':
    unittest.main()
