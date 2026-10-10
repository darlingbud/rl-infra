"""参考位姿变换：对齐语义、"不动高度"、量纲与不变量的约定。"""
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch

from rl_infra.motions.library import MotionLibrary
from rl_infra.motions.transform import (align_yaw_offset, apply_transform, identity_yaw_offset,
                                       quat_mul, rotate_xy, yaw_of_quat, yaw_quat)
from rl_infra.motions.validation import inspect_motion
from rl_infra.policy.observations import clip_batches, merge_clip_batches, sample_motion_state

ROOT = Path(__file__).resolve().parents[2]
CLIP = ROOT/'assets/motions/side_step_keyframe'
SAMPLE_DT = 0.02


def state_for(body_pos, body_quat):
    return {'body_pos_w': body_pos[:, None],
            'body_quat_w': body_quat[:, None],
            'body_lin_vel_w': torch.tensor([[[1., 0., 0.]]]*len(body_pos)),
            'body_ang_vel_w': torch.tensor([[[0., 0., .5]]]*len(body_pos)),
            'joint_pos': torch.tensor([[.1, .2]]*len(body_pos)),
            'joint_vel': torch.tensor([[.3, .4]]*len(body_pos)),
            'contact_state': torch.tensor([[1.]]*len(body_pos))}


class TransformMathTests(unittest.TestCase):
    def test_yaw_roundtrip_and_rotation(self):
        yaw = torch.tensor([0., .5, -1.2, 2.5])
        torch.testing.assert_close(yaw_of_quat(yaw_quat(yaw)), yaw, atol=1e-5, rtol=0)
        rotated = rotate_xy(torch.tensor([[1., 0., 3.]]), torch.tensor([torch.pi/2]))
        torch.testing.assert_close(rotated, torch.tensor([[0., 1., 3.]]), atol=1e-6, rtol=0)

    def test_quaternion_composition_matches_yaw_addition(self):
        left, right = torch.tensor([.4]), torch.tensor([-.9])
        composed = quat_mul(yaw_quat(left), yaw_quat(right))
        torch.testing.assert_close(yaw_of_quat(composed), left+right, atol=1e-5, rtol=0)

    def test_alignment_puts_the_base_pose_on_the_target_but_keeps_height(self):
        source_pos = torch.tensor([[1., 2., .5]])
        source_quat = yaw_quat(torch.tensor([.3]))
        target_pos = torch.tensor([[-4., 7., .9]])
        target_quat = yaw_quat(torch.tensor([-.8]))
        yaw, offset = align_yaw_offset(source_pos, source_quat, target_pos, target_quat)
        out = apply_transform(state_for(source_pos, source_quat), yaw, offset)
        # xy 对齐到目标；朝向对齐到目标
        torch.testing.assert_close(out['body_pos_w'][0, 0, :2], target_pos[0, :2], atol=1e-6, rtol=0)
        torch.testing.assert_close(yaw_of_quat(out['body_quat_w'][:, 0]), yaw_of_quat(target_quat),
                                   atol=1e-5, rtol=0)
        # 高度保持参考自己的（不做高度对齐）
        self.assertAlmostEqual(float(out['body_pos_w'][0, 0, 2]), .5, places=6)
        # 关节/接触量不变，速度被旋转（90° 时 x→y）
        torch.testing.assert_close(out['joint_pos'], torch.tensor([[.1, .2]]))
        torch.testing.assert_close(out['joint_vel'], torch.tensor([[.3, .4]]))
        torch.testing.assert_close(out['contact_state'], torch.tensor([[1.]]))
        quarter = apply_transform(state_for(source_pos, source_quat),
                                  torch.tensor([torch.pi/2]), torch.zeros(1, 3))
        torch.testing.assert_close(quarter['body_lin_vel_w'][0, 0], torch.tensor([0., 1., 0.]),
                                   atol=1e-6, rtol=0)
        torch.testing.assert_close(quarter['body_ang_vel_w'][0, 0], torch.tensor([0., 0., .5]),
                                   atol=1e-6, rtol=0)

    def test_identity_transform_is_a_no_op(self):
        pos = torch.tensor([[1., 2., .5]]); quat = yaw_quat(torch.tensor([.3]))
        yaw, offset = identity_yaw_offset(1)
        original = state_for(pos, quat)
        out = apply_transform(original, yaw, offset)
        for name, value in original.items():
            torch.testing.assert_close(out[name], value)

    def test_alignment_is_per_environment(self):
        # 两条 env 各自对齐到不同目标：互不影响（接续时每条 env 有自己的锚定）。
        source_pos = torch.tensor([[0., 0., .4], [0., 0., .4]])
        source_quat = yaw_quat(torch.zeros(2))
        target_pos = torch.tensor([[2., 0., .4], [0., -3., .4]])
        target_quat = yaw_quat(torch.tensor([1.0, -1.0]))
        yaw, offset = align_yaw_offset(source_pos, source_quat, target_pos, target_quat)
        out = apply_transform(state_for(source_pos, source_quat), yaw, offset)
        torch.testing.assert_close(out['body_pos_w'][:, 0, :2], target_pos[:, :2], atol=1e-6, rtol=0)
        torch.testing.assert_close(yaw_of_quat(out['body_quat_w'][:, 0]), yaw_of_quat(target_quat),
                                   atol=1e-5, rtol=0)


class TransformSamplingTests(unittest.TestCase):
    """变换接在"按轨迹采样"之后：得到的参考确实落在对齐后的位姿上。"""

    def setUp(self):
        self.library = MotionLibrary.from_motions(
            [(CLIP.name, inspect_motion(CLIP))],
            NS(loop_mode='manifest', loop_stationary_s=0.0, extend_mode='none',
               extend_duration_s=0.0, extend_harmonics=12, extend_keep_travel=True))
        self.reference = {key: torch.tensor(self.library.clips[0].arrays[key], dtype=torch.float32)
                          for key in ('joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w',
                                      'body_lin_vel_w', 'body_ang_vel_w', 'contact_state')}

    def test_transformed_start_frame_matches_the_anchor(self):
        clip_ids = torch.tensor([0])
        frames = torch.tensor([0])
        state = {}
        for _, mask, clip_reference in clip_batches(self.reference, clip_ids,
                                                    self.library.clip_starts, self.library.layout()):
            merge_clip_batches(state, mask, sample_motion_state(clip_reference,
                                                                frames.float()*SAMPLE_DT, SAMPLE_DT))
        base = self.reference['body_pos_w'][0, 0]
        source_quat = self.reference['body_quat_w'][0, 0][None, :]
        target_pos = torch.tensor([[3., -2., .7]])
        yaw, offset = align_yaw_offset(base[None, :], source_quat, target_pos, yaw_quat(torch.tensor([.6])))
        out = apply_transform(state, yaw, offset)
        torch.testing.assert_close(out['body_pos_w'][0, 0, :2], target_pos[0, :2], atol=1e-5, rtol=0)
        torch.testing.assert_close(yaw_of_quat(out['body_quat_w'][:, 0]), torch.tensor([.6]),
                                   atol=1e-5, rtol=0)


if __name__ == '__main__':
    unittest.main()
