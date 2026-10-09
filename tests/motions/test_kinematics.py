import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from rl_infra.artifacts.kinematics import reference_fk_report, check_go2_joint, axis_rotation, forward
from rl_infra.artifacts.robot_asset import check_motion_asset, sha256
from rl_infra.motions.validation import inspect_motion, MotionValidationError

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT/'assets/robots/go2/isaaclab/asset_manifest.json'
URDF = ASSET.parent/'urdf/go2_description.urdf'


class KinematicsTests(unittest.TestCase):
    def test_real_trajectories_match_selected_urdf(self):
        for name in ('side_step_keyframe','side_step_keyframe_opposite'):
            m = inspect_motion(ROOT/'assets/motions'/name)
            report = reference_fk_report(m,URDF,.005,.02)
            self.assertEqual(report['status'],'passed')
            self.assertLess(report['bodies']['FL_foot']['max_position_error_m'],1e-5)

    def test_identity_change_does_not_bind_motion(self):
        motion = inspect_motion(ROOT/'assets/motions/side_step_keyframe')
        m = SimpleNamespace(arrays=motion.arrays,manifest=copy.deepcopy(motion.manifest),report=motion.report)
        m.manifest['asset'] = {'id':'other-model','version':'other','manifest_sha256':'0'*64}
        report = check_motion_asset(m,ASSET)
        self.assertEqual(report['asset_manifest_sha256'],sha256(ASSET))
        self.assertEqual(report['source_asset_manifest_sha256'],'0'*64)
        self.assertEqual(reference_fk_report(m,URDF,.005,.02)['status'],'passed')

    def test_incompatible_reference_position_or_rotation_rejected(self):
        original = inspect_motion(ROOT/'assets/motions/side_step_keyframe')
        for key in ('body_pos_w','body_quat_w'):
            arrays = {k:v.copy() for k,v in original.arrays.items()}
            if key == 'body_pos_w':
                arrays[key][0,1,0] += .1
            else:
                arrays[key][0,1] = [1,0,0,0]
            motion = SimpleNamespace(arrays=arrays,manifest=original.manifest)
            with self.assertRaisesRegex(MotionValidationError,'reference.fk'):
                reference_fk_report(motion,URDF,.005,.02)

    def test_go2_axis_zero_frame_and_topology_checked(self):
        check_go2_joint('FL_hip_joint','base','FL_hip',[1,0,0],np.eye(3))
        for parent,axis,rotation in [('base',[-1,0,0],np.eye(3)),
                                     ('base',[1,0,0],axis_rotation([0,0,1],.1)),
                                     ('FR_hip',[1,0,0],np.eye(3))]:
            with self.assertRaisesRegex(MotionValidationError,'robot.interface'):
                check_go2_joint('FL_hip_joint',parent,'FL_hip',axis,rotation)

    def test_forward_respects_nontrivial_base_rotation(self):
        names = [f'{leg}_{part}_joint' for leg in ('FL','FR','RL','RR') for part in ('hip','thigh','calf')]
        q = np.zeros((1,12))
        identity = forward(URDF,'base',np.zeros((1,3)),np.array([[1,0,0,0]]),names,q)
        rotated = forward(URDF,'base',np.array([[1,2,3]]),np.array([[2**-.5,0,0,2**-.5]]),names,q)
        r = axis_rotation([0,0,1],np.pi/2)
        np.testing.assert_allclose(rotated['FL_foot'][0],identity['FL_foot'][0]@r.T+[1,2,3],atol=1e-12)
