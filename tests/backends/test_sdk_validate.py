import unittest
import numpy as np

from sim2real.cli.sdk_validate import SDK_NAMES, joint_maps, joint_target, align_reference_heading


class SdkInterfaceTests(unittest.TestCase):
    def test_joint_order_roundtrip(self):
        names=[f'{leg}_{part}_joint' for part in ('hip','thigh','calf')
               for leg in ('FL','FR','RL','RR')]
        to_sdk,to_policy=joint_maps(names)
        values=np.arange(12)
        np.testing.assert_array_equal(values[to_sdk][to_policy],values)
        self.assertEqual(names[to_sdk[0]],'FR_hip_joint')

    def test_reject_duplicate_joint(self):
        with self.assertRaises(ValueError):
            joint_maps(SDK_NAMES[:-1]+[SDK_NAMES[0]])

    def test_residual_and_limits(self):
        c=dict(action=dict(scale=.5,squash='tanh',clip=None,clip_target_to_limits=True),lower=[-1]*12,upper=[1]*12)
        result=joint_target(np.full(12,.9),np.ones(12),c)
        np.testing.assert_array_equal(result,np.ones(12))
        np.testing.assert_allclose(joint_target(np.zeros(12),np.ones(12),c),.5*np.tanh(1))
        with self.assertRaises(ValueError):
            joint_target(np.zeros(12),np.full(12,np.nan),c)

    def test_heading_alignment_preserves_relative_rotation(self):
        from sim2real.artifacts.kinematics import quaternion_matrix
        initial=np.array([np.cos(.15),np.sin(.15),0,0])
        ref={'body_quat_w':np.tile(initial,(3,2,1))}
        measured=np.array([np.cos(.4),0,0,np.sin(.4)])
        align_reference_heading(ref,0,measured)
        np.testing.assert_allclose(quaternion_matrix(ref['body_quat_w'][0,0]),
                                   quaternion_matrix(measured)@quaternion_matrix(initial),atol=1e-7)


if __name__=='__main__':
    unittest.main()
