import numpy as np

from rl_infra.backends.unitree.joints import JOINT_HI_SDK, JOINT_LO_SDK


def test_go2_joint_limits_match_official_urdf_in_sdk_order():
    np.testing.assert_array_equal(JOINT_LO_SDK, np.asarray([
        -1.0472, -1.5708, -2.7227,
        -1.0472, -1.5708, -2.7227,
        -1.0472, -0.5236, -2.7227,
        -1.0472, -0.5236, -2.7227,
    ], dtype=np.float32))
    np.testing.assert_array_equal(JOINT_HI_SDK, np.asarray([
        1.0472, 3.4907, -0.83776,
        1.0472, 3.4907, -0.83776,
        1.0472, 4.5379, -0.83776,
        1.0472, 4.5379, -0.83776,
    ], dtype=np.float32))
