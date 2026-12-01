"""Unitree Go2 低层通路：关节约定 + 接管会话。

* `joints.py`  —— 关节序（policy / SDK 两套）、关节限位、官方站姿、四元数工具与姿态误差。
* `session.py` —— 低层接管会话：DDS 收发、状态读取线程、只读预检、脱 sportmode、
  站立插值、阻尼收尾、异常/看门狗处理。

两者都是从外部仓库那份**已实机验证**的实现逐字移植过来的（见各自模块 docstring），
目的：rl-infra 不再依赖任何外部仓库的部署树。
"""
from rl_infra.backends.unitree.joints import (
    GO2_OFFICIAL_STAND_Q_SDK,
    JOINT_HI_SDK,
    JOINT_LO_SDK,
    POLICY_FROM_SDK,
    POLICY_JOINT_NAMES,
    SDK_FROM_POLICY,
    SDK_JOINT_NAMES,
    orientation_error,
    quat_conjugate,
    quat_matrix,
    quat_multiply,
    quat_normalize,
    reference_yaw_alignment,
    yaw_quaternion,
)
from rl_infra.backends.unitree.session import RealSession, udp_rcvbuf_errors

__all__ = [
    'GO2_OFFICIAL_STAND_Q_SDK', 'JOINT_HI_SDK', 'JOINT_LO_SDK',
    'POLICY_FROM_SDK', 'POLICY_JOINT_NAMES', 'SDK_FROM_POLICY', 'SDK_JOINT_NAMES',
    'orientation_error', 'quat_conjugate', 'quat_matrix', 'quat_multiply',
    'quat_normalize', 'reference_yaw_alignment', 'yaw_quaternion',
    'RealSession', 'udp_rcvbuf_errors',
]
