"""Go2 关节序、关节限位与姿态工具（本仓自有实现）。

来源
----
全部**逐字移植**自外部仓库的一份已实机验证的实现
（原 `rl_infra/deploy/go2_stepping_sdk.py` 第 34-50 行与 88-141 行），
目的是让 rl-infra 不再依赖那个仓库。因为真机验收依据的就是这些数值与约定，
所以这里**不做任何"顺手优化"**；若要改动，必须先确认训练/导出侧与真机侧同时改。

三类内容
--------
* **关节序**：`POLICY_JOINT_NAMES` 是 type-major（四个 hip → 四个 thigh → 四个 calf），
  训练与导出侧一直用它；`SDK_JOINT_NAMES` 是 Unitree 的 slot 序（FR/FL/RR/RL × hip/thigh/calf）。
  两者不同，把 SDK 序当 policy 序会直接打乱站立姿态（历史上踩过这个坑）。
* **限位**：按 SDK 序的 `JOINT_LO_SDK`/`JOINT_HI_SDK`，采用 Unitree 官方
  Go2 URDF 数值。前后腿 thigh 范围不同；低层下发目标一律先过这些边界裁剪。
* **四元数**：全部 wxyz、右手系、local→world；`orientation_error` 取 `conj(q)·ref` 的 w 分量
  算 `2·acos(|w|)`，与真机遥测口径一致（`sdk_validate` 与 `kuabu_keyboard` 里另有同功能实现，
  数值一致即可）。
"""
import numpy as np

# -- 关节序 -----------------------------------------------------------------
POLICY_JOINT_NAMES = (
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
)
SDK_JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint"
    for leg in ("FR", "FL", "RR", "RL")
    for joint in ("hip", "thigh", "calf")
)
# policy 序 → SDK 序，与 SDK 序 → policy 序（真机搬运的每一处换序都用这两个，
# 不要各写一遍：写错方向不会报错，只会让机器人扑向错误的姿态）。
SDK_FROM_POLICY = np.asarray([POLICY_JOINT_NAMES.index(name) for name in SDK_JOINT_NAMES])
POLICY_FROM_SDK = np.asarray([SDK_JOINT_NAMES.index(name) for name in POLICY_JOINT_NAMES])

# -- 官方站姿与限位（SDK 序）-----------------------------------------------
GO2_OFFICIAL_STAND_Q_SDK = np.tile(
    np.asarray([0.0, 0.78, -1.43], dtype=np.float32), 4
)
# Unitree official Go2 URDF joint limits.  SDK order is FR, FL, RR, RL and
# each leg is hip, thigh, calf.  Keep float32 so a target clipped by a hook to
# the same published boundary compares exactly at the real-time safety gate.
JOINT_LO_SDK = np.asarray([
    -1.0472, -1.5708, -2.7227,  # FR
    -1.0472, -1.5708, -2.7227,  # FL
    -1.0472, -0.5236, -2.7227,  # RR
    -1.0472, -0.5236, -2.7227,  # RL
], dtype=np.float32)
JOINT_HI_SDK = np.asarray([
    1.0472, 3.4907, -0.83776,  # FR
    1.0472, 3.4907, -0.83776,  # FL
    1.0472, 4.5379, -0.83776,  # RR
    1.0472, 4.5379, -0.83776,  # RL
], dtype=np.float32)

# -- 四元数（wxyz）----------------------------------------------------------
def quat_normalize(q):
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm < 1.0e-8:
        raise RuntimeError("invalid zero IMU quaternion")
    return q / norm


def quat_conjugate(q):
    return np.asarray(q) * np.array([1.0, -1.0, -1.0, -1.0])


def quat_multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_matrix(q):
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_quaternion(q):
    w, x, y, z = quat_normalize(q)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)])


def reference_yaw_alignment(measured_start, reference_start):
    """把参考的初始朝向旋到实测朝向上（只对 yaw，不动 roll/pitch）。"""
    return quat_normalize(
        quat_multiply(
            yaw_quaternion(measured_start),
            quat_conjugate(yaw_quaternion(reference_start)),
        )
    )


def orientation_error(q, reference):
    """实测姿态与参考姿态之间的夹角（rad）。真机中止判据用的就是它。"""
    relative = quat_normalize(quat_multiply(quat_conjugate(q), reference))
    return float(2 * np.arccos(np.clip(abs(relative[0]), 0.0, 1.0)))
