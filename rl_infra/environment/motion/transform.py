"""参考轨迹的位姿（刚体）变换：把一条轨迹对齐到机器人当前 base 位姿后接着播。

用途：多条**一次性**轨迹的接续。一条轨迹播完后不重置 episode，而是把下一条轨迹的
**起点位姿**刚性变换到机器人当前的 base 位姿（对齐 xy 平面位置与朝向），于是机器人
不需要被瞬移 —— 参考自己来对齐机器人。这与 MimicKit 处理循环接缝的思路一致
（`wrap_delta` 只做 xy、把 z 置零），只是这里是"跨轨迹对齐"而不是"自环绕"。

约定（刻意保持最小语义）：

- 位置 `*_pos_w`、朝向 `body_quat_w`、线/角速度 `*_vel_w` 一起变；**关节量不变**
  （关节是相对量），`contact_state` 等离散标签不变。
- **不做高度对齐**：offset 的 z 恒为 0，高度交给参考轨迹自己决定（高度是任务语义）。
- 变换是**逐 env**的：每条 env 有自己的 `(yaw, offset)`，在换轨那一刻按当时的 base
  位姿算出来，本段内保持不变。
"""
import torch


def yaw_of_quat(quat):
    """wxyz 四元数 → 绕 z 的偏航角（弧度）。"""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def yaw_quat(yaw):
    """偏航角 → wxyz 四元数，形状 (..., 4)，便于与参考四元数左乘。"""
    half = yaw/2
    out = torch.zeros(*yaw.shape, 4, dtype=yaw.dtype, device=yaw.device)
    out[..., 0], out[..., 3] = torch.cos(half), torch.sin(half)
    return out


def quat_mul(left, right):
    """wxyz 四元数乘法 left⊗right（先 right 后 left）。"""
    lw, lx, ly, lz = left[..., 0], left[..., 1], left[..., 2], left[..., 3]
    rw, rx, ry, rz = right[..., 0], right[..., 1], right[..., 2], right[..., 3]
    return torch.stack((lw*rw-lx*rx-ly*ry-lz*rz,
                        lw*rx+lx*rw+ly*rz-lz*ry,
                        lw*ry-lx*rz+ly*rw+lz*rx,
                        lw*rz+lx*ry-ly*rx+lz*rw), dim=-1)


def rotate_xy(vector, yaw):
    """绕 z 旋转 xy 分量，z 不变。"""
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    x, y, z = vector[..., 0], vector[..., 1], vector[..., 2]
    return torch.stack((cos*x-sin*y, sin*x+cos*y, z), dim=-1)


def align_yaw_offset(source_pos, source_quat, target_pos, target_quat):
    """把 source 的 base 位姿对齐到 target：返回 `(yaw, offset)`，形状 (N,) / (N,3)。

    对齐后 `rotate_xy(source_pos, yaw) + offset` 的 xy 等于 `target_pos` 的 xy，
    朝向等于 `target_quat` 的朝向；offset 的 z 恒为 0（不做高度对齐）。
    """
    yaw = yaw_of_quat(target_quat)-yaw_of_quat(source_quat)
    rotated = rotate_xy(source_pos, yaw)
    offset = torch.zeros_like(source_pos)
    offset[..., :2] = target_pos[..., :2]-rotated[..., :2]
    return yaw, offset


def apply_transform(state, yaw, offset):
    """把 `(yaw, offset)` 施加到采样出的参考状态上。

    `state` 是 `sample_motion_state` 的返回（名字 → 张量 (N, ...)）。位置/朝向/速度按
    刚体变换处理，其余键（`joint_pos`/`joint_vel`/`contact_state`…）原样返回。
    `yaw`/`offset` 形状为 (N,) / (N,3)，与 state 的第一维逐 env 对应。
    """
    yaw_column, offset_row = yaw[:, None], offset[:, None, :]
    result = {}
    for name, value in state.items():
        if name.endswith('_pos_w'):
            result[name] = rotate_xy(value, yaw_column)+offset_row
        elif name.endswith('_quat_w'):
            # body_quat_w 是 (N,B,4)，观测辅助字段 reference_base_quat_w 是 (N,4)。
            # 统一左乘锚定 yaw，广播维数按输入补齐。
            rotation = yaw_quat(yaw)
            while rotation.dim() < value.dim():
                rotation = rotation.unsqueeze(1)
            result[name] = quat_mul(rotation, value)
        elif name.endswith('_vel_w'):
            result[name] = rotate_xy(value, yaw_column)
        else:
            result[name] = value
    return result


def identity_yaw_offset(count, device=None, dtype=torch.float32):
    """恒等变换（每个 episode/每条 env 的初始锚定）。"""
    return torch.zeros(count, device=device, dtype=dtype), torch.zeros(count, 3, device=device, dtype=dtype)
