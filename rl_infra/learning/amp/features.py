"""AMP 判别输入特征，对齐 MimicKit 的 `compute_disc_obs` / `compute_tar_obs` / `compute_disc_vel_obs`。

对应关系（MimicKit 文件 → 本模块）：
- `mimickit/envs/amp_env.py::compute_disc_obs`      → `compute_disc_obs`
- `mimickit/envs/deepmimic_env.py::compute_tar_obs` → `compute_tar_obs`
- `mimickit/envs/amp_env.py::compute_disc_vel_obs`  → `compute_disc_vel_obs`
- `mimickit/util/torch_util.py::quat_to_tan_norm`   → `quat_to_tan_norm`
- `mimickit/anim/kin_char_model.py::dof_to_rot`（hinge 分支）→ `joint_rotations`

四元数约定差异：MimicKit 用 xyzw（w 在最后），本仓库用 wxyz（w 在第一位）。
本模块全部按 wxyz 实现；`quat_to_tan_norm` 的语义（取 R 的 x̂、ẑ 两个轴）与 MimicKit 一致。

单帧特征布局（`global_obs=True`、含高度、含 dof_vel 时）：
    root 相对位置 3 | root 旋转 6 | 各关节旋转 6×J | key body 相对位置 3×K | root 线速度 3 | root 角速度 3 | dof_vel J
Go2（J=12、K=4）→ 3+6+72+12+3+3+12 = 111 维/帧；`num_obs_steps=10` → 1110 维判别输入。
帧间隔由 AMP `duration_time` 和控制周期派生，不影响这里的输入维度。
"""
import torch

from rl_infra.environment.robot.quaternion import multiply, rotate


def quat_normalize(q):
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)


def axis_angle_to_quat(axis, angle):
    """轴角 → 四元数（wxyz）。`axis` (...,3) 与 `angle` (...,) 形状可广播。

    对应 MimicKit `torch_util.axis_angle_to_quat`（那里返回 xyzw）。
    """
    half = (angle / 2).unsqueeze(-1)
    xyz = torch.nn.functional.normalize(axis, dim=-1) * torch.sin(half)
    return quat_normalize(torch.cat((torch.cos(half), xyz), dim=-1))


def joint_rotations(joint_pos, joint_axes):
    """关节角 → 关节旋转四元数（wxyz），对应 MimicKit `dof_to_rot` 的 hinge 分支。

    `joint_pos` (...,J)、`joint_axes` (J,3)：Go2 的轴取自 MJCF（hip 为 x，thigh/calf 为 y），
    由调用方按关节顺序给出，不在此硬编码。
    """
    if joint_axes.shape[-2] != joint_pos.shape[-1] or joint_axes.shape[-1] != 3:
        raise ValueError('joint_axes must be (J,3) matching joint_pos last dim')
    axes = joint_axes.to(device=joint_pos.device, dtype=joint_pos.dtype)
    axes = axes.reshape((1,) * (joint_pos.dim() - 2) + tuple(axes.shape))
    return axis_angle_to_quat(axes.expand(joint_pos.shape + (3,)), joint_pos)


def quat_to_tan_norm(q):
    """四元数 → 6D 旋转特征 `[R·x̂, R·ẑ]`（wxyz 输入），对应 MimicKit `quat_to_tan_norm`。"""
    q = quat_normalize(q)
    tan_ref = torch.zeros_like(q[..., :3])
    tan_ref[..., 0] = 1.0
    norm_ref = torch.zeros_like(q[..., :3])
    norm_ref[..., -1] = 1.0
    return torch.cat((rotate(q, tan_ref), rotate(q, norm_ref)), dim=-1)


def heading_quat_inv(q):
    """只保留绕 z 的 yaw 并取逆（wxyz），对应 MimicKit `calc_heading_quat_inv`。"""
    q = quat_normalize(q)
    w, z = q[..., :1], q[..., 3:4]
    zeros = torch.zeros_like(w)
    return quat_normalize(torch.cat((w, zeros, zeros, -z), dim=-1))


def _rotate_heading(heading_inv, vectors):
    """用 (...,4) 的 heading 逆旋转 (...,3) 或 (...,K,3) 向量，形状保持不变。"""
    if vectors.numel() == 0:
        return vectors
    q_flat = heading_inv.reshape(-1, 4)
    v_flat = vectors.reshape(-1, vectors.shape[-1])
    repeat, remainder = divmod(v_flat.shape[0], q_flat.shape[0])
    if remainder:
        raise ValueError('heading rotation shape mismatch')
    if repeat != 1:
        q_flat = q_flat.repeat_interleave(repeat, dim=0)
    return rotate(q_flat, v_flat).reshape(vectors.shape)


def reference_root(root_pos, root_rot, *, global_obs=True):
    """每环境一个参考 root 位姿（不是每帧）。

    对应 MimicKit `amp_env`：`_track_global_root()` 为真（即 `global_obs=True`）时参考系取
    单位元（世界系绝对特征），否则取**最后一帧**（当前帧）的 root 位姿做 heading 局部化。
    """
    if global_obs:
        ref_pos = torch.zeros_like(root_pos[..., -1, :])
        ref_rot = torch.zeros_like(root_rot[..., -1, :])
        ref_rot[..., 0] = 1.0
        return ref_pos, ref_rot
    return root_pos[..., -1, :], root_rot[..., -1, :]


def compute_tar_obs(ref_root_pos, ref_root_rot, root_pos, root_rot, joint_rot, key_pos,
                    *, global_obs=True, root_height_obs=True):
    """位置部分特征，对应 MimicKit `deepmimic_env.compute_tar_obs`。

    形状：`ref_root_pos` (B,3)、`ref_root_rot` (B,4)（每环境一个，见 `reference_root`）；
    `root_pos` (B,T,3)、`root_rot` (B,T,4)、`joint_rot` (B,T,J,4)、`key_pos` (B,T,K,3)；
    返回 (B,T,F)。
    """
    root_pos_obs = root_pos - ref_root_pos.unsqueeze(-2)
    key_pos = key_pos - root_pos.unsqueeze(-2) if key_pos.numel() else key_pos

    if not global_obs:
        heading_inv = heading_quat_inv(ref_root_rot)                      # (B,4)
        root_pos_obs = _rotate_heading(heading_inv, root_pos_obs)
        # 每帧各乘一次同一个 heading 逆（MimicKit 先 repeat 到 (B,T,4) 再 quat_mul）。
        root_rot = multiply(heading_inv.unsqueeze(-2).expand(root_rot.shape[:-1] + (4,)), root_rot)
        key_pos = _rotate_heading(heading_inv, key_pos) if key_pos.numel() else key_pos

    if root_height_obs:
        # 高度用绝对 z（与 MimicKit `root_pos_obs[...,2] = root_pos[...,2]` 一致）。
        root_pos_obs = torch.cat((root_pos_obs[..., :2], root_pos[..., 2:3]), dim=-1)
    else:
        root_pos_obs = root_pos_obs[..., :2]

    obs = [root_pos_obs, quat_to_tan_norm(root_rot), quat_to_tan_norm(joint_rot).flatten(-2, -1)]
    if key_pos.numel():
        obs.append(key_pos.flatten(-2, -1))
    return torch.cat(obs, dim=-1)


def compute_disc_vel_obs(ref_root_rot, root_vel, root_ang_vel, dof_vel,
                         *, global_obs=True, dof_vel_obs=True):
    """速度部分特征，对应 MimicKit `amp_env.compute_disc_vel_obs`。"""
    if global_obs:
        root_vel_obs, root_ang_vel_obs = root_vel, root_ang_vel
    else:
        heading_inv = heading_quat_inv(ref_root_rot)
        root_vel_obs = _rotate_heading(heading_inv, root_vel)
        root_ang_vel_obs = _rotate_heading(heading_inv, root_ang_vel)

    obs = [root_vel_obs, root_ang_vel_obs]
    if dof_vel_obs:
        obs.append(dof_vel)
    return torch.cat(obs, dim=-1)


def compute_disc_obs(ref_root_pos, ref_root_rot, root_pos, root_rot, root_vel, root_ang_vel,
                     joint_rot, dof_vel, key_pos, *, global_obs=True, root_height_obs=True,
                     dof_vel_obs=True):
    """判别输入，对应 MimicKit `amp_env.compute_disc_obs`：过去 T 帧特征展平成 (B, T*F)。

    输入形状均为 (B,T,...)，帧顺序为**时间升序**（最早帧在前、当前帧在最后），
    与 MimicKit 的 `torch.flip(-dt*arange(0,T))` 一致。
    """
    pos_obs = compute_tar_obs(ref_root_pos, ref_root_rot, root_pos, root_rot, joint_rot, key_pos,
                              global_obs=global_obs, root_height_obs=root_height_obs)
    vel_obs = compute_disc_vel_obs(ref_root_rot, root_vel, root_ang_vel, dof_vel,
                                   global_obs=global_obs, dof_vel_obs=dof_vel_obs)
    return torch.cat((pos_obs, vel_obs), dim=-1).flatten(1, -1)


def disc_obs_frame_dim(num_joints, num_key_bodies, *, global_obs=True, root_height_obs=True,
                       dof_vel_obs=True):
    """单帧判别特征维度；用于配置校验与测试（MimicKit 由输入形状求和得到）。"""
    pos = (3 if root_height_obs else 2) + 6 + 6 * num_joints + 3 * num_key_bodies
    vel = 3 + 3 + (num_joints if dof_vel_obs else 0)
    return pos + vel
