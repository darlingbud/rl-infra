"""Original 49-D heading-frame AMP features, history, and discrete weighted demos."""

from __future__ import annotations
import torch
import numpy as np


# Preserve the source kernels' normalization and operation order. The native
# quaternion helpers use different reductions and omit normalization in rotate.
def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    q_vec = q[..., 1:]
    t = 2.0 * torch.cross(q_vec, v, dim=-1)
    return v + q[..., :1] * t + torch.cross(q_vec, t, dim=-1)


def quat_from_euler_xyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    cr, sr = (torch.cos(roll * 0.5), torch.sin(roll * 0.5))
    cp, sp = (torch.cos(pitch * 0.5), torch.sin(pitch * 0.5))
    cy, sy = (torch.cos(yaw * 0.5), torch.sin(yaw * 0.5))
    return torch.stack(
        [
            cy * cr * cp + sy * sr * sp,
            cy * sr * cp - sy * cr * sp,
            cy * cr * sp + sy * sr * cp,
            sy * cr * cp - cy * sr * sp,
        ],
        dim=-1,
    )


def yaw_from_quat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


RAW_ROOT_POS = 0
RAW_ROOT_QUAT = 3
RAW_JOINT_POS = 7
RAW_JOINT_VEL = 19
RAW_FEET_POS = 31
RAW_LIN_VEL = 43
RAW_ANG_VEL = 46
RAW_DIM = 49
DISC_ROOT_POS = 3
DISC_ROOT_QUAT = 4
DISC_JOINT_POS = 12
DISC_JOINT_VEL = 12
DISC_FEET_POS = 12
DISC_LIN_VEL = 3
DISC_ANG_VEL = 3
DISC_STEP_DIM = (
    DISC_ROOT_POS
    + DISC_ROOT_QUAT
    + DISC_JOINT_POS
    + DISC_JOINT_VEL
    + DISC_FEET_POS
    + DISC_LIN_VEL
    + DISC_ANG_VEL
)


def compute_disc_obs_step(raw: torch.Tensor) -> torch.Tensor:
    root_pos = raw[..., RAW_ROOT_POS : RAW_ROOT_POS + 3]
    root_quat = raw[..., RAW_ROOT_QUAT : RAW_ROOT_QUAT + 4]
    joint_pos = raw[..., RAW_JOINT_POS : RAW_JOINT_POS + 12]
    joint_vel = raw[..., RAW_JOINT_VEL : RAW_JOINT_VEL + 12]
    feet_pos = raw[..., RAW_FEET_POS : RAW_FEET_POS + 12].reshape(*raw.shape[:-1], 4, 3)
    lin_vel = raw[..., RAW_LIN_VEL : RAW_LIN_VEL + 3]
    ang_vel = raw[..., RAW_ANG_VEL : RAW_ANG_VEL + 3]
    heading = quat_from_euler_xyz(
        torch.zeros_like(root_pos[..., 0]),
        torch.zeros_like(root_pos[..., 0]),
        yaw_from_quat(root_quat),
    )
    heading_inv = quat_conjugate(heading)
    root_quat_local = quat_mul(heading_inv, root_quat)
    feet_local = quat_apply(heading_inv.unsqueeze(-2), feet_pos - root_pos.unsqueeze(-2)).flatten(
        -2
    )
    lin_vel_local = quat_apply(heading_inv, lin_vel)
    ang_vel_local = quat_apply(heading_inv, ang_vel)
    return torch.cat(
        [root_pos, root_quat_local, joint_pos, joint_vel, feet_local, lin_vel_local, ang_vel_local],
        dim=-1,
    )


def compute_disc_obs(raw_history: torch.Tensor) -> torch.Tensor:
    return compute_disc_obs_step(raw_history).flatten(-2)


class DiscObsHistory:

    def __init__(self, num_envs: int, num_steps: int, device: str | torch.device = 'cpu'):
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.device = device
        self.buffer = torch.zeros(num_envs, num_steps, RAW_DIM, device=device)

    def fill_from_demo(self, env_ids, demo_raw_rows: torch.Tensor) -> None:
        self.buffer[env_ids] = demo_raw_rows

    def push(self, raw: torch.Tensor) -> None:
        self.buffer = torch.roll(self.buffer, shifts=-1, dims=1)
        self.buffer[:, -1] = raw

    def get(self) -> torch.Tensor:
        return self.buffer


class MotionLibrary:

    def __init__(self, path, weights, device='cpu'):
        self.device, self.dtype = (device, torch.float32)
        with np.load(path, allow_pickle=False) as data:
            self.raws = [
                torch.as_tensor(data[f'clip_{i}'].copy(), device=device)
                for i in range(len(weights))
            ]
        self.motion_weights = torch.as_tensor(weights, dtype=torch.float64, device=device)
        self.motion_weights /= self.motion_weights.sum()
        self.neutral_raw = self.raws[0][0]

    def sample_raw_windows(self, count: int, steps: int) -> torch.Tensor:
        motion_index = torch.multinomial(self.motion_weights, count, replacement=True)
        offsets = torch.arange(-(steps - 1), 1, device=self.device)
        out = torch.empty(count, steps, RAW_DIM, device=self.device, dtype=self.dtype)
        for index, raw in enumerate(self.raws):
            selected = motion_index == index
            n = int(selected.sum().item())
            if n == 0:
                continue
            end = torch.randint(0, raw.shape[0], (n,), device=self.device)
            idx = (end.unsqueeze(-1) + offsets.unsqueeze(0)).clamp_(0, raw.shape[0] - 1)
            out[selected] = raw[idx]
        return out

    def reset_raw(self, count: int, steps: int) -> torch.Tensor:
        return self.neutral_raw.reshape(1, 1, -1).expand(count, steps, -1)
