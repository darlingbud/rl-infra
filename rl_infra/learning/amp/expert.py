"""专家（动捕）判别输入采样，对齐 MimicKit `mimickit/envs/amp_env.py::fetch_disc_obs_demo`
与 `_fetch_disc_demo_data`。

差异与约定：
- MimicKit 从 `motion_lib` 的多个 clip 里均匀采样 `(motion_id, time)`；本实现支持传入若干
  `MotionClip`（当前训练只有一条 `motion.bundle`，可扩展成专家轨迹库），采样规则一致：先均匀选 clip、
  再在 clip 时长内均匀选时间。
- 取帧规则一致：以 `t0` 为当前帧，根据 `duration_time` 与 `control_dt`
  自动计算整数跳帧间隔，向前取 `num_obs_steps` 帧，并按**时间升序**展平。
- MimicKit 的 `_track_global_root()` 为真时参考系取单位元（世界系绝对特征）。本实现按配置的
  `global_obs` 对应这一分支：`global_obs=True` 用单位元参考系，`False` 用**当前帧**（最后一帧）的
  root 位姿做 heading 局部化。
- 关节旋转由关节角按各自轴生成（MimicKit `kin_char_model.dof_to_rot` 的 hinge 分支）：
  Go2 关节轴取自 `assets/robots/go2/mujoco*/legacy_template.xml`（hip 为 x，thigh/calf 为 y）。
"""
from dataclasses import dataclass

import torch

from rl_infra.learning.amp.features import (compute_disc_obs, disc_obs_frame_dim, joint_rotations,
                                  quat_normalize, reference_root)
from rl_infra.learning.amp.history import history_stride_steps


def joint_axes_from_names(joint_names):
    """按 Go2 MJCF 约定给出关节轴：`*_hip_joint` → x，其余（thigh/calf）→ y。"""
    axes = torch.zeros(len(joint_names), 3)
    for i, name in enumerate(joint_names):
        if str(name).endswith('hip_joint'):
            axes[i, 0] = 1.0
        else:
            axes[i, 1] = 1.0
    return axes


def _interp(values, times, frame_times):
    """按时间线性插值；`values` (T,...)、`frame_times` (T,)、`times` (N,)。"""
    upper = torch.searchsorted(frame_times, times, right=True).clamp(1, frame_times.numel() - 1)
    lower = (upper - 1).clamp_min(0)
    t0, t1 = frame_times[lower], frame_times[upper]
    weight = ((times - t0) / torch.clamp_min(t1 - t0, 1e-9)).reshape((-1,) + (1,) * (values.dim() - 1))
    return values[lower] * (1 - weight) + values[upper] * weight


def _interp_quat(values, times, frame_times):
    lower = torch.searchsorted(frame_times, times, right=True).clamp(1, frame_times.numel() - 1) - 1
    upper = (lower + 1).clamp_max(frame_times.numel() - 1)
    q0, q1 = values[lower], values[upper]
    # 符号对齐后做归一化线性插值（单位四元数近似 slerp）。
    q1 = torch.where((q0 * q1).sum(dim=-1, keepdim=True) < 0, -q1, q1)
    t0, t1 = frame_times[lower], frame_times[upper]
    weight = ((times - t0) / torch.clamp_min(t1 - t0, 1e-9)).reshape((-1,) + (1,) * (values.dim() - 1))
    return quat_normalize(q0 * (1 - weight) + q1 * weight)


@dataclass
class MotionClip:
    """单条参考轨迹里判别所需的数据；张量形状 (T, ...)，已按 `joint_names` 排序。"""

    timestamps: torch.Tensor          # (T,)
    joint_pos: torch.Tensor           # (T,J)
    joint_vel: torch.Tensor           # (T,J)
    body_pos_w: torch.Tensor          # (T,B,3)
    body_quat_w: torch.Tensor         # (T,B,4)  wxyz
    body_lin_vel_w: torch.Tensor      # (T,B,3)
    body_ang_vel_w: torch.Tensor      # (T,B,3)
    body_names: list                  # 长度 B
    joint_names: list                 # 长度 J
    joint_axes: torch.Tensor          # (J,3)

    @property
    def duration(self):
        return float(self.timestamps[-1])

    def to(self, device):
        for name in ('timestamps', 'joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w',
                     'body_lin_vel_w', 'body_ang_vel_w', 'joint_axes'):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def base_index(self):
        if 'base' not in [str(n) for n in self.body_names]:
            raise ValueError('motion clip requires a base body')
        return [str(n) for n in self.body_names].index('base')

    def keybody_indices(self, keybody_names):
        names = [str(n) for n in self.body_names]
        missing = [str(n) for n in keybody_names if str(n) not in names]
        if missing:
            raise ValueError('motion clip misses key bodies: %s' % (missing,))
        return [names.index(str(n)) for n in keybody_names]


@dataclass
class _FrameData:
    root_pos: torch.Tensor
    root_quat: torch.Tensor
    root_vel: torch.Tensor
    root_ang_vel: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    key_pos: torch.Tensor


class ExpertDiscObservations:
    """从参考轨迹采专家判别输入（等价 MimicKit `fetch_disc_obs_demo`）。"""

    def __init__(self, clips, *, keybody_names, num_obs_steps, control_dt, duration_time=0.0, device='cpu',
                 global_obs=True, root_height_obs=True, dof_vel_obs=True):
        if not clips:
            raise ValueError('expert observations require at least one motion clip')
        if int(num_obs_steps) <= 0:
            raise ValueError('num_obs_steps must be positive')
        if not control_dt or control_dt <= 0:
            raise ValueError('control_dt must be positive')
        self.clips = [clip.to(device) for clip in clips]
        self.device = torch.device(device)
        self.num_obs_steps = int(num_obs_steps)
        self.control_dt = float(control_dt)
        self.duration_time = float(duration_time)
        self.stride_steps = history_stride_steps(self.num_obs_steps, self.control_dt,
                                                 self.duration_time)
        self.actual_duration_time = ((self.num_obs_steps - 1) * self.stride_steps
                                     * self.control_dt)
        self.global_obs = bool(global_obs)
        self.root_height_obs = bool(root_height_obs)
        self.dof_vel_obs = bool(dof_vel_obs)
        self.keybody_names = [str(n) for n in keybody_names]
        for clip in self.clips:
            clip.keybody_indices(self.keybody_names)

    def sample(self, n, *, generator=None):
        """均匀采 (clip, time) 并返回 (n, obs_dim) 判别输入。"""
        n = int(n)
        if n <= 0:
            raise ValueError('sample count must be positive')
        clip_ids = torch.randint(len(self.clips), (n,), device=self.device, generator=generator)
        obs = torch.empty((n, self.obs_dim), device=self.device)
        for clip_index in torch.unique(clip_ids).tolist():
            rows = (clip_ids == clip_index).nonzero().flatten()
            clip = self.clips[clip_index]
            times = torch.rand(rows.numel(), device=self.device, generator=generator) * clip.duration
            obs[rows] = self.disc_obs(clip, times)
        return obs

    @property
    def obs_dim(self):
        return self.frame_dim * self.num_obs_steps

    @property
    def frame_dim(self):
        clip = self.clips[0]
        return disc_obs_frame_dim(clip.joint_pos.shape[-1], len(self.keybody_names),
                                  global_obs=self.global_obs, root_height_obs=self.root_height_obs,
                                  dof_vel_obs=self.dof_vel_obs)

    def disc_obs(self, clip, times):
        """按当前帧时间 `times`(N,) 取过去 T 帧并组装判别输入 (N, T*frame_dim)。"""
        offsets = (-self.control_dt * self.stride_steps
                   * torch.arange(self.num_obs_steps, device=self.device))
        frame_times = torch.flip(offsets, dims=(0,)) + times.unsqueeze(-1)          # (N,T) 时间升序
        frame_times = frame_times.clamp(0.0, clip.duration)
        frames = self._frame_features(clip, frame_times.reshape(-1))
        shape = (times.numel(), self.num_obs_steps)
        ref_root_pos, ref_root_rot = reference_root(
            frames.root_pos.reshape(shape + (3,)), frames.root_quat.reshape(shape + (4,)),
            global_obs=self.global_obs)
        return compute_disc_obs(
            ref_root_pos=ref_root_pos,
            ref_root_rot=ref_root_rot,
            root_pos=frames.root_pos.reshape(shape + (3,)),
            root_rot=frames.root_quat.reshape(shape + (4,)),
            root_vel=frames.root_vel.reshape(shape + (3,)),
            root_ang_vel=frames.root_ang_vel.reshape(shape + (3,)),
            joint_rot=joint_rotations(frames.joint_pos, clip.joint_axes).reshape(shape + (-1, 4)),
            dof_vel=frames.joint_vel.reshape(shape + (-1,)),
            key_pos=frames.key_pos.reshape(shape + (len(self.keybody_names), 3)),
            global_obs=self.global_obs, root_height_obs=self.root_height_obs,
            dof_vel_obs=self.dof_vel_obs)

    def reference_frames(self, clip_index, times):
        """返回某个 clip 在 `times`(N,) 处的**单帧**特征所需的原始量（供 reset 时填充历史）。

        与 MimicKit `_reset_disc_hist` 一致：历史缓冲用参考轨迹的过去 T 帧填充。
        """
        clip = self.clips[int(clip_index)]
        return self.disc_obs(clip, times)

    def _frame_features(self, clip, times):
        # 单帧时刻 → 各原始量；root 取 base 连杆，key body 取脚端。
        base = clip.base_index()
        key_ids = clip.keybody_indices(self.keybody_names)
        frame_times = clip.timestamps
        return _FrameData(
            root_pos=_interp(clip.body_pos_w[:, base], times, frame_times),
            root_quat=_interp_quat(clip.body_quat_w[:, base], times, frame_times),
            root_vel=_interp(clip.body_lin_vel_w[:, base], times, frame_times),
            root_ang_vel=_interp(clip.body_ang_vel_w[:, base], times, frame_times),
            joint_pos=_interp(clip.joint_pos, times, frame_times),
            joint_vel=_interp(clip.joint_vel, times, frame_times),
            key_pos=_interp(clip.body_pos_w[:, key_ids], times, frame_times),
        )
