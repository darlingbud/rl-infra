"""判别输入的在线采集：逐帧历史环形缓冲 + rollout 累计。

对应 MimicKit：
- `envs/amp_env.py::_build_disc_obs_buffers` / `_update_disc_hist` / `_reset_disc_hist` → `DiscObsHistory`
- `envs/amp_env.py::_update_disc_obs`（每步产出 `disc_obs`，供实验缓冲记录）→ `RolloutDiscObservations`

设计：本模块只做张量运算，环境侧只把原始量喂进来（root 位姿/速度、关节角/角速度、key body 位置），
因此可脱离 Isaac Lab 单测；特征组装复用 `rl_infra/learning/amp/features.py`（四元数约定 wxyz）。

历史语义（与 MimicKit 一致）：
- 每环境独立的时间线；`push` 写入当前帧，环形覆盖最旧帧；
- `fill` 在 reset 时用参考轨迹的连续历史覆盖该环境缓冲（`_reset_disc_hist`）；
- `observations` 按 `duration_time` 派生的跳帧间隔抽取 T 帧，按旧→新展开成
  `(B, T*F)` 判别输入。
"""
import torch

from rl_infra.learning.amp.features import compute_disc_obs, joint_rotations, reference_root
from rl_infra.learning.amp.history import history_buffer_steps, history_stride_steps

_FIELD_SHAPES = {'root_pos': (3,), 'root_quat': (4,), 'root_vel': (3,), 'root_ang_vel': (3,),
                 'joint_pos': None, 'joint_vel': None, 'key_pos': None}
FIELDS = tuple(_FIELD_SHAPES)


class DiscObsHistory:
    def __init__(self, num_envs, num_obs_steps, *, num_joints, num_key_bodies, joint_axes,
                 control_dt=1.0, duration_time=0.0,
                 device='cpu', dtype=torch.float32, global_obs=True, root_height_obs=True,
                 dof_vel_obs=True):
        if num_obs_steps <= 0:
            raise ValueError('num_obs_steps must be positive')
        self.num_envs = int(num_envs)
        self.num_obs_steps = int(num_obs_steps)
        self.control_dt = float(control_dt)
        self.duration_time = float(duration_time)
        self.stride_steps = history_stride_steps(self.num_obs_steps, self.control_dt,
                                                 self.duration_time)
        self.history_steps = history_buffer_steps(self.num_obs_steps, self.stride_steps)
        self.actual_duration_time = ((self.num_obs_steps - 1) * self.stride_steps
                                     * self.control_dt)
        self.device = torch.device(device)
        self.global_obs = bool(global_obs)
        self.root_height_obs = bool(root_height_obs)
        self.dof_vel_obs = bool(dof_vel_obs)
        self.joint_axes = joint_axes.to(self.device, dtype)
        shapes = {'root_pos': (3,), 'root_quat': (4,), 'root_vel': (3,), 'root_ang_vel': (3,),
                  'joint_pos': (int(num_joints),), 'joint_vel': (int(num_joints),),
                  'key_pos': (int(num_key_bodies), 3)}
        self.buffers = {name: torch.zeros(self.history_steps, self.num_envs, *shape,
                                          device=self.device, dtype=dtype)
                        for name, shape in shapes.items()}
        self.head = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # 每个环境已写入的连续帧数：写满 history_steps 或经 fill 后历史才完整。
        self.counts = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    @property
    def filled(self):
        return self.counts >= self.history_steps

    def push(self, **frames):
        """写入一帧（所有环境），形状 (B, ...)。"""
        self._scatter(everything=True, **frames)
        self.head = (self.head + 1) % self.history_steps
        self.counts += 1
        return self

    def fill(self, env_ids, **frames):
        """用连续参考帧覆盖历史，形状 (history_steps, n, ...)。"""
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if env_ids.numel() == 0:
            return self
        for name in FIELDS:
            value = frames[name]
            if value.shape[0] != self.history_steps or value.shape[1] != env_ids.numel():
                raise ValueError('fill expects (%d, %d, ...) for %s' % (self.history_steps, env_ids.numel(), name))
            self.buffers[name][:, env_ids] = value.to(self.device, self.buffers[name].dtype)
        self.head[env_ids] = 0
        self.counts[env_ids] = self.history_steps
        return self

    def observations(self):
        """按各环境自己的时间顺序（旧→新）组装 `(B, T*F)`。"""
        if not bool(self.filled.all()):
            raise ValueError('disc observation history is not filled yet')
        env_ids = torch.arange(self.num_envs, device=self.device)
        sample_positions = torch.arange(self.num_obs_steps, device=self.device) * self.stride_steps
        index = (self.head[:, None] + sample_positions[None, :]) % self.history_steps
        frames = {name: buf[index, env_ids[:, None]] for name, buf in self.buffers.items()}
        ref_pos, ref_rot = reference_root(frames['root_pos'], frames['root_quat'], global_obs=self.global_obs)
        return compute_disc_obs(
            ref_root_pos=ref_pos, ref_root_rot=ref_rot,
            root_pos=frames['root_pos'], root_rot=frames['root_quat'],
            root_vel=frames['root_vel'], root_ang_vel=frames['root_ang_vel'],
            joint_rot=joint_rotations(frames['joint_pos'], self.joint_axes),
            dof_vel=frames['joint_vel'], key_pos=frames['key_pos'],
            global_obs=self.global_obs, root_height_obs=self.root_height_obs, dof_vel_obs=self.dof_vel_obs)

    def _scatter(self, *, everything, **frames):
        env_ids = torch.arange(self.num_envs, device=self.device)
        for name in FIELDS:
            value = frames[name].to(self.device, self.buffers[name].dtype)
            self.buffers[name][self.head, env_ids] = value


class RolloutDiscObservations:
    """rollout 期间的逐帧判别输入累计（MimicKit 实验缓冲里的 `disc_obs` 字段）。"""

    def __init__(self):
        self._frames = []

    def __len__(self):
        return len(self._frames)

    def push(self, obs):
        self._frames.append(obs.detach())
        return self

    def take(self, *, expected_steps=None):
        """返回 `(steps, B, F)` 并清空；步数不符合预期时报错（rollout 与缓冲错位要早暴露）。"""
        if not self._frames:
            raise ValueError('no disc observations were recorded')
        if expected_steps is not None and len(self._frames) != int(expected_steps):
            raise ValueError('expected %d disc observation steps, got %d' % (expected_steps, len(self._frames)))
        stacked = torch.stack(self._frames, dim=0)
        self.clear()
        return stacked

    def clear(self):
        self._frames = []
        return self
