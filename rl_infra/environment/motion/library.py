"""多条轨迹的联合参考库（对齐 MimicKit 的 motion library）。

一个库 = N 个 training bundle。每条轨迹保留自己的帧数与循环模式（不做跨轨迹拼接、
重采样），库在此之上给出一个**联合帧空间**：

    第 i 条轨迹占 [clip_starts[i], clip_starts[i] + frame_counts[i])

RSI 的分桶建立在这个联合空间上、并按轨迹边界切开（见 `motions/sampling.py`），于是
"帧 ↔ 桶"仍是双射：抽到一个帧号就同时确定了轨迹与轨迹内帧号，episode 内锁定该轨迹。
这与 MimicKit 的 `sample_motions`（加权挑一条）+ `motion_id` 锁定是同一语义，区别只是
采样权重由自适应难度而不是静态配置决定。
"""
from pathlib import Path

import numpy as np

from rl_infra.environment.motion.loop import effective_loop, runtime_reference_arrays
from rl_infra.environment.motion.validation import inspect_motion

# 运行时参考表的键：训练/回放/可视化都从这张表取数（逐轨迹拼接后按帧号索引）。
REFERENCE_KEYS = ('joint_pos', 'joint_vel', 'body_pos_w', 'body_quat_w',
                  'body_lin_vel_w', 'body_ang_vel_w', 'contact_state')


def _unique_identities(identities):
    """重复的 motion_id@revision 补 #n；顺序由配置里的轨迹顺序决定，因此是确定的。"""
    seen, result = {}, []
    for identity in identities:
        count = seen.get(identity, 0)
        seen[identity] = count+1
        result.append(identity if count == 0 else f'{identity}#{count+1}')
    return result


class MotionClip:
    """一条轨迹的运行时布局：参考数组 + 播放语义（帧数/fps/周期/是否闭合）。"""
    __slots__ = ('name', 'identity', 'motion', 'loop', 'arrays', 'frame_count', 'fps',
                 'sample_dt', 'period_s', 'periodic', 'stationary_frames', 'contract')

    def __init__(self, name, motion, loop, arrays):
        from rl_infra.environment.motion.contract import TrajectoryContract
        self.contract = TrajectoryContract(float(arrays['fps']),tuple(arrays['joint_names']),
                                          tuple(arrays['body_names']),motion.manifest['base_body_name'])
        self.name = name
        self.motion = motion
        self.loop = loop
        self.arrays = arrays
        self.frame_count = int(loop['end_frame_exclusive'])
        self.fps = float(arrays['fps'])
        self.sample_dt = 1.0/self.fps
        self.period_s = float(loop['period_s'])
        self.periodic = loop['mode'] == 'repeat'
        self.stationary_frames = int(loop.get('stationary_frames', 0))
        self.identity = f"{motion.manifest['motion_id']}@{motion.manifest['revision']}"


class MotionLibrary:
    """N 条轨迹 + 联合帧空间索引；被 RSI 采样、环境播放与契约哈希共用。"""

    def __init__(self, clips, weights=None):
        if not clips:
            raise ValueError('motion library requires at least one clip')
        self.clips = list(clips)
        self.names = [clip.name for clip in self.clips]
        self.frame_counts = np.array([clip.frame_count for clip in self.clips], dtype=np.int64)
        self.clip_starts = np.concatenate(([0], np.cumsum(self.frame_counts)[:-1])).astype(np.int64)
        self.frame_count = int(self.frame_counts.sum())
        self.weights = self._normalized(weights)
        # 契约里的轨迹身份：motion_id@revision（重复时补 #n），不含任何本地路径。
        self.identities = _unique_identities([clip.identity for clip in self.clips])
        self._verify_consistency()

    def _normalized(self, weights):
        if weights is None:
            weights = np.ones(len(self.clips), dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != self.frame_counts.shape:
            raise ValueError('motion library weights must match the clip count')
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError('motion library weights must be positive and finite')
        return weights/weights.sum()

    def _verify_consistency(self):
        """逐条轨迹从各自的 bundle 解析，必须共用同一套关节/刚体与接口约定。

        fps 也要一致：训练侧只有一个参考采样步长（`check_training_rate` 已要求 50 Hz），
        不同 fps 的轨迹应先统一到训练网格（`tools/` 里做），而不是在库里悄悄混用。
        """
        first = self.clips[0]
        joint_names = list(first.arrays['joint_names'])
        body_names = list(first.arrays['body_names'])
        for clip in self.clips[1:]:
            for label, left, right in (
                    ('joint_names', joint_names, list(clip.arrays['joint_names'])),
                    ('body_names', body_names, list(clip.arrays['body_names']))):
                if left != right:
                    raise ValueError(f'clips disagree on {label}: {first.name} vs {clip.name}')
            if not np.isclose(clip.fps, first.fps, rtol=0, atol=1e-9):
                raise ValueError(f'clips disagree on fps: {first.name} {first.fps:g} vs '
                                 f'{clip.name} {clip.fps:g}')
            if clip.motion.manifest['robot_interface_id'] != first.motion.manifest['robot_interface_id']:
                raise ValueError(f'clips disagree on robot interface: {first.name} vs {clip.name}')
            if clip.motion.manifest['profile'] != first.motion.manifest['profile']:
                raise ValueError(f'clips disagree on profile: {first.name} vs {clip.name}')

    # ---- 构造 ----
    @classmethod
    def from_bundles(cls, paths, motion_config, *, weights=None):
        """按 `motion.bundle`（单条或多条）加载：每条各自解析循环、各自取运行时数组。"""
        if isinstance(paths, (str, Path)):
            paths = [paths]
        return cls.from_motions([(Path(path).name, inspect_motion(path)) for path in paths],
                                motion_config, weights=weights)

    @classmethod
    def from_motions(cls, named_motions, motion_config, *, weights=None):
        """从已经 inspection 过的轨迹建库。

        调用方可以先把每条轨迹单独过一遍门槛检查（例如 50 Hz），再交给库做跨轨迹一致性
        校验 —— 这样"单条轨迹的毛病"仍然先于"轨迹之间的一致性"报出来。
        """
        clips = []
        for name, motion in named_motions:
            loop = effective_loop(motion, motion_config.loop_mode, motion_config.loop_stationary_s,
                                  motion_config=motion_config)
            arrays = runtime_reference_arrays(motion, loop)
            if motion.manifest['robot_interface_id'] == 'go2-12dof-v1':
                from rl_infra.environment.robot.definitions import GO2_JOINT_NAMES
                from rl_infra.environment.motion.contract import reorder_joints
                arrays = reorder_joints(arrays,GO2_JOINT_NAMES)
            clips.append(MotionClip(name, motion, loop, arrays))
        return cls(clips, weights=weights)

    # ---- 联合帧空间 ----
    def layout(self):
        """每条轨迹的帧数（RSI 分桶的输入）。"""
        return [int(count) for count in self.frame_counts]

    def locate(self, frames):
        """联合帧号 → (轨迹序号, 轨迹内帧号)，返回与输入同设备的 torch 张量。"""
        import torch
        starts = torch.as_tensor(self.clip_starts, device=frames.device)
        ends = torch.as_tensor(np.cumsum(self.frame_counts), device=frames.device)
        clip_ids = torch.searchsorted(ends, frames, right=True)
        return clip_ids, frames-starts[clip_ids]

    def torch_arrays(self, device, dtype=None):
        """参考表（逐轨迹首尾拼接）转成张量，供采样按帧号索引。

        训练、可视化共用这一份：过去调用方各自拼一遍，容易在"包含哪些键/什么 dtype"
        上分叉。键集合见 `REFERENCE_KEYS`。
        """
        import torch
        dtype = dtype or torch.float32
        return {key: torch.cat([torch.tensor(np.array(clip.arrays[key]), device=device, dtype=dtype)
                                for clip in self.clips], dim=0)
                for key in REFERENCE_KEYS}

    def metadata(self, device):
        """环境侧需要的逐轨迹常量（张量版，避免在步进里做 python 循环）。"""
        import torch
        return {
            'frame_counts': torch.as_tensor(self.frame_counts, device=device, dtype=torch.long),
            'clip_starts': torch.as_tensor(self.clip_starts, device=device, dtype=torch.long),
            'period_s': torch.as_tensor([clip.period_s for clip in self.clips], device=device,
                                        dtype=torch.float32),
            'sample_dt': torch.as_tensor([clip.sample_dt for clip in self.clips], device=device,
                                         dtype=torch.float32),
            'periodic': torch.as_tensor([clip.periodic for clip in self.clips], device=device,
                                        dtype=torch.bool),
        }

    # ---- 与单轨迹接口兼容的视图 ----
    # 这几项原本挂在单个 MotionInspection 上（环境/校验/契约都在用）。轨迹之间已校验
    # 共用同一套关节/刚体/fps，所以"库级"的取值就是第一条轨迹的值。
    @property
    def arrays(self):
        return self.clips[0].arrays

    @property
    def manifest(self):
        return self.clips[0].motion.manifest

    # ---- 契约 ----
    @property
    def hashes(self):
        """契约用的轨迹哈希；单条轨迹时保持旧的扁平形状（键=文件名）。

        多条轨迹时键为轨迹身份（motion_id@revision），其集合与内容一起参与契约摘要，
        因此增删轨迹或换一版轨迹都会改变契约。
        """
        if len(self.clips) == 1:
            return dict(self.clips[0].motion.hashes)
        return {identity: dict(clip.motion.hashes)
                for identity, clip in zip(self.identities, self.clips)}

    def summary(self):
        """给日志/描述用的简短清单。"""
        return ', '.join(f'{clip.name}({clip.frame_count}帧{"/闭合" if clip.periodic else ""})'
                         for clip in self.clips)
