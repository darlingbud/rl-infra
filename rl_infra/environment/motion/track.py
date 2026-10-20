"""统一的轨迹处理：加载/解析、状态更新、采样、播放控制，一套实现两种模式。

当前职责和使用说明见 `docs/environment/README.md`。要点：

- **共享**：轨迹加载与校验（`MotionLibrary`）、循环/停顿/生成规格（`effective_loop`）、
  参考采样（唯一的 `MotionTrack.sample`：逐轨迹切片 + 与训练完全相同的插值/SLERP）、
  相位语义（`wrap_phase`：环绕 or 停在末帧）。
- **分模式**：只有"谁推进时间、谁消费结果"不同 ——
  训练用 `TrainingDriver`（批量张量时钟），可视化用 `PlaybackDriver`（单游标 +
  play/pause/step/seek/speed/hold/cycles），渲染由 `Renderer` 适配器接管。
- **扩展点**：`MotionSource`（新轨迹格式）、`Renderer`（新可视化方式）。
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import torch

from rl_infra.environment.motion.library import MotionLibrary, REFERENCE_KEYS
from rl_infra.environment.motion.playback import PlaybackClock
from rl_infra.environment.motion.transform import align_yaw_offset, apply_transform, identity_yaw_offset
from rl_infra.learning.observation.assembler import (clip_batches, merge_clip_batches, motion_end_mask,
                                          reference_times, sample_motion_state, wrap_phase)


class MotionSource(Protocol):
    """轨迹格式适配器：新格式实现它即可（产物仍须满足 validation 的字段/形状契约）。"""

    def load(self, path):
        """把 path 变成 `MotionInspection`。"""


class Renderer(Protocol):
    """可视化适配器：MuJoCo 窗口 / 离屏视频 / 网页帧序列 / 引擎内渲染各一个。"""

    def open(self, track, driver):
        ...

    def draw(self, state, hud):
        ...

    def close(self):
        ...


class BundleSource:
    """默认格式：`assets/motions/<name>/`（`motion.npz` + `motion_manifest.json`）。"""

    def load(self, path):
        from rl_infra.environment.motion.validation import inspect_motion
        return inspect_motion(path)


@dataclass
class ReferenceState:
    """一次采样的结果；首维永远是批次（单帧播放时 batch=1）。"""

    time: torch.Tensor          # (B,) 轨迹内时间（秒）
    clip_ids: torch.Tensor      # (B,) 所属轨迹
    frames: torch.Tensor        # (B,) 轨迹内帧号
    fields: dict = field(default_factory=dict)

    @property
    def batch(self):
        return int(self.time.shape[0])

    @property
    def positions(self):
        return self.fields['body_pos_w']

    @property
    def quaternions(self):
        return self.fields['body_quat_w']

    @property
    def joint_pos(self):
        return self.fields['joint_pos']

    @property
    def contact(self):
        return self.fields.get('contact_state')


class MotionTrack:
    """一条或多条轨迹的统一处理核心：规格、采样、帧定位、位姿变换。"""

    def __init__(self, library, *, device=None):
        self.library = library
        self.device = torch.device(device or 'cpu')
        self.sample_dt = float(library.clips[0].sample_dt)
        self.frame_counts = torch.as_tensor(library.layout(), device=self.device, dtype=torch.long)
        self.clip_starts = torch.as_tensor(library.clip_starts, device=self.device, dtype=torch.long)
        self.period_s = torch.as_tensor([clip.period_s for clip in library.clips],
                                        device=self.device, dtype=torch.float32)
        self.periodic = torch.as_tensor([clip.periodic for clip in library.clips],
                                        device=self.device, dtype=torch.bool)
        # 参考表由库统一给出：过去训练与预览各自拼一遍，容易在键集合/dtype 上分叉。
        self.reference = library.torch_arrays(self.device)

    # ---- 加载 / 解析 ----
    @classmethod
    def from_bundles(cls, paths, motion_config, *, device=None, source=None):
        """按 `motion.bundle`/`motion.bundles` 加载；`source` 可换成别的格式适配器。"""
        loader = source or BundleSource()
        if isinstance(paths, (str, Path)):
            paths = [paths]
        inspected = [(Path(path).name, loader.load(path)) for path in paths]
        return cls(MotionLibrary.from_motions(inspected, motion_config), device=device)

    @property
    def clips(self):
        return self.library.clips

    def fingerprint(self):
        """规格指纹（轨迹集合/帧数/是否闭合）：检查点与缓存据此判断是否同源。"""
        return {'clips': list(self.library.names), 'frames': self.library.layout(),
                'sample_dt': self.sample_dt, 'periodic': [self.periodic[i].item()
                                                          for i in range(len(self.clips))]}

    # ---- 帧定位 ----
    def locate(self, global_frames):
        """联合帧号 → (轨迹序号, 轨迹内帧号)。"""
        return self.library.locate(global_frames)

    # ---- 采样（唯一实现）----
    def sample(self, times, clip_ids=None, *, yaw=None, offset=None):
        """在"轨迹内时间"上采样参考状态；可选施加逐 env 的位姿变换。

        `times` 是轨迹内时间（环绕/停帧判定请先过 `wrap_phase`），长度即批次。
        """
        times = torch.as_tensor(times, device=self.device, dtype=torch.float32)
        if times.dim() == 0:
            times = times[None]
        if clip_ids is None:
            clip_ids = torch.zeros_like(times, dtype=torch.long)
        clip_ids = torch.as_tensor(clip_ids, device=self.device, dtype=torch.long)
        merge_into = {}
        for _, mask, clip_reference in clip_batches(self.reference, clip_ids,
                                                    self.clip_starts, self.library.layout()):
            merge_clip_batches(merge_into, mask,
                               sample_motion_state(clip_reference, times[mask], self.sample_dt))
        if yaw is not None or offset is not None:
            zeros_yaw, zeros_offset = identity_yaw_offset(times.shape[0], self.device)
            merge_into = apply_transform(
                merge_into,
                zeros_yaw if yaw is None else torch.as_tensor(yaw, device=self.device, dtype=torch.float32),
                zeros_offset if offset is None else torch.as_tensor(offset, device=self.device, dtype=torch.float32))
        frames = (times/self.sample_dt).floor().long().clamp(min=0)
        frames = torch.minimum(frames, self.frame_counts[clip_ids]-1)
        return ReferenceState(time=times, clip_ids=clip_ids, frames=frames, fields=merge_into)

    def align_to(self, clip_id, frame, target_pos, target_quat):
        """把某条轨迹的某个帧位姿对齐到目标 base 位姿，返回 `(yaw, offset)`。

        可视化/接续都用它：机器人不动，参考挪过去接上（见 `motions/transform.py`）。
        """
        row = self.clip_starts[int(clip_id)]+int(frame)
        source_pos = self.reference['body_pos_w'][row, self._base_index(clip_id)][None, :]
        source_quat = self.reference['body_quat_w'][row, self._base_index(clip_id)][None, :]
        return align_yaw_offset(source_pos, source_quat, target_pos, target_quat)

    def _base_index(self, clip_id):
        names = self.library.clips[int(clip_id)].arrays['body_names'].tolist()
        return names.index(self.library.clips[int(clip_id)].motion.manifest['base_body_name'])


class TrainingDriver:
    """训练模式：批量时钟 + 段末判定（真正的状态容器见迁移步骤 C）。"""

    def __init__(self, track, *, episode_length_s, step_dt=None):
        self.track = track
        self.episode_length_s = float(episode_length_s)
        self.step_dt = float(step_dt or track.sample_dt)

    def local_times(self, start_times, elapsed_steps, clip_ids, offsets=(0,)):
        """每条 env 的轨迹内时间（含 episode 视界 clamp 与逐轨迹环绕）。"""
        return reference_times(start_times, elapsed_steps, offsets, self.step_dt,
                               self.episode_length_s,
                               self.track.period_s[clip_ids][:, None],
                               periodic=self.track.periodic[clip_ids][:, None],
                               sample_dt=self.track.sample_dt)

    def global_frames(self, clip_ids, frames):
        return self.track.clip_starts[clip_ids]+frames

    def clip_end(self, frames, clip_ids, *, terminate_at_motion_end=False):
        """哪些 env 已经把参考播到本段末尾（闭合轨迹环绕、不会到末帧）。"""
        return motion_end_mask(frames, clip_ids, self.track.frame_counts, self.track.periodic,
                              terminate_at_motion_end=terminate_at_motion_end)

    def sample(self, start_times, elapsed_steps, clip_ids, *, yaw=None, offset=None):
        """当前时刻的参考状态（未来参考窗口由观测装配单独取，见迁移步骤 C）。"""
        times = self.local_times(start_times, elapsed_steps, clip_ids)[:, 0]
        return self.track.sample(times, clip_ids, yaw=yaw, offset=offset)


class PlaybackDriver:
    """可视化模式：单游标控制（play/pause/step/seek/speed/hold/cycles）。

    时间推进与循环计数复用 `PlaybackClock`；"环绕还是停在末帧"复用 `wrap_phase` ——
    与训练同一实现，因此预览不会自成一套语义。
    """

    def __init__(self, track, *, clip=0, speed=1.0, hold=0.0, loop=None):
        self.track = track
        self.clip = int(clip)
        clip_spec = track.clips[self.clip]
        self.loop = clip_spec.periodic if loop is None else bool(loop)
        # 训练侧把停顿段已经编进参考数组（period_s 含 dwell），所以默认不再额外停；
        # 需要"每圈停一下"的观感时用 hold 显式加（纯显示参数，不影响采样数值）。
        self.motion_duration = (clip_spec.period_s if self.loop
                                else clip_spec.frame_count*track.sample_dt)
        self.clock = PlaybackClock(self.motion_duration+max(float(hold), 0.), speed=speed,
                                   hold=max(float(hold), 0.))
        self._yaw, self._offset = identity_yaw_offset(1, track.device)

    # ---- 控制 ----
    def play(self):
        self.clock.paused = False

    def pause(self):
        self.clock.paused = True

    def toggle(self):
        self.clock.paused = not self.clock.paused

    @property
    def paused(self):
        return self.clock.paused

    def set_speed(self, value):
        self.clock.set_speed(value)

    def seek(self, seconds):
        """跳转（轨迹内秒数；越界按轨迹语义处理：闭合环绕、一次性停在末帧）。"""
        self.clock.position = min(max(float(seconds), 0.), self.motion_duration)
        self.clock.held = 0.

    def step(self, frames=1):
        self.advance(abs(int(frames))*self.track.sample_dt)

    def advance(self, elapsed):
        self.clock.advance(elapsed)

    # ---- 输出 ----
    def local_time(self):
        position = min(self.clock.position, self.motion_duration)
        return wrap_phase(torch.tensor([position], device=self.track.device),
                          self.motion_duration, periodic=self.loop,
                          sample_dt=self.track.sample_dt)

    def state(self):
        clip_ids = torch.tensor([self.clip], device=self.track.device)
        return self.track.sample(self.local_time(), clip_ids, yaw=self._yaw, offset=self._offset)

    @property
    def hud(self):
        """渲染器直接画这些，不自己算时间。"""
        return {'t': self.clock.position, 'duration': self.motion_duration,
                'cycles': self.clock.cycles, 'holding': self.clock.holding,
                'speed': self.clock.speed, 'paused': self.clock.paused, 'loop': self.loop}

    @property
    def finished(self):
        return bool(self.clock.position >= self.motion_duration)


def render(driver, renderer, *, seconds=None, fps=50.0, max_frames=100000):
    """把播放驱动器喂给渲染器：按 `1/fps` 步进，逐帧 `draw(state, hud)`。

    `seconds` 给定时只渲染这一段（离线导出）；否则一直播到 `finished`。
    循环轨迹永远不会 `finished`，所以窗口/长播要有 `max_frames` 兜底（渲染器也可自
    己在 `draw` 里请求停止 —— 例如用户关窗）。
    """
    renderer.open(driver.track, driver)
    step = 1.0/fps
    # 给的秒数换算成帧数是"确定"的：用浮点比较 `played+step >= seconds` 会因 0.18+0.02
    # 这类误差多画一帧。
    target = None if seconds is None else max(1, int(round(seconds*fps)))
    frames = 0
    try:
        while True:
            renderer.draw(driver.state(), driver.hud)
            frames += 1
            if target is not None and frames >= target:
                break
            if target is None and driver.finished:
                break
            if frames >= max_frames:
                break
            driver.advance(step)
    finally:
        renderer.close()


__all__ = ['BundleSource', 'MotionSource', 'MotionTrack', 'PlaybackDriver', 'ReferenceState',
           'Renderer', 'TrainingDriver', 'render']
