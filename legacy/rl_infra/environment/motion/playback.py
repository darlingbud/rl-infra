"""Wall-clock playback state and interpolation, independent of a simulator/viewer."""
from dataclasses import dataclass
import math

import numpy as np

from rl_infra.environment.motion.loop import cycle_delta


@dataclass
class PlaybackClock:
    duration: float
    speed: float = 1.0
    hold: float = 1.0
    paused: bool = False
    position: float = 0.0
    held: float = 0.0
    cycles: int = 0

    def __post_init__(self):
        if not math.isfinite(self.duration) or self.duration <= 0:
            raise ValueError('Playback requires a positive trajectory duration')
        if not math.isfinite(self.hold) or self.hold < 0:
            raise ValueError('Hold must be finite and nonnegative')
        self.set_speed(self.speed)

    def set_speed(self, value):
        if not math.isfinite(value) or not 0.1 <= value <= 4.0:
            raise ValueError('Playback speed must be between 0.1 and 4.0')
        self.speed = float(value)

    @property
    def holding(self):
        return self.position >= self.duration

    def restart(self):
        self.position = self.held = 0.0
        self.cycles = 0

    def advance(self, elapsed):
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('Elapsed time must be finite and nonnegative')
        if self.paused:
            return
        while elapsed > 0:
            if not self.holding:
                remaining = (self.duration - self.position) / self.speed
                if elapsed < remaining:
                    self.position += elapsed * self.speed
                    return
                elapsed -= remaining
                self.position = self.duration
            remaining = self.hold - self.held
            if elapsed < remaining:
                self.held += elapsed
                return
            elapsed -= remaining
            self.position = self.held = 0.0
            self.cycles += 1
            # Skip whole cycles after a delayed update without an unbounded loop.
            cycle_seconds = self.duration / self.speed + self.hold
            whole = int(elapsed / cycle_seconds)
            self.cycles += whole
            elapsed -= whole * cycle_seconds


def slerp(a, b, fraction):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    dot = np.clip(dot, -1, 1)
    if dot > 0.9995:
        result = a + fraction * (b - a)
        return result / np.linalg.norm(result)
    angle = np.arccos(dot)
    return (np.sin((1-fraction)*angle)*a + np.sin(fraction*angle)*b) / np.sin(angle)


class ReferenceSampler:
    def __init__(self, motion, joint_names, stationary_s=0.0, *, cycle_transform=False):
        a = motion.arrays
        timestamps = a['timestamps'] - a['timestamps'][0]
        declared_loop=motion.manifest.get('loop',{})
        self.periodic=declared_loop.get('mode') == 'repeat'
        self.motion_duration = (float(declared_loop['period_s']) if self.periodic
                                else float(timestamps[-1]))
        fps=float(a['fps']) if 'fps' in a else 1/float(np.diff(timestamps).min())
        self.stationary_frames=int(round(float(stationary_s)*fps))
        if stationary_s < 0 or not np.isclose(self.stationary_frames/fps,float(stationary_s),atol=1e-9,rtol=0):
            raise ValueError(f'motion.loop_stationary_s must be nonnegative and align with the {fps:g} Hz reference grid')
        self.duration = self.motion_duration+self.stationary_frames/fps
        names = a['joint_names'].tolist()
        if len(names) != len(joint_names) or set(names) != set(joint_names):
            raise ValueError('Motion/model joint names differ')
        joints = a['joint_pos'][:, [names.index(n) for n in joint_names]]
        if motion.manifest['profile'] == 'source':
            positions, quaternions = a['base_pos_w'], a['base_quat_w']
        else:
            base = a['body_names'].tolist().index(motion.manifest['base_body_name'])
            positions, quaternions = a['body_pos_w'][:, base], a['body_quat_w'][:, base]
        first, last = quaternions[0].astype(float), quaternions[-1].astype(float)
        first /= np.linalg.norm(first); last /= np.linalg.norm(last)
        orientation_error = 2*np.arccos(np.clip(abs(float(np.dot(first, last))), 0, 1))
        inferred_duplicate = bool(
            len(timestamps) >= 3
            and np.max(np.abs(joints[-1]-joints[0])) <= .01
            and np.linalg.norm(positions[-1]-positions[0]) <= .005
            and orientation_error <= .01)
        self.skipped_duplicate_endpoint = (bool(declared_loop.get('source_endpoint_included',False))
            if declared_loop.get('mode') == 'repeat' else inferred_duplicate)
        self.closes_to_first=self.periodic or self.skipped_duplicate_endpoint
        count = len(timestamps)-1 if self.skipped_duplicate_endpoint else len(timestamps)
        self.timestamps = timestamps[:count]
        self.joints = joints[:count]
        self.positions = positions[:count]
        self.quaternions = quaternions[:count]
        # 每圈位姿变换（可选）：把"带转向/位移"的一次性片段变成可连续重复播放的循环。
        # 开启后它按闭合轨迹处理：末尾从末帧插值回首帧，下一圈整体叠加上一圈的累计增量
        # （例如原地踏步左转 30°：下一圈从 +30° 接着转到 +60°）。变换本身由调用方按
        # `clock.cycles` 施加（见 apply_cycle_delta），因为它依赖"第几圈"。
        self.cycle = None
        if cycle_transform and not self.periodic and not self.skipped_duplicate_endpoint:
            delta = cycle_delta(motion)
            if abs(delta['yaw_rad']) > 1e-9 or max(abs(v) for v in delta['translation_w'][:2]) > 1e-9:
                self.cycle = delta
                # 整段（含末帧后的一个采样间隔）都播出来；那最后一拍**停住末帧**，
                # 等下一圈整体叠加上增量再继续（见 sample()）。
                self.motion_duration = len(timestamps)*(1.0/fps)
                self.duration = self.motion_duration+self.stationary_frames/fps

    def sample(self, seconds):
        seconds = float(np.clip(seconds, 0, self.duration))
        if self.cycle is not None and seconds >= self.timestamps[-1] and not self.stationary_frames:
            # 派生增量循环：最后一拍停在末帧，下一圈开头由调用方叠加上累计增量接上。
            # 增量的定义（首尾 base 位姿差）保证 delta(首帧)==末帧，所以这一步是连续的。
            return self.positions[-1], self.quaternions[-1], self.joints[-1]
        if seconds >= self.motion_duration and self.stationary_frames:
            index=0 if self.closes_to_first else -1
            return self.positions[index],self.quaternions[index],self.joints[index]
        if self.closes_to_first and seconds >= self.motion_duration:
            return self.positions[0], self.quaternions[0], self.joints[0]
        if self.closes_to_first and seconds > self.timestamps[-1]:
            fraction = (seconds-self.timestamps[-1]) / (self.motion_duration-self.timestamps[-1])
            blend = lambda array: array[-1]*(1-fraction) + array[0]*fraction
            return blend(self.positions), slerp(self.quaternions[-1], self.quaternions[0], fraction), blend(self.joints)
        left = max(0, min(int(np.searchsorted(self.timestamps, seconds, side='right'))-1,
                          len(self.timestamps)-2))
        right = left + 1
        fraction = (seconds-self.timestamps[left]) / (self.timestamps[right]-self.timestamps[left])
        blend = lambda array: array[left]*(1-fraction) + array[right]*fraction
        return blend(self.positions), slerp(self.quaternions[left], self.quaternions[right], fraction), blend(self.joints)
