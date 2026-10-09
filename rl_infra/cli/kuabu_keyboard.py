"""键盘触发的「左右胯部」分段播放器（面向 unitree_rl_lab / boss_model 导出的策略包）。

与 `onnxreal` 的关系：实机通路（预检、脱 sport mode、站立插值、阻尼收尾、日志）
完全复用 `OnnxReal`；不同的只有两件事 —— **观测契约** 与 **执行由按键驱动**。

观测契约（从包内 `params/deploy.yaml` + 训练 diff 还原，共 165 维）：

    motion_command(24)      参考关节角(12) ⊕ 参考关节速度(12)
    motion_anchor_ori_b(6)  参考 anchor 姿态相对机体的旋转矩阵前两列（6D）
    base_ang_vel(3)         机身角速度（机体系）
    joint_pos_rel(12)       q − default_joint_pos
    joint_vel_rel(12)       dq
    last_action(12)         上一步策略原始输出
    motion_lookahead(96)    未来 8 帧参考关节角（对齐相位 +1..+8）

动作：`target(policy 序) = 参考关节角 + scale × 策略输出`（残差，scale 见 deploy.yaml）。
下发：`LowCmd` 第 i 个电机槽位承载 policy 关节 `joint_ids_map[i]`。

行为：
    · 启动后策略持续运行，参考冻结在站姿帧（默认帧 131 —— 该轨迹唯一"位置在站姿且
      参考速度为零"的帧），8 帧前瞻被截断在同一帧，因此策略看到的是静止站立。
    · 按 a → 播放左胯段（默认帧 0..65），播完自动回站姿。
    · 按 d → 播放右胯段（默认帧 65..131），播完自动回站姿。
    · 按 s 或空格 → 立即中止当前段并回站姿；按 q → 退出（阻尼下降）。

安全：与 `onnxreal` 一致 —— 只有 `--execute` 加终端输入 MOVE 才会下发 LowCmd；
      `--dry-run` 只做离线自检，不初始化 DDS、不构造控制器。
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import sys
import termios
import threading
import time
import tty

import numpy as np

import rl_infra.cli.onnx_real as onnx_real
from rl_infra.backends.unitree.joints import JOINT_HI_SDK, JOINT_LO_SDK
from rl_infra.cli.onnx_real import OnnxReal
from rl_infra.cli.sdk_validate import (SDK_NAMES, STAND_PD, joint_maps, package_path,
                                       residual_ramp)

# policy 侧关节顺序（type-major）。由包内 env.yaml 的 body_names、joint_ids_map、
# 以及旧部署树的 POLICY_JOINT_NAMES 三方交叉核对。
BOSS_JOINT_NAMES = ('FL_hip_joint', 'FR_hip_joint', 'RL_hip_joint', 'RR_hip_joint',
                    'FL_thigh_joint', 'FR_thigh_joint', 'RL_thigh_joint', 'RR_thigh_joint',
                    'FL_calf_joint', 'FR_calf_joint', 'RL_calf_joint', 'RR_calf_joint')
OBS_TERMS = (('motion_command', 24), ('motion_anchor_ori_b', 6), ('base_ang_vel', 3),
             ('joint_pos_rel', 12), ('joint_vel_rel', 12), ('last_action', 12),
             ('motion_lookahead', 96))
OBS_DIM = sum(width for _, width in OBS_TERMS)
LOOKAHEAD = 8


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def parse_auto_keys(spec):
    """把 `'a@1,d@3.5,q@6'`（或 `'1:a,3.5:d'`）解析成 [(秒, 按键), …]。"""
    script = []
    for item in str(spec or '').split(','):
        item = item.strip()
        if not item:
            continue
        if '@' in item:
            key, _, when = item.partition('@')
        elif ':' in item:
            when, _, key = item.partition(':')
        else:
            raise SystemExit('--auto-keys 条目应为 key@秒 或 秒:key，收到 %r' % item)
        try:
            script.append((float(when), key.strip()))
        except ValueError as exc:
            raise SystemExit('--auto-keys 的时间无法解析：%r（%s）' % (item, exc))
    return sorted(script)


def _scalar(text, key):
    """取 `key: 0.02` 形式（单值）的字段。"""
    match = re.search(r'(?m)^[ \t]*%s:[ \t]*([^\s\[\{]+)' % re.escape(key), text)
    if match is None:
        raise SystemExit('deploy.yaml 缺少字段 %s' % key)
    try:
        return float(match.group(1))
    except ValueError as exc:
        raise SystemExit('deploy.yaml 的 %s 不是数值: %s' % (key, exc))


def _flow_numbers(text, key, *, section=None):
    """从 deploy.yaml 文本里取 `key: [数值, …]`（可跨行）；section 限定其所在顶层块。"""
    scope = text
    if section is not None:
        header = re.search(r'(?m)^%s:[ \t]*$' % re.escape(section), text)
        if header is None:
            raise SystemExit('deploy.yaml 缺少顶层块 %s:' % section)
        rest = text[header.end():]
        following = re.search(r'(?m)^\S', rest)
        scope = rest[:following.start()] if following else rest
    match = re.search(r'(?m)^[ \t]*%s:[ \t]*\[(.*?)\]' % re.escape(key), scope, re.S)
    if match is None:
        raise SystemExit('deploy.yaml 缺少字段 %s' % key)
    body = match.group(1).replace('\n', ' ')
    values = [float(item) for item in body.split(',') if item.strip()]
    if not values:
        raise SystemExit('deploy.yaml 的 %s 解析为空' % key)
    return values


# --------------------------------------------------------------------------- 四元数（wxyz）
def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw], float)


def qconj(q):
    return np.asarray(q, float)*np.array([1., -1., -1., -1.])


def qmatrix(q):
    w, x, y, z = np.asarray(q, float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def yaw_quaternion(q):
    w, x, y, z = np.asarray(q, float)/np.linalg.norm(q)
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return np.array([math.cos(0.5*yaw), 0., 0., math.sin(0.5*yaw)])


def slerp(a, b, t):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        return (a+(b-a)*t)/np.linalg.norm(a+(b-a)*t)
    angle = np.arccos(np.clip(dot, -1, 1))
    return (np.sin((1-t)*angle)*a+np.sin(t*angle)*b)/np.sin(angle)


# --------------------------------------------------------------------------- 包加载
class BossPackage:
    """unitree_rl_lab 部署包：exported/policy.onnx + params/deploy.yaml + 19 列参考 CSV。"""

    def __init__(self, folder, motion_csv=None):
        self.folder = Path(folder).expanduser().resolve()
        params = self.folder/'params'
        self.policy_path = self.folder/'exported'/'policy.onnx'
        deploy_yaml = params/'deploy.yaml'
        for required in (self.policy_path, deploy_yaml):
            if not required.is_file():
                raise SystemExit('包内缺文件: '+str(required))
        self.deploy = self._yaml(deploy_yaml)
        if motion_csv:
            self.motion_csv = Path(motion_csv).expanduser().resolve()
        else:
            found = sorted(params.glob('*deploy_50hz.csv'))
            if not found:
                raise SystemExit('包内找不到 params/*_deploy_50hz.csv，请用 --motion-csv 指定')
            self.motion_csv = found[0]
        # 关节映射交叉校验：boss 的 joint_ids_map 必须等于 policy→SDK 的推导值。
        self.joint_ids_map = [int(v) for v in self.deploy['joint_ids_map']]
        derived = [SDK_NAMES.index(name) for name in BOSS_JOINT_NAMES]
        if self.joint_ids_map != derived:
            raise SystemExit('joint_ids_map 与 POLICY/SDK 关节序推导不一致：%s vs %s'
                             % (self.joint_ids_map, derived))
        # 19 列 CSV：root xyz(3) + quat xyzw(4) + 12 关节角（policy 序、type-major）
        rows = np.asarray([[float(v) for v in row]
                           for row in csv.reader(self.motion_csv.open())], float)
        if rows.shape[1] != 19:
            raise SystemExit('参考 CSV 必须是 19 列，实际 %d' % rows.shape[1])
        scale = self.deploy['actions']['JointPositionAction']['scale']
        if isinstance(scale, dict):
            # 兼容按关节类型书写（如 {'*_hip_joint': 0.2, '*_thigh_joint': 0.2, '*_calf_joint': 0.4}）
            resolved = []
            for name in BOSS_JOINT_NAMES:
                match = [float(value) for suffix, value in scale.items()
                         if name.endswith(str(suffix).split('*')[-1])]
                if not match:
                    raise SystemExit('deploy.yaml 的 scale 没有匹配 %s 的条目' % name)
                resolved.append(match[0])
            scale = resolved
        self.scale = np.asarray(scale, float)
        if self.scale.shape != (12,):
            raise SystemExit('deploy.yaml 的 action scale 解析后应为 12 维，实际 %s'
                             % (self.scale.shape,))
        self.default_joint_pos = np.asarray(self.deploy['default_joint_pos'], float)
        self.kp_sdk = np.asarray(self.deploy['stiffness'], float)
        self.kd_sdk = np.asarray(self.deploy['damping'], float)
        self.root_pos = rows[:, :3]
        self.root_quat = rows[:, [6, 3, 4, 5]]           # xyzw → wxyz
        self.root_quat = self.root_quat/np.linalg.norm(self.root_quat, axis=1, keepdims=True)
        self.joint_pos = rows[:, 7:19]
        self.fps = 50.0                                   # 包内 CSV 固定 50 Hz
        self.dt = 1.0/self.fps
        step_dt = self.deploy.get('step_dt')
        if step_dt is not None and abs(float(step_dt)-self.dt) > 1e-9:
            raise SystemExit('deploy.yaml 的 step_dt=%s 与参考 CSV 的 %.0f Hz 不一致（README 要求两者同步）'
                             % (step_dt, self.fps))
        self.joint_vel = np.gradient(self.joint_pos, axis=0)*self.fps
        self.frames = len(rows)

    @staticmethod
    def _yaml(path):
        """读 deploy.yaml；有 PyYAML 就用它，否则用只取必需字段的零依赖读取器。

        实机环境（envs/deploy）里没有 yaml/omegaconf，而 deploy.yaml 由
        `export_deploy_cfg.py` 生成、结构固定（数值一律写成流序列 `key: [..]`），
        因此这里定点提取 5 个字段即可，不必引入依赖。
        """
        text = Path(path).read_text()
        try:
            import yaml
        except ImportError:
            return {'joint_ids_map': _flow_numbers(text, 'joint_ids_map'),
                    'stiffness': _flow_numbers(text, 'stiffness'),
                    'damping': _flow_numbers(text, 'damping'),
                    'default_joint_pos': _flow_numbers(text, 'default_joint_pos'),
                    'step_dt': _scalar(text, 'step_dt'),
                    'actions': {'JointPositionAction': {
                        'scale': _flow_numbers(text, 'scale', section='actions')}}}
        return yaml.safe_load(text)

    def align_heading(self, measured_quat):
        """把整条参考绕世界 z 转 yaw，使参考首帧朝向与实测朝向一致。

        观测里的 `motion_anchor_ori_b` 是**相对**朝向，若不先对齐，机器人起始偏航与
        参考不一致会在整段里表现为恒定偏移，等于给策略一个错误的位形要求。
        """
        delta = qmul(yaw_quaternion(measured_quat), qconj(yaw_quaternion(self.root_quat[0])))
        self.root_quat = np.stack([qmul(delta, q) for q in self.root_quat])
        return float(2*math.atan2(delta[3], delta[0]))

    def at(self, frame):
        """参考在帧轴上的两帧插值（与部署侧 MotionLoader 同口径：dt = 1/fps）。"""
        frame = float(np.clip(frame, 0.0, self.frames-1.0))
        i0 = int(math.floor(frame))
        i1 = min(i0+1, self.frames-1)
        alpha = frame-i0
        return dict(joint_pos=(1-alpha)*self.joint_pos[i0]+alpha*self.joint_pos[i1],
                    joint_vel=(1-alpha)*self.joint_vel[i0]+alpha*self.joint_vel[i1],
                    root_quat=slerp(self.root_quat[i0], self.root_quat[i1], alpha))


# --------------------------------------------------------------------------- 观测
class BossObservation:
    """165 维观测拼装；顺序与宽度见模块 docstring（OBS_TERMS）。"""

    def __init__(self, package):
        self.p = package
        self.last_action = np.zeros(12, np.float32)

    def reset(self):
        self.last_action = np.zeros(12, np.float32)

    def build(self, frame, *, base_quat, omega_body, joint_pos, joint_vel, reference):
        relative = qmul(qconj(np.asarray(base_quat, float)),
                        np.asarray(reference['root_quat'], float))
        anchor = qmatrix(relative)[:, :2].reshape(-1)     # 旋转矩阵前两列 → 6D
        look = np.arange(1, LOOKAHEAD+1)+int(math.floor(frame))
        look = self.p.joint_pos[np.clip(look, 0, self.p.frames-1)].reshape(-1)
        obs = np.concatenate([
            reference['joint_pos'], reference['joint_vel'], anchor, omega_body,
            joint_pos-self.p.default_joint_pos, joint_vel, self.last_action, look,
        ]).astype(np.float32)[None]
        if obs.shape != (1, OBS_DIM) or not np.isfinite(obs).all():
            raise ValueError('观测拼装失败：shape=%s' % (obs.shape,))
        return obs

    def accept(self, raw):
        self.last_action = np.asarray(raw, np.float32)


# --------------------------------------------------------------------------- 键盘
class Keyboard:
    """非阻塞单键输入；标准输入不是终端时自动禁用。

    可选 `script` 是 `[(相对秒, 按键), …]` 的自动按键时间线，用于无人值守的仿真验证
    （`--auto-keys 'a@1,d@3.5,q@6'`）；脚本与真实终端输入可以同时存在。
    """

    def __init__(self, script=None):
        self.queue = queue.Queue()
        self.script = sorted(script or [])
        self.script_begin = None
        self.enabled = sys.stdin.isatty()
        self.fd, self.saved, self.thread = None, None, None
        if not self.enabled:
            print('[keyboard] 标准输入不是终端；按键%s'
                  % ('改由 --auto-keys 脚本驱动' if self.script else '已禁用（只能用 --run-time 结束）'))
            return
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        while True:
            try:
                char = os.read(self.fd, 1)
            except OSError:
                return
            if not char:
                return
            self.queue.put(char.decode('utf-8', 'ignore'))

    def drain(self):
        keys = []
        if self.script:
            if self.script_begin is None:
                self.script_begin = time.monotonic()
            elapsed = time.monotonic()-self.script_begin
            while self.script and self.script[0][0] <= elapsed:
                keys.append(self.script.pop(0)[1])
        while not self.queue.empty():
            keys.append(self.queue.get())
        return keys

    def close(self):
        if self.fd is not None and self.saved is not None:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
            except termios.error:
                pass


# --------------------------------------------------------------------------- 控制器
class OperatorQuit(Exception):
    """操作员按 q 请求退出。"""


class KuabuControl:
    """与传输无关的控制律：键盘状态机 + 165 维观测 + 残差目标角。

    实机（`KuabuKeyboard`，走旧部署树）与回环仿真（`run_simulation`，走 unitree_mujoco）
    共用同一份，所以 SDK 里验证过的行为就是实机上的行为。
    """

    def __init__(self, package, policy, args, *, dt, input_name):
        self.package, self.policy, self.args = package, policy, args
        self.dt, self.input_name = dt, input_name
        self.observation = BossObservation(package)
        self.to_sdk, self.from_sdk = joint_maps(list(BOSS_JOINT_NAMES))
        self.clips = {'a': ('左胯', (args.left_start, args.left_end)),
                      'd': ('右胯', (args.right_start, args.right_end))}
        self.idle = float(args.idle_frame)
        self.raw = np.zeros(12, np.float32)
        self.target = package.joint_pos[int(args.idle_frame)].copy()
        self.mode, self.frame, self.label, self.clip_end = 'idle', self.idle, None, self.idle
        self.ramp_begin = None
        self.start = time.monotonic()
        self.aligned = False

    def reset(self):
        self.observation.reset()
        self.raw = np.zeros(12, np.float32)

    def keys(self, drained):
        """处理按键；返回 True 表示请求退出。"""
        for key in drained:
            if key == 'q':
                return True
            if key in ('s', ' ', '\r', '\n'):
                if self.mode == 'play':
                    print('[key] 中止 %s 段，回站姿' % self.label)
                    self._to_idle()
                continue
            if key in self.clips and self.mode == 'idle':
                name, (begin, end) = self.clips[key]
                if not 0 <= begin < end <= self.package.frames-1:
                    print('[key] %s 段区间 %s 越界，忽略' % (name, (begin, end)))
                    continue
                self.mode, self.frame, self.label = 'play', float(begin), name
                self.clip_end, self.ramp_begin = float(end), time.monotonic()
                print('[key] %s 段：帧 %d → %d（%.2f s）'
                      % (name, begin, end, (end-begin)/self.package.fps))
        if self.args.run_time > 0 and time.monotonic()-self.start > self.args.run_time:
            return True
        return False

    def _to_idle(self):
        self.mode, self.frame, self.label, self.ramp_begin = 'idle', self.idle, None, time.monotonic()

    def align(self, measured_quat):
        """首次进入 RL 时把整条参考转到实测朝向（观测里的 anchor 是相对朝向）。"""
        if not self.aligned:
            yaw = self.package.align_heading(measured_quat)
            print('[align] 参考朝向对齐实测：yaw 偏移 %+.1f 度' % math.degrees(yaw))
            self.aligned = True

    def step(self, *, joint_pos, joint_vel, quat, gyro, now):
        """推进一步；返回 dict(frame/reference/obs/raw/target/alpha)。"""
        if self.mode == 'play' and self.frame >= self.clip_end:
            print('[key] %s 段结束，回站姿' % self.label)
            self._to_idle()
        reference = self.package.at(self.frame)
        obs = self.observation.build(self.frame, base_quat=quat, omega_body=gyro,
                                     joint_pos=joint_pos, joint_vel=joint_vel,
                                     reference=reference)
        # 残差斜坡：每次切换（进入段 / 回站姿）后把策略输出从 0 加载到 100%。
        alpha = 1.0 if self.ramp_begin is None else residual_ramp(
            int((now-self.ramp_begin)/self.dt), self.dt, self.args.clip_ramp)
        self.raw = (self.policy.run(None, {self.input_name: obs})[0][0]*alpha).astype(np.float32)
        self.observation.accept(self.raw)
        self.target = reference['joint_pos']+self.package.scale*self.raw
        if self.mode == 'play':
            self.frame += self.dt*self.package.fps
        return dict(frame=self.frame, reference=reference, obs=obs, raw=self.raw,
                    target=self.target, alpha=alpha)

    def row(self, elapsed, result, *, error, voltage, temperature, sent_sdk, q, dq, tau):
        """一行日志；列序与 `write_metrics` 的表头一致（除前两列外全部 policy 序）。"""
        return [elapsed, result['frame'], error, voltage, temperature, *result['obs'][0],
                *result['raw'], *result['reference']['joint_pos'], *result['target'],
                *sent_sdk, *q, *dq, *tau]


METRICS_HEADER = ['time', 'frame', 'orientation_error', 'battery_voltage',
                  'max_motor_temperature',
                  *['obs_%d' % i for i in range(OBS_DIM)],
                  *['%s_%s' % (field, name)
                    for field in ('action', 'ref_q', 'target_q', 'sent_q',
                                  'measured_q', 'measured_dq', 'tau_est')
                    for name in BOSS_JOINT_NAMES]]


def write_metrics(path, rows):
    """写指标 CSV；同名已存在时自动加编号（便于反复跑仿真验证）。"""
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        index = 1
        while True:
            candidate = path.with_name('%s_%d%s' % (path.stem, index, path.suffix))
            if not candidate.exists():
                path = candidate
                break
            index += 1
    with path.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(METRICS_HEADER)
        writer.writerows(rows)
    print('[log] %s' % path)


class KuabuKeyboard(OnnxReal):
    """在 `OnnxReal` 之上把执行改成"按键触发分段播放"。"""

    def __init__(self, args, package, runtime_dir):
        args.runtime = Path(runtime_dir)/'runtime.json'
        args.sequence = ''
        # 桥接运行时用 boss 自己的 ONNX；本仓的 load_runtime 会强制校验 rl_infra 导出清单
        # 并要求输入张量名为 observation_history，与 unitree_rl_lab 的 obs 不兼容，故局部替换。
        original = onnx_real.load_runtime
        onnx_real.load_runtime = _load_bridged
        try:
            super().__init__(args)
        finally:
            onnx_real.load_runtime = original
        self.package = package
        self.observation = BossObservation(package)
        # 交叉校验：旧部署树把 self.ref_q 按 POLICY_JOINT_NAMES 重排，顺序必须一致。
        legacy = tuple(onnx_real.POLICY_JOINT_NAMES)
        if legacy != BOSS_JOINT_NAMES:
            raise SystemExit('policy 关节序与旧部署树不一致：\n  %s\n  %s' % (legacy, BOSS_JOINT_NAMES))
        self.to_sdk, self.from_sdk = joint_maps(list(BOSS_JOINT_NAMES))
        self.control = KuabuControl(package, self.policy, args, dt=self.dt,
                                    input_name=self.policy.get_inputs()[0].name)

    def rollout_stages(self, rows):
        if self.args.stand_only:
            print('[stand-only] 站立/参考交接完成；未执行 RL')
            return
        control = self.control
        keyboard = Keyboard(parse_auto_keys(self.args.auto_keys))
        start = time.monotonic()
        print('[keys] a=左胯段 %s   d=右胯段 %s   s/空格=回站姿   q=退出'
              % (control.clips['a'][1], control.clips['d'][1]))
        print('[idle] 参考冻结在站姿帧 %d；策略持续运行，RL PD=%s/%s'
              % (self.args.idle_frame, np.round(self.policy_kp_sdk, 2).tolist(),
                 np.round(self.policy_kd_sdk, 2).tolist()))
        control.reset()
        self.kp_sdk[:], self.kd_sdk[:] = self.policy_kp_sdk, self.policy_kd_sdk
        self.command_kp_scale = 1.
        tick, misses = time.monotonic(), 0
        try:
            while True:
                self.read_state()
                q, dq, quat, gyro, accel, tau = self.read_state_with_tau_and_accel()
                if control.keys(keyboard.drain()):
                    raise OperatorQuit()
                control.align(quat)
                result = control.step(joint_pos=q[self.from_sdk],
                                      joint_vel=self.velocity_filter.update(dq[self.from_sdk]),
                                      quat=quat, gyro=gyro, now=time.monotonic())
                error, voltage, temperature = self._check_runtime_state(
                    q, dq, quat, result['reference']['root_quat'])
                if error > self.args.orientation_abort:
                    raise RuntimeError('参考朝向误差 %.3f rad：中止 RL' % error)
                self.q_target_sdk = self._safe_target(result['target'][self.to_sdk])
                rows.append(control.row(time.monotonic()-start, result, error=error,
                                        voltage=voltage, temperature=temperature,
                                        sent_sdk=self.q_target_sdk[self.from_sdk],
                                        q=q[self.from_sdk], dq=dq[self.from_sdk],
                                        tau=tau[self.from_sdk]))
                tick += self.dt
                delay = tick-time.monotonic()
                misses = misses+1 if delay < 0 else 0
                if misses >= self.args.max_consecutive_misses:
                    raise RuntimeError('连续错过策略截止时间')
                time.sleep(max(0., delay))
        finally:
            keyboard.close()

    def write_log(self, rows):
        write_metrics(self.args.log, rows)


# --------------------------------------------------------------------------- 回环仿真
def _orientation_error(measured, reference):
    relative = qmul(qconj(np.asarray(measured, float)), np.asarray(reference, float))
    relative = relative/np.linalg.norm(relative)
    return float(2*math.acos(min(1.0, abs(relative[0]))))


def run_simulation(package, args, out):
    """回环仿真验证：本机 `unitree_mujoco` + DDS `lo`/domain 77，全程不接触真机。

    与 `rl_infra.cli.sdk_validate run` 同一套 DDS 口径（订阅 rt/lowstate、发布 rt/lowcmd），
    且**与实机共用同一个 `KuabuControl`** —— 这里验证过的行为就是实机上的行为。
    """
    import subprocess
    import threading
    import onnxruntime as ort
    from unitree_sdk2py.core.channel import (ChannelFactoryInitialize, ChannelPublisher,
                                             ChannelSubscriber)
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    if args.simulator is None:
        args.simulator = os.environ.get('SIM2REAL_UNITREE_MUJOCO')
    if args.simulator is None:
        raise SystemExit('--simulate 需要 unitree_mujoco 可执行文件：'
                         '用 --simulator <path> 或环境变量 SIM2REAL_UNITREE_MUJOCO 指定')
    simulator_path = Path(args.simulator).expanduser().resolve()
    if not simulator_path.is_file():
        raise SystemExit('仿真器不存在: %s（用 --simulator 指定）' % simulator_path)
    print('[sim] 启动 %s -r go2 -n lo -i 77' % simulator_path)
    simulator = subprocess.Popen([str(simulator_path), '-r', 'go2', '-n', 'lo', '-i', '77'],
                                 cwd=str(simulator_path.parent))
    stop = threading.Event()
    lock, latest, errors = threading.Lock(), [None], []
    command_lock = threading.Lock()
    try:
        ChannelFactoryInitialize(77, 'lo')
        publisher = ChannelPublisher('rt/lowcmd', LowCmd_); publisher.Init()
        subscriber = ChannelSubscriber('rt/lowstate', LowState_); subscriber.Init()

        def reader():
            try:
                while not stop.is_set():
                    message = subscriber.Read(timeout=.1)
                    if message is None:
                        continue
                    q = np.array([m.q for m in message.motor_state[:12]], np.float32)
                    dq = np.array([m.dq for m in message.motor_state[:12]], np.float32)
                    tau = np.array([m.tau_est for m in message.motor_state[:12]], np.float32)
                    quat = np.array(message.imu_state.quaternion, float)
                    gyro = np.array(message.imu_state.gyroscope, float)
                    if not np.isfinite(np.concatenate((q, dq, tau, quat, gyro))).all():
                        continue
                    if np.linalg.norm(quat) < 1e-6:
                        continue
                    with lock:
                        latest[0] = (time.monotonic(), q, dq, tau, quat/np.linalg.norm(quat), gyro)
            except Exception as exc:                       # pragma: no cover
                errors.append(str(exc)); stop.set()

        threading.Thread(target=reader, daemon=True).start()
        deadline = time.monotonic()+30
        while latest[0] is None:
            if simulator.poll() is not None or errors or time.monotonic() > deadline:
                raise RuntimeError('等不到仿真器状态：%s' % errors)
            time.sleep(.02)
        command = unitree_go_msg_dds__LowCmd_()
        command.head[0], command.head[1], command.level_flag = 0xFE, 0xEF, 0xFF
        for motor in command.motor_cmd:
            motor.mode = 1; motor.q = 2.146e9; motor.dq = 16000.
            motor.kp = 0.; motor.kd = 0.; motor.tau = 0.
        crc = CRC()
        policy = ort.InferenceSession(str(package.policy_path),
                                      providers=['CPUExecutionProvider'])
        control = KuabuControl(package, policy, args, dt=1.0/package.fps,
                               input_name=policy.get_inputs()[0].name)
        to_sdk, from_sdk = control.to_sdk, control.from_sdk
        lower = JOINT_LO_SDK[from_sdk]                        # 转成 policy 序
        upper = JOINT_HI_SDK[from_sdk]

        def state():
            if simulator.poll() is not None:
                raise RuntimeError('仿真器已退出')
            with lock:
                sample = latest[0]
            if time.monotonic()-sample[0] > .1:
                raise RuntimeError('DDS 状态过期，停止指令流')
            return sample

        def send(target_policy, kp, kd):
            # target_policy 为 policy 序；第 i 个 SDK 电机槽取 to_sdk[i] 对应的关节。
            with command_lock:
                for i, value in enumerate(np.asarray(target_policy, float)[to_sdk]):
                    motor = command.motor_cmd[i]
                    motor.q = float(value); motor.dq = 0.
                    motor.kp = float(kp[i]); motor.kd = float(kd[i]); motor.tau = 0.

        def publish():
            try:
                while not stop.is_set():
                    state()
                    with command_lock:
                        command.crc = crc.Crc(command)
                        accepted = publisher.Write(command)
                    if accepted is False:
                        raise RuntimeError('DDS 拒绝写入')
                    stop.wait(.004)
            except Exception as exc:                       # pragma: no cover
                errors.append(str(exc)); stop.set()

        initial = state()[1][from_sdk]
        stance = np.clip(package.joint_pos[int(args.idle_frame)], lower, upper)
        # --stand-kp/-kd 是标量（旧部署树的站立相位对所有关节用同一个 PD），仿真侧广播成 12 维。
        stand_kp_sdk = np.full(12, float(args.stand_kp))
        stand_kd_sdk = np.full(12, float(args.stand_kd))
        send(initial, stand_kp_sdk, stand_kd_sdk)
        threading.Thread(target=publish, daemon=True).start()
        begin = time.monotonic()
        while time.monotonic()-begin < args.stand_time:
            if stop.is_set():
                raise RuntimeError(str(errors))
            state()
            alpha = min(1., (time.monotonic()-begin)/args.stand_time)
            alpha = alpha*alpha*(3.-2.*alpha)
            send((1-alpha)*initial+alpha*stance, stand_kp_sdk, stand_kd_sdk)
            time.sleep(control.dt)
        if args.official_stand_hold_time > 0:
            hold_begin = time.monotonic()
            while time.monotonic()-hold_begin < args.official_stand_hold_time:
                if stop.is_set():
                    raise RuntimeError(str(errors))
                state(); send(stance, stand_kp_sdk, stand_kd_sdk); time.sleep(control.dt)
        keyboard = Keyboard(parse_auto_keys(args.auto_keys))
        print('[keys] a=左胯段 %s   d=右胯段 %s   s/空格=回站姿   q=退出'
              % (control.clips['a'][1], control.clips['d'][1]))
        print('[idle] 参考冻结在站姿帧 %d；RL PD(kp)=%s'
              % (args.idle_frame, np.round(package.kp_sdk, 2).tolist()))
        control.reset()
        start = time.monotonic()
        rows, tick, misses = [], time.monotonic(), 0
        try:
            while True:
                if stop.is_set():
                    raise RuntimeError(str(errors))
                _, q, dq, tau, quat, gyro = state()
                if control.keys(keyboard.drain()):
                    raise OperatorQuit()
                control.align(quat)
                result = control.step(joint_pos=q[from_sdk], joint_vel=dq[from_sdk],
                                      quat=quat, gyro=gyro, now=time.monotonic())
                target = np.clip(result['target'], lower, upper)
                send(target, package.kp_sdk, package.kd_sdk)
                rows.append(control.row(
                    time.monotonic()-start, result,
                    error=_orientation_error(quat, result['reference']['root_quat']),
                    voltage=float('nan'), temperature=float('nan'),
                    sent_sdk=target[from_sdk], q=q[from_sdk], dq=dq[from_sdk],
                    tau=tau[from_sdk]))
                tick += control.dt
                delay = tick-time.monotonic()
                misses = misses+1 if delay < 0 else 0
                if misses >= args.max_consecutive_misses:
                    raise RuntimeError('连续错过控制截止时间')
                time.sleep(max(0., delay))
        except OperatorQuit:
            print('[sim] 操作员退出')
        finally:
            keyboard.close()
            write_metrics(out/'sdk_metrics.csv', rows)
        return 0
    finally:
        stop.set()
        simulator.terminate()
        try:
            simulator.wait(timeout=5)
        except subprocess.TimeoutExpired:                  # pragma: no cover
            simulator.kill()


# --------------------------------------------------------------------------- runtime 桥接
def _load_bridged(path):
    """替代 `sdk_validate.load_runtime`：读桥接 runtime.json，直接用 boss 的 ONNX。

    本仓 `load_runtime` 会校验 rl_infra 导出清单/指纹并要求输入张量名为
    `observation_history`；unitree_rl_lab 的包不满足也不该满足，因此这里只做
    最小加载（路径 + 参考 + 会话），观测与动作由本模块自己接管。
    """
    import onnxruntime as ort
    path = Path(path)
    c = json.loads(path.read_text())
    folder = package_path(path.parent, c['model'])
    r = dict(np.load(path.parent/'runtime_reference.npz', allow_pickle=False))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    policy = ort.InferenceSession(str(folder/'policy.onnx'), options,
                                 providers=['CPUExecutionProvider'])
    return c, r, policy, None


def build_runtime(package, out_dir, *, overwrite=False):
    """把 unitree_rl_lab 包桥接成 rl_infra 形状的 runtime 目录（只用于复用实机通路）。

    产物：`runtime.json`（接口/增益/标度/来源指纹）+ `runtime_reference.npz`（该轨迹）
    + `model/policy.onnx`（copie 自包内）。**观测与动作不走本仓契约**。
    """
    out = Path(out_dir).expanduser().resolve()
    if out.exists() and overwrite:
        shutil.rmtree(out)
    (out/'model').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(package.policy_path, out/'model'/'policy.onnx')
    base_index = [SDK_NAMES.index(n) for n in BOSS_JOINT_NAMES]
    # ⚠ deploy.yaml 的两类字段关节序不同：stiffness/damping 由
    #   `stiffness[joint_ids_map] = 各关节值` 生成 ⇒ **SDK 序**；scale/default_joint_pos
    #   来自 asset/ActionTerm ⇒ **policy 序**。本仓 runtime.json 的 kp/kd 按 policy 序消费
    #   （OnnxReal 再按 to_sdk 翻成 SDK 序），因此这里必须先把 PD 转成 policy 序。
    kp_policy = package.kp_sdk[base_index]
    kd_policy = package.kd_sdk[base_index]
    np.savez(out/'runtime_reference.npz',
             fps=np.float64(package.fps), joint_names=np.array(BOSS_JOINT_NAMES),
             timestamps=np.arange(package.frames)/package.fps,
             joint_pos=package.joint_pos, joint_vel=package.joint_vel,
             body_names=np.array(['base']),
             body_pos_w=package.root_pos[:, None, :],
             body_quat_w=package.root_quat[:, None, :],
             body_lin_vel_w=np.zeros((package.frames, 1, 3)),
             body_ang_vel_w=np.zeros((package.frames, 1, 3)))
    runtime = dict(
        names=list(BOSS_JOINT_NAMES), base=0, dt=package.dt,
        horizon_s=package.frames/package.fps, scale=package.scale.tolist(),
        lower=JOINT_LO_SDK[base_index].tolist(), upper=JOINT_HI_SDK[base_index].tolist(),
        kp=kp_policy.tolist(), kd=kd_policy.tolist(),
        model='model',
        source=dict(kind='unitree_rl_lab', package=str(package.folder),
                    motion_csv=str(package.motion_csv),
                    policy_sha256=sha256(package.policy_path),
                    policy_input_name='obs', observation_dim=OBS_DIM,
                    observation_terms=[[name, width] for name, width in OBS_TERMS],
                    action='target = reference_joint_pos + scale * action',
                    joint_ids_map=package.joint_ids_map),
        loop=dict(mode='none'),
        observation=dict(actor_terms=['joint_pos', 'joint_vel'], actor_history_terms=[],
                         history_offsets=[0], history_length=1, future_reference_offsets=[],
                         reference_time_offset_steps=1))
    (out/'runtime.json').write_text(json.dumps(runtime, indent=2, ensure_ascii=False))
    return out/'runtime.json'


# --------------------------------------------------------------------------- 离线自检
def self_check(package, clips, idle_frame):
    ok = True
    print('[self-check] 包: %s' % package.folder)
    print('  参考 CSV  : %s（%d 帧 @ %.0f Hz = %.2f s）'
          % (package.motion_csv, package.frames, package.fps, package.frames/package.fps))
    print('  策略 ONNX : %s（%.1f KB）'
          % (package.policy_path, package.policy_path.stat().st_size/1024))
    print('  观测布局  : ' + ' | '.join('%s(%d)' % item for item in OBS_TERMS)
          + ' = %d' % OBS_DIM)
    print('  关节映射  : joint_ids_map 与 policy→SDK 推导一致 ✓')
    print('  关节序    : 与旧部署树 POLICY_JOINT_NAMES 一致 ✓')
    # 参考是"原点局部"轨迹，首帧姿态必须接近单位四元数；这一条能拦住 xyzw/wxyz 读错列序。
    quat0 = package.root_quat[0]
    tilt = math.degrees(2*math.acos(min(1.0, abs(float(quat0[0])))))
    print('  参考首帧姿态：quat(wxyz)=%s → 相对单位姿态 %.1f 度 %s'
          % (np.round(quat0, 4).tolist(), tilt,
             '✓' if tilt < 5 else '✗ 首帧姿态不是单位姿态（十有八九是四元数列序读错了）'))
    ok = ok and tilt < 5
    print('  RL PD     : kp=%s\n              kd=%s'
          % (np.round(package.kp_sdk, 2).tolist(), np.round(package.kd_sdk, 2).tolist()))
    print('  scale     : %s' % package.scale.tolist())
    def deviation(frame):
        return (float(np.max(np.abs(package.joint_pos[frame]-stance))),
                float(np.sqrt((package.joint_vel[frame]**2).mean())))

    stance = package.joint_pos[min(max(idle_frame, 0), package.frames-1)]
    idle_dev, idle_speed = deviation(min(max(idle_frame, 0), package.frames-1))
    print('  站姿冻结帧 %d：偏离站姿 %.4f rad、参考速度 |dq|rms %.4f rad/s %s'
          % (idle_frame, idle_dev, idle_speed,
             '✓ 位置与速度都静止' if idle_dev < 0.02 and idle_speed < 0.05
             else '✗ 该帧参考未静止，策略会持续推着机器人走；建议换一个 |dq|≈0 的帧'))
    ok = ok and idle_dev < 0.02 and idle_speed < 0.05
    for label, (begin, end) in clips:
        if not 0 <= begin < end <= package.frames-1:
            print('  ✗ %s 段区间 %s 越界（有效 0..%d）' % (label, (begin, end), package.frames-1))
            ok = False
            continue
        dev0, speed0 = deviation(begin)
        dev1, speed1 = deviation(end)
        # 位置必须连续（PD 目标不跳），速度只影响策略输出的瞬态，由 --clip-ramp 吸收。
        good = max(dev0, dev1) < 0.05
        print('  %s 段帧 %s：时长 %.2f s；首帧偏离站姿 %.4f rad(|dq| %.3f)、末帧 %.4f rad(|dq| %.3f) %s'
              % (label, (begin, end), (end-begin)/package.fps, dev0, speed0, dev1, speed1,
                 '✓ 位置连续' if good else '✗ 首/末帧不在站姿，切换会要求机器人扑向半途参考'))
        ok = ok and good
    print('  提示      : 段间只保证位置连续；段边界的参考速度不为零，靠 --clip-ramp'
          ' 把策略输出从 0 加载来吸收瞬态')
    import onnxruntime as ort
    session = ort.InferenceSession(str(package.policy_path), providers=['CPUExecutionProvider'])
    name = session.get_inputs()[0].name
    width = session.get_inputs()[0].shape[-1]
    if width != OBS_DIM:
        print('  ✗ ONNX 输入 %s 维度 %s 与契约 %d 不符' % (name, session.get_inputs()[0].shape, OBS_DIM))
        return 1
    observation = BossObservation(package)
    outputs, absolute = [], []
    for frame in range(package.frames):
        ref = package.at(frame)
        sample = observation.build(frame, base_quat=ref['root_quat'], omega_body=np.zeros(3),
                                   joint_pos=ref['joint_pos'], joint_vel=ref['joint_vel'],
                                   reference=ref)
        outputs.append(session.run(None, {name: sample})[0][0])
        observation.accept(np.zeros(12, np.float32))
        absolute.append((ref['joint_pos']-package.default_joint_pos)/package.scale)
    outputs, absolute = np.asarray(outputs), np.asarray(absolute)
    correlation = float(np.corrcoef(outputs.reshape(-1), absolute.reshape(-1))[0, 1])
    print('  ONNX 输入 : %s，宽 %d ✓；输出 12 维' % (name, width))
    print('  输出量级  : |a| 均值 %.3f  P95 %.3f  max %.3f'
          % (np.abs(outputs).mean(), np.percentile(np.abs(outputs), 95), np.abs(outputs).max()))
    print('  动作语义  : 与「target = 默认站姿 + scale×a」的相关性 %+.3f → %s'
          % (correlation, '不成立，按残差 target = 参考 + scale×a 解释 ✓'
             if abs(correlation) < 0.6 else '偏高，建议人工确认'))
    print('  结论      : %s' % ('离线自检通过（未初始化 DDS，未下发任何命令）' if ok
                                else '存在不通过项，请先修正段区间'))
    return 0 if ok else 1


# --------------------------------------------------------------------------- 入口
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('package', type=Path,
                        help='unitree_rl_lab 策略包目录（含 exported/ 与 params/）')
    parser.add_argument('--iface', default='', help='实机网口名（如 enp12s0）；--dry-run 不需要')
    parser.add_argument('--motion-csv', type=Path, default=None,
                        help='覆盖包内默认的 params/*_deploy_50hz.csv')
    parser.add_argument('--out', type=Path, default=None,
                        help='桥接 runtime 与日志目录（默认 outputs/kuabu/<包名>）')
    parser.add_argument('--execute', action='store_true',
                        help='真正下发 LowCmd（还需终端输入 MOVE）')
    parser.add_argument('--dry-run', action='store_true', help='仅离线自检；不初始化 DDS')
    parser.add_argument('--simulate', action='store_true',
                        help='回环仿真验证（本机 unitree_mujoco + DDS lo/domain 77）；不需要 --execute')
    parser.add_argument('--simulator', type=Path, default=None,
                        help='unitree_mujoco 可执行文件路径（--simulate 用；'
                             '也可用环境变量 SIM2REAL_UNITREE_MUJOCO）')
    parser.add_argument('--stand-only', action='store_true', help='只站立与交接参考，不跑 RL')
    parser.add_argument('--left-start', type=int, default=0, help='左胯段起始帧（默认 0）')
    parser.add_argument('--left-end', type=int, default=65, help='左胯段结束帧（默认 65）')
    parser.add_argument('--right-start', type=int, default=65, help='右胯段起始帧（默认 65）')
    parser.add_argument('--right-end', type=int, default=131, help='右胯段结束帧（默认 131）')
    parser.add_argument('--idle-frame', type=int, default=131,
                        help='站姿冻结帧（默认 131 = 该轨迹唯一的速度为零且恰在站姿的帧）')
    parser.add_argument('--clip-ramp', type=float, default=0.5,
                        help='切换后把策略输出从 0 加载到 100%% 的秒数（默认 0.5，0 关闭）')
    parser.add_argument('--run-time', type=float, default=0.,
                        help='最长运行秒数；0（默认）= 直到按 q')
    parser.add_argument('--auto-keys', default='',
                        help="自动按键时间线，如 'a@1,d@3.5,q@6'（进入 RL 后计时）；"
                             '用于无人值守的仿真验证，可与真实终端输入并存')
    parser.add_argument('--force-runtime', action='store_true', help='重建桥接 runtime 目录')
    parser.add_argument('--rl-ramp', type=float, default=0.5,
                        help='站立→RL 交接的残差斜坡秒数（沿用 OnnxReal 语义）')
    parser.add_argument('--joint-speed-mode', choices=('warn', 'stop'), default='warn',
                        help='关节超速默认只警告；stop 恢复自动中止')
    parser.add_argument('--velocity-filter-alpha', type=float, default=1.0,
                        help='actor 关节速度 EMA alpha；默认 1.0 = 不滤波（与训练侧一致）')
    for name, value in dict(stand_time=8., stand_kp=STAND_PD[0], stand_kd=STAND_PD[1],
                            official_stand_hold_time=1., track_start_time=2., hold_time=3.,
                            prestand_damp_time=4., damp_time=4., damp_kd=5., lowcmd_rate=500.,
                            state_wait=10., state_timeout=.1, preflight_time=2., min_voltage=24.,
                            max_temperature=70., preflight_tilt=.55, preflight_joint_speed=1.,
                            max_joint_speed=18., orientation_abort=.55).items():
        parser.add_argument('--'+name.replace('_', '-'), type=float, default=value)
    parser.add_argument('--max-consecutive-misses', type=int, default=5)
    parser.add_argument('--duration', type=float, default=5.,
                        help='兼容 OnnxReal 的单段秒数；本工具忽略（相位由按键驱动）')
    args = parser.parse_args()
    # OnnxReal 需要这些字段存在；本工具不做多段串播。
    for name, value in dict(segment_cycles=1, segment_seconds=0., segment_hold=0.,
                            segment_ramp=1., segment_tolerance=.35, segment_settle_rms=.15,
                            segment_beat=0.).items():
        setattr(args, name, value)
    args.segment_beat_phase = ''
    args.segment_allow_off_stance = False
    for name in ('clip_ramp', 'run_time', 'rl_ramp'):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error('%s 必须非负' % name)

    package = BossPackage(args.package, args.motion_csv)
    clips = (('左胯', (args.left_start, args.left_end)), ('右胯', (args.right_start, args.right_end)))
    out = args.out or (Path('outputs/kuabu')/package.folder.name)
    if args.dry_run:
        status = self_check(package, clips, args.idle_frame)
        if status == 0:
            # 与 onnxreal 的 --dry-run 同语义：构造完整控制器但不初始化 DDS、不下发命令。
            if args.force_runtime or not (out/'runtime.json').is_file():
                build_runtime(package, out, overwrite=args.force_runtime)
            args.log = out/'real_metrics.csv'
            args.domain_id = 0
            KuabuKeyboard(args, package, out)
            print('[dry-run] 桥接 runtime 与控制器构造成功：%s' % (out/'runtime.json'))
            print('          未初始化 DDS、未下发任何命令')
        return status

    if args.simulate:
        return run_simulation(package, args, out)

    if not args.execute and not args.stand_only:
        parser.error('实机运行必须显式加 --execute（或先用 --dry-run 自检）')
    if args.iface in ('', None):
        parser.error('实机运行需要 --iface（真实网口名，不能用 lo）')
    if args.iface == 'lo':
        parser.error('lo 是环回口，实机请用真实网口名')
    if args.force_runtime or not (out/'runtime.json').is_file():
        build_runtime(package, out, overwrite=args.force_runtime)
    args.log = out/'real_metrics.csv'
    if args.log.exists():
        raise SystemExit('日志已存在，请移走或改 --out：%s' % args.log)
    args.domain_id = 0
    controller = KuabuKeyboard(args, package, out)

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    ChannelFactoryInitialize(args.domain_id, args.iface)
    print('[start] 待终端预检与 MOVE 确认后才接管；预检前机器人保持不动')
    try:
        controller.run_real()
    except OperatorQuit:
        print('[keyboard] 操作员退出，已阻尼收尾')
    return 0


if __name__ == '__main__':
    sys.exit(main())
