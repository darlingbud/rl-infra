"""部署包（deploy.yaml 协议）的 SDK 仿真验证入口：配置驱动，支持指令驱动的非模仿策略。

与 `sdk_validate`（模仿回放）的分工：

| | sdk_validate | sdk_deploy（本文件） |
| --- | --- | --- |
| 参考轨迹 | 必需，播放 motion bundle | **不需要**（推理时无参考） |
| 观测 | 我们的 `observation` 项集 | 包内 `deploy.yaml` 的 `obs.layout` 声明 |
| 动作语义 | `reference_residual` | `joint_position`（绝对关节位置目标） |
| 判定 | 对参考的 `joint_rms` | 指令跟踪（速度/朝向）+ 姿态 + 生存 |

复用什么：`sdk_validate.run` 的仿真启动、站立交接、PD、发布线程、逐帧落盘与安全收尾。
只替换三处：

1. `load_runtime`：包格式是 `deploy.yaml + policy.onnx`，不是我们的 `export_manifest.json` 格式；
2. 观测构造器：按 `deploy.yaml` 的 `obs.layout` 逐项组装（含 16 个关节块与指令 5 维）；
3. `Policy`：ONNX 输入名是 `obs`，而 `run()` 传的是 `observation_history`。

动作语义实现：本入口只接受 `action.kind = joint_position`，用"零参考 + scale=1"实现
`target = clip(raw, joint_limits)`，与 `deploy.yaml` 的约定一致。残差类包请继续用 `sdk_validate`。

后续统一：训练任务写进同一份配置（`obs.layout` / `command` / `control` 用同一套字段）之后，
本入口与训练侧共用同一份规格，不再需要每包一份适配；本文件是那条路径的第一个实现。

用法：

```bash
python -m rl_infra.cli.sdk_deploy prepare <package> --runtime <out.json>
python -m rl_infra.cli.sdk_deploy run <runtime.json> --simulate --plan "0.0:4,0.1:8,0.2:8,0.3:8"
python -m rl_infra.cli.sdk_deploy metrics <runtime.json>
```
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

DEFAULT_URDF = 'assets/robots/go2/isaaclab/urdf/go2_description.urdf'
DEFAULT_PLAN = '0.0:4,0.1:8,0.2:8,0.3:8'
DEFAULT_FOOT_ORDER = ('FR', 'FL', 'RR', 'RL')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def axis_rotation(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def quaternion_matrix(quat_wxyz):
    w, x, y, z = np.asarray(quat_wxyz, float)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def tan_norm(rotation):
    """与训练侧 `quat_to_tan_norm` 一致：tan = R·[1,0,0]，norm = R·[0,0,1]，共 6 维。"""
    return np.concatenate([rotation @ np.array([1., 0., 0.]), rotation @ np.array([0., 0., 1.])])


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def wrap_deg(angle):
    return (float(angle) + 180.) % 360. - 180.


ARROW_GLYPHS = ('→', '↗', '↑', '↖', '←', '↙', '↓', '↘')


def arrow_glyph(direction_deg):
    """终端里的方向箭头（0° = 世界 +x，屏幕上画成朝右）。"""
    index = int(round(((90. - direction_deg) % 360.) / 45.)) % 8
    return ARROW_GLYPHS[index]


class KeyboardCommand:
    """终端按键改写速度指令：w/s 调速、a/d 转向、空格停、r 方向归零、q 提前结束。

    非 TTY（被重定向 / 后台跑）时自动降级为不接管，仍按 --plan 的脚本指令运行。
    """

    STEP_SPEED = 0.05
    STEP_DIR_DEG = 10.

    def __init__(self, speed, direction_deg, limit):
        self.speed, self.dir_deg = float(speed), float(direction_deg)
        self.limit = float(limit) if limit else 0.3
        self.quit = False
        self.enabled = sys.stdin.isatty()
        self.lock = threading.Lock()
        if self.enabled:
            threading.Thread(target=self._loop, daemon=True).start()
            self.status()

    def _loop(self):
        import termios
        import tty
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not self.quit:
                char = sys.stdin.read(1)
                if char:
                    self.press(char)
        except Exception:
            self.enabled = False
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
            except Exception:
                pass

    def press(self, char):
        with self.lock:
            if char in 'wW':
                self.speed = min(self.limit, self.speed + self.STEP_SPEED)
            elif char in 'sS':
                self.speed = max(0., self.speed - self.STEP_SPEED)
            elif char in 'aA':
                self.dir_deg = wrap_deg(self.dir_deg + self.STEP_DIR_DEG)
            elif char in 'dD':
                self.dir_deg = wrap_deg(self.dir_deg - self.STEP_DIR_DEG)
            elif char == ' ':
                self.speed = 0.
            elif char in 'rR':
                self.dir_deg = 0.
            elif char in 'qQ':
                self.quit = True
            else:
                return
        self.status()

    def status(self):
        with self.lock:
            speed, direction = self.speed, self.dir_deg
        # 整行输出（带换行）：原先用 \r 原地刷新，会把紧随其后的 [arrow] 启动/失败信息整行抹掉，
        # 表现为"没有箭头"却看不到原因。只在启动和按键时各打一行，不会刷屏。
        print('[cmd] %.2f m/s 方向 %+6.1f° %s   (w/s 调速 · a/d 转向 · 空格 停 · r 归零 · q 结束)'
              % (speed, direction, arrow_glyph(direction)), flush=True)

    def get(self):
        with self.lock:
            return self.speed, self.dir_deg


class ArrowWindow:
    """速度箭头窗口（独立进程跑 Tk，避免和阻塞的控制循环抢主线程）。

    画三样东西：机头方向（朝上的三角）、命令速度矢量（蓝）、实测速度矢量（绿）。
    两个矢量都画在“机头朝上”的机体系里，长度按 --arrow-scale 归一化。
    """

    def __init__(self, limit, scale=1.0, title='deploy velocity'):
        import multiprocessing as mp
        self.state = mp.Array('d', [0.] * 6)      # heading, cmd_speed, cmd_dir_rad, vx, vy, t
        self.limit = max(1e-3, float(limit) if limit else 0.3)
        self.scale = max(1e-3, float(scale))
        self.process = mp.Process(target=self._safe_child, args=(title,), daemon=True)
        self.process.start()

    def _safe_child(self, title):
        # 子进程里的异常默认是静默的，只会表现为"没有箭头"；这里显式打出来。
        try:
            self._child(title)
        except Exception:
            import traceback
            print('[arrow] 子进程异常：', flush=True)
            traceback.print_exc()

    def update(self, heading, command_speed, command_dir, lin_vel_yaw, t):
        values = (heading, command_speed, command_dir, float(lin_vel_yaw[0]), float(lin_vel_yaw[1]), t)
        for index, value in enumerate(values):
            self.state[index] = value

    def close(self):
        if self.process is not None and self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)

    def _child(self, title):
        import tkinter as tk
        root = tk.Tk()
        root.title(title)
        # 这个窗口比 MuJoCo 主窗口晚拿焦点，尺寸也小，不置顶会被完全盖住（表现为"没有箭头"）。
        # 置顶只是锦上添花：某些窗口管理器不接受该 hint，失败也不能让整窗挂掉。
        try:
            # 位置也钉死：窗口管理器默认摆放的位置可能落在屏幕外/另一个显示器上。
            root.geometry('360x400+30+30')
            root.attributes('-topmost', True)
        except Exception as exc:
            print('[arrow] 置顶/定位失败（窗口仍会显示）:', exc, flush=True)
        canvas = tk.Canvas(root, width=360, height=400, bg='white', highlightthickness=0)
        canvas.pack()
        state, limit, scale = self.state, self.limit, self.scale

        def screen(vec_xy, pixels):
            """机体系 → 屏幕：机头朝上，机体系 +x（前）对应屏幕向上。"""
            return 180. + vec_xy[1] * pixels, 180. - vec_xy[0] * pixels

        def draw():
            # 每帧重申置顶：MuJoCo 窗口晚于本窗出现，某些 WM 会把本窗压到它后面。
            try:
                root.attributes('-topmost', True)
            except Exception:
                pass
            canvas.delete('all')
            canvas.create_oval(30, 30, 330, 330, outline='#d9d9d9')
            canvas.create_line(180, 30, 180, 330, fill='#f0f0f0')
            canvas.create_line(30, 180, 330, 180, fill='#f0f0f0')
            canvas.create_polygon(180, 40, 168, 74, 192, 74, fill='#333333')   # 机头
            heading, cmd_speed, cmd_dir, vx, vy, _ = [state[i] for i in range(6)]
            pixels = 110. / (limit * scale)
            # 命令速度矢量：世界方向 → 机体系
            rel = cmd_dir - heading
            command = (cmd_speed * np.cos(rel) * scale, cmd_speed * np.sin(rel) * scale)
            tip = screen(command, pixels)
            canvas.create_line(180, 180, tip[0], tip[1], fill='#2878b5', width=4, arrow=tk.LAST)
            # 实测速度矢量（本身就在 yaw 系）
            measured = (vx * scale, vy * scale)
            tip = screen(measured, pixels)
            canvas.create_line(180, 180, tip[0], tip[1], fill='#2a9d62', width=3, arrow=tk.LAST)
            canvas.create_text(180, 350, text='蓝=命令  %.2f m/s @ %+.0f°' % (cmd_speed, np.degrees(cmd_dir)),
                               fill='#2878b5', font=('TkDefaultFont', 11))
            canvas.create_text(180, 372, text='绿=实测  vx %+.2f  vy %+.2f m/s' % (vx, vy),
                               fill='#2a9d62', font=('TkDefaultFont', 11))
            root.after(50, draw)

        draw()
        root.mainloop()


def parse_plan(spec):
    """`speed:seconds[:dir_deg]` 逗号分隔 → [(start_s, end_s, speed, dir_deg)]。"""
    phases, start = [], 0.
    for item in str(spec).split(','):
        item = item.strip()
        if not item:
            continue
        parts = item.split(':')
        if len(parts) not in (2, 3):
            raise ValueError('指令阶段格式应为 speed:seconds[:dir_deg]，得到 ' + item)
        speed, seconds = float(parts[0]), float(parts[1])
        direction = float(parts[2]) if len(parts) == 3 else 0.
        if seconds <= 0:
            raise ValueError('指令阶段时长必须为正: ' + item)
        phases.append((start, start + seconds, speed, direction))
        start += seconds
    if not phases:
        raise ValueError('空指令计划')
    return phases


def joint_axes(urdf, names):
    """从 URDF 读关节旋转轴（仓库契约要求零位朝向为单位阵，故只需轴 + 关节角）。"""
    import xml.etree.ElementTree as ET
    axes = {}
    for node in ET.parse(urdf).getroot().findall('joint'):
        if node.get('type') == 'fixed':
            continue
        item = node.find('axis')
        vector = np.fromstring(item.get('xyz', '1 0 0') if item is not None else '1 0 0', sep=' ')
        if node.get('name') in names:
            axes[node.get('name')] = vector
    missing = [name for name in names if name not in axes]
    if missing:
        raise ValueError('URDF 缺少关节: ' + ', '.join(missing))
    return axes


def load_deploy(package, urdf_override=None):
    import yaml
    package = Path(package).resolve()
    path = package / 'deploy.yaml'
    if not path.is_file():
        raise FileNotFoundError('不是部署包（缺 deploy.yaml）: ' + str(package))
    d = yaml.safe_load(path.read_text())
    obs, control, action = d['obs'], d['control'], d['action']
    names = list(d['joint_order'])
    if len(names) != 12 or len(set(names)) != 12:
        raise ValueError('joint_order 必须是 12 个不重复关节')
    cursor = 0
    for item in obs['layout']:
        span = str(item['idx']).split('-')
        low, high = int(span[0]), int(span[-1])
        if high - low + 1 != int(item['size']):
            raise ValueError('obs.layout %s 的 size 与索引范围不符' % item['idx'])
        if low != cursor:
            raise ValueError('obs.layout 索引不连续：期望 %d，得到 %d' % (cursor, low))
        cursor = high + 1
    if cursor != int(obs['dim']):
        raise ValueError('obs.layout 求和 %d != obs.dim %d' % (cursor, obs['dim']))
    if control['mode'] not in ('joint_position_target', 'joint_velocity_target'):
        raise ValueError('sdk_deploy 只支持 control.mode = joint_position_target / joint_velocity_target')
    if action['kind'] not in ('joint_position', 'joint_velocity'):
        raise ValueError('sdk_deploy 只支持 action.kind = joint_position（绝对位置）/ '
                         'joint_velocity（关节速度）（残差类包请用 sdk_validate）')
    velocity_mode = action['kind'] == 'joint_velocity'
    lower = np.array(d['joint_limits']['lower'], float)
    upper = np.array(d['joint_limits']['upper'], float)
    init = np.array(d['init_pose']['joint_positions'], float)
    if lower.shape != (12,) or upper.shape != (12,) or init.shape != (12,):
        raise ValueError('joint_limits / init_pose 必须是 12 维')
    if not np.all((init >= lower) & (init <= upper)):
        raise ValueError('init_pose 越出 joint_limits')
    urdf = Path(urdf_override) if urdf_override else Path(d.get('urdf', DEFAULT_URDF))
    if not urdf.is_absolute():
        urdf = (Path(__file__).resolve().parents[2] / urdf).resolve()
    if not urdf.is_file():
        raise FileNotFoundError('找不到 URDF（足端 FK 需要）: ' + str(urdf))
    return d, package, path, names, lower, upper, init, urdf, velocity_mode


def prepare(args):
    d, package, deploy_path, names, lower, upper, init, urdf, velocity_mode = load_deploy(args.package,
                                                                                          args.urdf)
    files = {'deploy.yaml': digest(deploy_path), 'policy.onnx': digest(package / 'policy.onnx')}
    if (package / 'README.md').is_file():
        files['README.md'] = digest(package / 'README.md')
    foot_order = list(args.foot_order)
    header = d.get('package', {})
    c = dict(
        model=str(package), names=names, dt=1. / float(d['control']['frequency_hz']), base=0,
        kp=d['control']['stiffness'], kd=d['control']['damping'],
        # 绝对位置动作：target = 0 + 1 * raw，再 clip 到关节限位。
        scale=[1.] * 12, lower=lower.tolist(), upper=upper.tolist(),
        default_joint_pos=init.tolist(),
        action=dict(kind=d['action']['kind'], squash='none', clip=None, scale=[1.] * 12,
                    # 速度目标不是关节角，不能按关节限位裁剪。
                    clip_target_to_limits=not velocity_mode),
        velocity_mode=velocity_mode,
        observation=dict(dim=int(d['obs']['dim']), layout=d['obs']['layout'],
                         conventions=d['conventions'], command=d.get('command')),
        init_root_height_m=float(d['init_pose'].get('root_height_m', 0.27)),
        command_range=d.get('command', {}).get('speed_range_mps'),
        foot_order=foot_order, foot_urdf=str(urdf), foot_urdf_sha256=digest(urdf),
        files=files,
        assumptions=[
            '观测按包内 deploy.yaml 的 obs.layout 组装；本入口不做任何列序假设',
            'root 线速度来自 DDS(sportmodestate)，角速度来自 IMU；真机需自备状态估计',
            '足端位置由仓库 URDF 前向运动学算出（base 系 → yaw 系）',
            '绝对位置动作：target = clip(raw, joint_limits)，不叠加任何参考',
            '指令在 world 系给定（θ_g），local 方向由实测 heading 换算，与训练一致',
        ],
        source=dict(name=header.get('name'), task=header.get('task'),
                    checkpoint_iter=header.get('checkpoint_iter'), export_date=header.get('export_date')),
    )
    args.runtime.parent.mkdir(parents=True, exist_ok=True)
    with args.runtime.open('x') as stream:
        json.dump(c, stream, indent=2, ensure_ascii=False)
    print(json.dumps(dict(status='deploy_prepared', runtime=str(args.runtime), obs_dim=c['observation']['dim'],
                          action=c['action']['kind'], velocity_mode=velocity_mode,
                          dt=c['dt'], kp=c['kp'][:3], kd=c['kd'][:3], joint_order=names,
                          foot_order=foot_order, urdf=str(urdf)), ensure_ascii=False))


class DeployObservation:
    """按 deploy.yaml 的 obs.layout 组装观测，并记录逐控制步的指令跟踪指标。"""

    accepts_sim_state = True  # 声明：sdk_validate.run 可以把仿真状态一并传进 build()

    def __init__(self, config, plan, keyboard=None, arrow=None):
        self.c, self.plan = config, plan
        self.keyboard, self.arrow = keyboard, arrow
        self.dt = float(config['dt'])
        self.sample_dt = self.dt
        self.names = list(config['names'])
        self.init = np.asarray(config['default_joint_pos'], float)
        self.lower, self.upper = np.asarray(config['lower'], float), np.asarray(config['upper'], float)
        spec = config['observation']
        self.dim = int(spec['dim'])
        self.layout = spec['layout']
        # 入参 base_quat 来自 DDS/IMU，永远是 wxyz；deploy.yaml 里的 quaternion 只描述
        # 上游内部的表示（xyzw），不改变我们这一侧的输入约定，仅记录进 runtime 供追溯。
        self.package_quaternion = spec['conventions']['quaternion']
        self.foot_order = list(config['foot_order'])
        self.axes = joint_axes(config['foot_urdf'], self.names)
        self.height_fallback = float(config['init_root_height_m'])
        self.velocity = bool(config.get('velocity_mode'))
        self.rows = []

    def reset(self):
        self.rows = []

    # -- run() 需要的“参考侧”接口：本任务无参考，用常量占位 --------------------
    def times(self, step, offsets):
        return np.zeros(len(offsets))

    def target_reference(self, step):
        # run() 里 target = reference + scale*raw；scale=1 且 reference=0 时 target = raw。
        return np.zeros(12)

    def frame_index(self, step):
        return 0

    def reference_quaternion(self, step):
        return np.array([1., 0., 0., 0.])

    # -- 指令（world 系角度 → yaw 系单位向量）---------------------------------
    def command(self, step):
        if self.keyboard is not None:
            speed, direction_deg = self.keyboard.get()
            return speed, float(direction_deg) * np.pi / 180.
        t = step * self.dt
        speed, direction = self.plan[-1][2], self.plan[-1][3]
        for start, end, item_speed, item_dir in self.plan:
            if t < end:
                speed, direction = item_speed, item_dir
                break
        return speed, float(direction) * np.pi / 180.

    # -- 观测 ------------------------------------------------------------------
    def build(self, *, step, base_quat, omega_body, q, dq, raw, base_pos=None, base_lin_vel_w=None):
        quat = np.asarray(base_quat, float)
        rotation_base = quaternion_matrix(quat)
        yaw = np.arctan2(rotation_base[1, 0], rotation_base[0, 0])
        rotation_yaw = axis_rotation([0., 0., 1.], yaw)
        tilt = rotation_yaw.T @ rotation_base        # base 系 → yaw 系
        q = np.asarray(q, float)
        dq = np.asarray(dq, float)
        command_speed, command_dir = self.command(step)
        local_dir = np.array([np.cos(command_dir - yaw), np.sin(command_dir - yaw)])
        height = self.height_fallback if base_pos is None else float(np.asarray(base_pos, float)[2])
        lin_vel_yaw = (np.zeros(3) if base_lin_vel_w is None
                       else rotation_yaw.T @ np.asarray(base_lin_vel_w, float))
        ang_vel_yaw = tilt @ np.asarray(omega_body, float)

        blocks = {
            'root_height': np.array([height]),
            'root_rot_tan_norm': tan_norm(tilt),
            'root_lin_vel': lin_vel_yaw,
            'root_ang_vel': ang_vel_yaw,
            'joint_velocities': dq,
            'foot_positions_rel_root': self.foot_positions(q, tilt),
            'tar_dir_local': local_dir,
            'tar_speed': np.array([command_speed]),
            'face_dir_local': local_dir.copy(),
        }
        pieces = []
        for item in self.layout:
            name = item['name']
            if name.endswith('_CONST'):
                pieces.append(np.array([1., 0., 0., 0., 0., 1.]))
                continue
            if name in blocks:
                value = np.asarray(blocks[name], float)
                if value.shape != (int(item['size']),):
                    raise ValueError('%s 期望 %d 维，得到 %s' % (name, item['size'], value.shape))
                pieces.append(value)
                continue
            if name.endswith('_rot_tan_norm'):
                # 关节块命名形如 FL_hip_rot_tan_norm；单个关节只需按轴 + 角度构造旋转。
                joint = name[:-len('_rot_tan_norm')] + '_joint'
                rotation = axis_rotation(self.axes[joint], q[self.names.index(joint)])
                pieces.append(tan_norm(rotation))
                continue
            raise ValueError('obs.layout 里有本入口尚未实现的项: ' + name)
        obs = np.concatenate(pieces).astype(np.float32)[None]
        if obs.shape != (1, self.dim) or not np.isfinite(obs).all():
            raise ValueError('观测无效: ' + str(obs.shape))
        raw = np.asarray(raw, float)
        if self.keyboard is not None and self.keyboard.quit:
            raise KeyboardQuit
        if self.arrow is not None:
            self.arrow.update(yaw, command_speed, command_dir, lin_vel_yaw, step * self.dt)
        self.rows.append(dict(t=step * self.dt, command_speed=command_speed,
                              command_dir=command_dir, heading=yaw, height=height,
                              lin_vel_yaw=lin_vel_yaw, q=q,
                              target=raw if self.velocity else np.clip(raw, self.lower, self.upper)))
        return obs

    def foot_positions(self, q, tilt):
        from rl_infra.artifacts.kinematics import forward
        # forward 的 base_pos/base_quat 带时间维：这里只算一帧（base 置于原点 + 单位四元数），
        # 得到的就是 base 系下的足端位置。
        poses = forward(self.c['foot_urdf'], 'base', np.zeros((1, 3)), np.array([[1., 0., 0., 0.]]),
                        self.names, q[None, :])
        out = []
        for leg in self.foot_order:
            link = leg + '_foot'
            if link not in poses:
                raise ValueError('URDF 里没有 ' + link)
            out.extend(tilt @ np.asarray(poses[link][0], float)[0])
        return np.asarray(out)


class KeyboardQuit(Exception):
    """键盘按 q：从控制循环里抛出，交给 run() 收尾（仿真仍由 sdk_validate.run 的 finally 关闭）。"""


def load_runtime(path, plan, keyboard=None, arrow=None):
    """替换 sdk_validate.load_runtime：直接吃 deploy.yaml 包 + runtime.json。"""
    import onnxruntime as ort
    path = Path(path)
    c = json.loads(path.read_text())
    package = Path(c['model'])
    if not package.is_absolute():
        package = (path.parent / package).resolve()
    for name, sha in c['files'].items():
        if digest(package / name) != sha:
            raise ValueError('部署包已变化: ' + name)
    if digest(c['foot_urdf']) != c['foot_urdf_sha256']:
        raise ValueError('URDF 已变化: ' + c['foot_urdf'])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(package / 'policy.onnx'), options,
                                   providers=['CPUExecutionProvider'])
    inputs = session.get_inputs()
    if len(inputs) != 1 or list(inputs[0].shape) != [1, c['observation']['dim']]:
        raise ValueError('ONNX 输入期望 [1,%d]，得到 %s'
                         % (c['observation']['dim'], [(i.name, i.shape) for i in inputs]))
    if list(session.get_outputs()[0].shape) != [1, 12]:
        raise ValueError('ONNX 输出期望 [1,12]，得到 ' + str(session.get_outputs()[0].shape))

    class Policy:
        def get_inputs(self):
            return inputs

        def run(self, _outputs, feed):
            return session.run(None, {'obs': np.asarray(feed['observation_history'], np.float32)})

    r = dict(joint_pos=np.asarray(c['default_joint_pos'], float)[None, :].copy(),
             joint_vel=np.zeros((1, 12)), body_quat_w=np.array([[[1., 0., 0., 0.]]]),
             fps=1. / c['dt'])
    return c, r, Policy(), DeployObservation(c, plan, keyboard=keyboard, arrow=arrow)


def summarize(run_dir, observation, config):
    rows = observation.rows
    if not rows:
        raise SystemExit('没有采到任何控制步：加 --simulate 才会真跑（缺省只做离线预检）')
    file = run_dir / 'command_metrics.csv'
    with file.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['wall_time_s', 'cmd_speed', 'cmd_dir_deg', 'heading_deg', 'height_m',
                         'vx_yaw', 'vy_yaw', 'v_along', 'speed_err', 'target_norm_max'])
        for row in rows:
            direction = np.array([np.cos(row['command_dir']), np.sin(row['command_dir'])])
            along = float(row['lin_vel_yaw'][:2] @ direction)
            writer.writerow([row['t'], row['command_speed'], np.degrees(row['command_dir']),
                             np.degrees(row['heading']), row['height'], row['lin_vel_yaw'][0],
                             row['lin_vel_yaw'][1], along, along - row['command_speed'],
                             float(np.max(np.abs(row['target'])))])
    lower, upper = np.asarray(config['lower']), np.asarray(config['upper'])
    summary = dict(steps=len(rows), seconds=rows[-1]['t'],
                   action_kind='joint_velocity' if observation.velocity else 'joint_position',
                   height_min=float(np.min([row['height'] for row in rows])),
                   height_max=float(np.max([row['height'] for row in rows])),
                   phases=[])
    if observation.velocity:
        peaks = [float(np.max(np.abs(row['target']))) for row in rows]
        summary['velocity_command_peak_mean'] = float(np.mean(peaks))
        summary['velocity_command_peak_max'] = float(np.max(peaks))
    else:
        summary['limit_violations'] = int(sum(np.sum((row['q'] < lower - 1e-6) | (row['q'] > upper + 1e-6))
                                              for row in rows))
    for start, end, speed, direction in observation.plan:
        phase = [row for row in rows if start <= row['t'] < end]
        if not phase:
            continue
        along = [float(row['lin_vel_yaw'][:2] @ np.array([np.cos(row['command_dir']),
                                                         np.sin(row['command_dir'])])) for row in phase]
        heading_err = [wrap(row['heading'] - row['command_dir']) for row in phase]
        summary['phases'].append(dict(start_s=start, end_s=end, cmd_speed=speed, cmd_dir_deg=direction,
                                      mean_speed=float(np.mean(along)),
                                      speed_err=float(np.mean(along) - speed),
                                      heading_err_end_deg=float(np.degrees(heading_err[-1])),
                                      height_mean=float(np.mean([row['height'] for row in phase]))))
    (run_dir / 'command_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print('[deploy] 指令跟踪汇总（%d 控制步 / %.1f s）' % (len(rows), rows[-1]['t']))
    for item in summary['phases']:
        print('  指令 %4.2f m/s @ %6.1f° → 实测 %4.2f m/s（误差 %+5.2f）| 末段朝向误差 %+6.1f° | 高度均值 %.3f'
              % (item['cmd_speed'], item['cmd_dir_deg'], item['mean_speed'], item['speed_err'],
                 item['heading_err_end_deg'], item['height_mean']))
    if observation.velocity:
        detail = '速度命令峰值 均值 %.2f / 最大 %.2f' % (summary['velocity_command_peak_mean'],
                                                        summary['velocity_command_peak_max'])
    else:
        detail = '关节限位越界 %d 次' % summary['limit_violations']
    print('[deploy] 动作=%s；高度 %.3f–%.3f m；%s；明细 %s'
          % (summary['action_kind'], summary['height_min'], summary['height_max'], detail, file))
    return summary


def run(args):
    from rl_infra.cli import sdk_validate
    plan = parse_plan(args.plan)
    runtime_path = args.runtime
    # 包内 PD 是上游仿真值；--kp/--kd 让对照实验不必改包（不写则完全按包内声明）。
    if args.kp is not None or args.kd is not None:
        base = json.loads(args.runtime.read_text())
        if args.kp is not None:
            base['kp'] = [float(args.kp)] * 12
        if args.kd is not None:
            base['kd'] = [float(args.kd)] * 12
        base['pd_override'] = dict(kp=args.kp, kd=args.kd)
        runtime_path = args.runtime.parent / 'runtime_pd_override.json'
        with runtime_path.open('x') as stream:
            json.dump(base, stream, indent=2, ensure_ascii=False)
        print('[deploy] 覆盖 PD：kp=%s kd=%s（写入 %s，原 runtime.json 不改）'
              % (base['kp'][:3], base['kd'][:3], runtime_path.name))
    config = json.loads(runtime_path.read_text())
    speed_limit = (config.get('command_range') or [0., 0.3])[-1]
    keyboard = arrow = None
    # 箭头先起：键盘线程会抢占终端并阻塞在 stdin 读上，之后再 fork Tk 子进程不够稳。
    if args.simulate and args.arrow:
        try:
            arrow = ArrowWindow(speed_limit, scale=args.arrow_scale)
            print('[arrow] 速度箭头窗口已启动（蓝=命令矢量，绿=实测矢量）')
        except Exception as exc:
            print('[arrow] 箭头窗口启动失败，改为无窗口运行：' + str(exc)[:100])
            arrow = None
    if args.simulate and args.keyboard:
        keyboard = KeyboardCommand(plan[0][2], plan[0][3], speed_limit)
        if keyboard.enabled:
            print('[cmd] 键盘速度输入已启用：w/s 调速、a/d 转向、空格停、r 归零、q 结束')
        else:
            print('[cmd] 未检测到 TTY，键盘输入降级为 --plan 脚本指令')
            keyboard = None
    segment = load_runtime(runtime_path, plan, keyboard=keyboard, arrow=arrow)
    sdk_validate.load_runtime = lambda path: segment
    parser = argparse.ArgumentParser(prog='sdk_deploy run', add_help=False)
    sdk_validate.add_run_arguments(parser)
    # 仿真器是外部工具、不在本仓库内：只接受显式指定（--simulator 或环境变量），不留外部默认路径。
    simulator = args.simulator or os.environ.get('SIM2REAL_SIMULATOR')
    if not simulator:
        raise SystemExit('--simulate 需要 unitree_mujoco 可执行文件：'
                         '用 --simulator <path> 或环境变量 SIM2REAL_SIMULATOR 指定')
    ns = parser.parse_args([str(runtime_path), '--simulator', str(simulator)] + list(args.extra))
    ns.dry_run = not args.simulate
    # 绝对位置动作不能走残差斜坡（那会把目标缩放回零附近）；站立目标取包内 nominal（--stand-pose clip）。
    if '--rl-ramp' not in args.extra:
        ns.rl_ramp = 0.
    if '--stand-pose' not in args.extra:
        ns.stand_pose = 'clip'
    ns.shadow_state = True
    if '--duration' not in args.extra:
        ns.duration = plan[-1][1]
    try:
        sdk_validate.run(ns)
    except KeyboardQuit:
        print('\n[cmd] 收到 q，提前结束（仿真与命令流已按原流程收尾）')
    finally:
        if keyboard is not None:
            print()
        if arrow is not None:
            arrow.close()
    if not ns.dry_run:
        summarize(args.runtime.parent, segment[3], json.loads(runtime_path.read_text()))


def metrics(args):
    c = json.loads(args.runtime.read_text())
    print('仿真运行时自动写出 %s/{command_metrics.csv,command_summary.json}；'
          '本命令只回显契约信息。' % args.runtime.parent)
    print('obs_dim=%d dt=%.4f s（%.1f Hz）kp=%s kd=%s' % (
        c['observation']['dim'], c['dt'], 1. / c['dt'], c['kp'][:3], c['kd'][:3]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    a = sub.add_parser('prepare', help='读 deploy.yaml 生成 runtime.json')
    a.add_argument('package', type=Path)
    a.add_argument('--runtime', type=Path, required=True)
    a.add_argument('--urdf', type=Path, help='覆盖 URDF（默认用仓库 assets 里的 Go2）')
    a.add_argument('--foot-order', nargs='+', default=list(DEFAULT_FOOT_ORDER),
                   help='足端位置块的腿序（默认 FR FL RR RL，与 deploy.yaml 声明一致）')
    a.set_defaults(func=prepare)
    b = sub.add_parser('run', help='仿真验证（复用 sdk_validate.run）')
    b.add_argument('runtime', type=Path)
    b.add_argument('--plan', default=DEFAULT_PLAN,
                   help='指令计划 speed:seconds[:dir_deg]，逗号分隔（默认 ' + DEFAULT_PLAN + '）')
    b.add_argument('--simulate', action='store_true', help='真正起 MuJoCo；缺省只做离线预检')
    b.add_argument('--simulator', type=Path)
    b.add_argument('--kp', type=float, help='覆盖全部关节的 KP（对照实验用；缺省按包内声明）')
    b.add_argument('--kd', type=float, help='覆盖全部关节的 KD（对照实验用；缺省按包内声明）')
    b.add_argument('--keyboard', dest='keyboard', action='store_true', default=True,
                   help='仿真时用键盘改速度矢量（w/s 调速 · a/d 转向 · 空格停 · r 归零 · q 结束；默认开）')
    b.add_argument('--no-keyboard', dest='keyboard', action='store_false',
                   help='关闭键盘输入，只用 --plan 的脚本指令')
    b.add_argument('--arrow', dest='arrow', action='store_true', default=True,
                   help='仿真时弹出速度箭头窗口（蓝=命令 · 绿=实测；默认开）')
    b.add_argument('--no-arrow', dest='arrow', action='store_false', help='关闭速度箭头窗口')
    b.add_argument('--arrow-scale', type=float, default=1.0,
                   help='箭头窗口里速度矢量的缩放（默认 1.0 = 指令上限铺满半径）')
    b.set_defaults(func=run)
    d = sub.add_parser('metrics', help='回显 runtime 契约信息')
    d.add_argument('runtime', type=Path)
    d.set_defaults(func=metrics)
    args, extra = parser.parse_known_args(argv)
    args.extra = list(extra)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
