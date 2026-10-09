"""SDK 链路的参考影子：把实测策略机器人和参考幽灵画在同一个 MuJoCo 窗口里。

数据来源是 `sdk_validate run --shadow-state` 写出的两份记录：

- `<run 目录>/shadow_state.json`：每控制步原子覆写的“当前状态”，供实时观看；
- `<run 目录>/shadow_states.csv`：逐帧留档，供事后回放与量化。

参考来自 prepare 阶段写出的 `runtime_reference.npz`，相位直接取记录里的 `frame`，航向用运行端
实际使用的 `align_yaw_rad`，因此幽灵与策略机器人在同一世界坐标系、同一时刻上对齐。本模块只读
这些记录，不发布 DDS 指令、不参与 unitree_mujoco 的物理——它是一面镜子。

一般由 `scripts/onnxplay.sh --show-reference` 自动调用：

    python -m rl_infra.cli.shadow_view RUN_DIR --project-root ROOT          # 实时跟随
    python -m rl_infra.cli.shadow_view RUN_DIR --record                     # 回放留档
    python -m rl_infra.cli.shadow_view RUN_DIR --record --headless-check 1  # 只出量化结果
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np


def load_display_model(project_root, runtime_path, control_dt):
    """按导出包保存的配置加载 MuJoCo 显示模型，并附带参考幽灵。"""
    from omegaconf import OmegaConf
    from rl_infra.backends.mujoco.model import load_model
    folder = Path(json.loads(runtime_path.read_text())['model'])
    saved = OmegaConf.load(folder/'resolved_config.yaml')
    manifest = Path(saved.robot.models.mujoco.asset_manifest)
    if not manifest.is_absolute():
        manifest = Path(project_root)/manifest
    return load_model(manifest, control_dt, reference_ghost=True), manifest


def live_states(path, timeout, grace):
    """实时状态源：文件每次被原子替换就产出一帧；状态流停止后结束迭代。"""
    waiting = time.monotonic()
    last = None
    last_change = waiting
    while True:
        try:
            payload = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            payload = None
        if payload is None:
            if time.monotonic()-waiting > timeout:
                raise TimeoutError(f'no shadow state appeared within {timeout:.0f}s: {path}')
            time.sleep(.05)
            continue
        waiting = time.monotonic()
        if payload.get('step') == last:
            # RL 阶段结束（或记录停止）后不要再让窗口悬在这里。
            if time.monotonic()-last_change > grace:
                return
            time.sleep(.01)
            continue
        last = payload.get('step')
        last_change = time.monotonic()
        yield dict(t=float(payload['t']), frame=int(payload['frame']), step=payload.get('step'),
                   align_yaw_rad=float(payload['align_yaw_rad']), joint_names=list(payload['joint_names']),
                   q=payload['q'], quat=payload['quat'], position=payload.get('position'))


def recorded_states(path, joint_names):
    """留档回放：按 shadow_states.csv 逐帧产出，位置缺失时给 None。"""
    with path.open() as stream:
        for row in csv.DictReader(stream):
            position = [float(row['px']), float(row['py']), float(row['pz'])]
            if not all(math.isfinite(v) for v in position):
                position = None
            yield dict(t=float(row['wall_time_s']), frame=int(row['frame']), step=int(row['step']),
                       align_yaw_rad=float(row['align_yaw_rad']), joint_names=joint_names,
                       q=[float(row[f'q_{n}']) for n in joint_names],
                       quat=[float(row['qw']), float(row['qx']), float(row['qy']), float(row['qz'])],
                       position=position)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir', type=Path,
                        help='sdk_validate run 的目录（含 runtime.json、runtime_reference.npz）')
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--record', action='store_true',
                        help='回放 shadow_states.csv 而不是跟随实时状态')
    parser.add_argument('--replay-speed', type=float, default=1.,
                        help='回放速率倍数（仅 --record 且有窗口时生效）')
    parser.add_argument('--duration', type=float, default=600., help='最长观看时长（秒）')
    parser.add_argument('--timeout', type=float, default=120.,
                        help='等待实时状态出现的最长秒数（RL 阶段才开始写）')
    parser.add_argument('--headless-check', type=float, default=None,
                        help='不开窗口，统计策略-参考偏差并输出 JSON；配合 --record 时统计整段留档')
    parser.add_argument('--follow-rate', type=float, default=60., help='窗口刷新率（Hz）')
    parser.add_argument('--grace', type=float, default=3.0,
                        help='实时状态停止更新多久后结束（秒）')
    parser.add_argument('--no-anchor-xy', dest='anchor_xy', action='store_false',
                        help='不做参考 XY 常值平移，保留参考自带世界原点的基差')
    args = parser.parse_args(argv)
    for value in (args.duration, args.timeout, args.follow_rate, args.grace, args.replay_speed):
        if not math.isfinite(value) or value <= 0:
            parser.error('duration, timeout, follow-rate, grace and replay-speed must be positive finite')
    headless = args.headless_check is not None
    if headless and (not math.isfinite(args.headless_check) or args.headless_check <= 0):
        parser.error('headless-check must be positive finite')

    import mujoco
    from rl_infra.cli.sdk_validate import load_runtime, rotate_reference_by_yaw
    from rl_infra.backends.mujoco.model import apply_reference_ghost

    runtime_path = args.run_dir/'runtime.json'
    live_path = args.run_dir/'shadow_state.json'
    record_path = args.run_dir/'shadow_states.csv'
    if not runtime_path.is_file():
        raise FileNotFoundError(f'runtime.json not found in {args.run_dir}')
    if not args.record and not live_path.is_file() and record_path.is_file():
        args.record = True
        print('[shadow] 没有实时状态文件，改为回放 shadow_states.csv', flush=True)
    if args.record and not record_path.is_file():
        raise FileNotFoundError(f'shadow_states.csv not found in {args.run_dir}')
    c, reference, _policy, _builder = load_runtime(runtime_path)
    (model, data, mapping), _manifest = load_display_model(args.project_root, runtime_path, float(c['dt']))
    base = mapping['base_body_id']
    if model.jnt_type[int(model.body_jntadr[base])] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError('display model base is not a free joint')
    base_qpos = int(model.jnt_qposadr[int(model.body_jntadr[base])])
    model_joints = mapping['joint_names']
    reference_names = reference['body_names'].tolist()
    reference_joint_names = reference['joint_names'].tolist()
    reference_base = int(c['base']) if isinstance(c['base'], int) else reference_names.index(c['base'])
    # 足端对比沿用显示模型清单里的接触点名称，与 mapping['keybody_*'] 同源。
    contacts = list(mapping['keybody_names'])
    reference_feet = [reference_names.index(n) for n in contacts]

    def reference_pose(frame):
        joints = np.asarray(reference['joint_pos'][frame], float)
        order = [reference_joint_names.index(n) for n in model_joints]
        return (joints[order],
                np.asarray(reference['body_pos_w'][frame, reference_base], float),
                np.asarray(reference['body_quat_w'][frame, reference_base], float))

    def feet_points():
        points = []
        for name in contacts:
            i = mapping['keybody_names'].index(name)
            body = mapping['keybody_parent_ids'][i]
            local = np.asarray(mapping['keybody_local_positions'][i], float)
            points.append(data.xpos[body] + data.xmat[body].reshape(3, 3) @ local)
        return np.asarray(points, float)

    source = recorded_states(record_path, c['names']) if args.record \
        else live_states(live_path, args.timeout, args.grace)
    viewer = None
    if not headless:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)
        viewer.cam.distance = 3.0
        viewer.cam.elevation = -20
    aligned = False
    position_source = None
    samples = []
    frame = 0
    align_yaw = None
    xy_anchor = None
    status = 'completed'
    start = time.monotonic()
    last_update = start
    # 留档 + 无窗口时按整段统计，不受 --headless-check 的时长限制。
    limit = None if (args.record and headless) else (args.headless_check if headless else args.duration)
    try:
        while True:
            now = time.monotonic()
            if limit is not None and now-start > limit:
                break
            try:
                payload = next(source)
            except StopIteration:
                status = 'record_end' if args.record else 'live_end'
                break
            except TimeoutError as exc:
                print(f'[shadow] {exc}', flush=True)
                status = 'timeout_no_state'
                break
            last_update = now
            if not aligned:
                # 运行端在 RL 开始时按实测航向旋转了它自己那份参考；镜像必须用同一个角度。
                align_yaw = payload['align_yaw_rad']
                rotate_reference_by_yaw(reference, align_yaw)
                if args.anchor_xy:
                    # 参考自带的世界原点与仿真不同（观测只用体坐标速度与相对高度，绝对 XY 不在契约内），
                    # 只按首帧做一次常值平移，保留参考自己的 XY 运动；Z 不平移，高度差照旧可见。
                    measured = payload['position']
                    if measured is None:
                        print('[shadow] 记录里没有基座位置，跳过 XY 平移（脚端指标会含常值基差）', flush=True)
                    else:
                        ref_xy = np.asarray(reference['body_pos_w'][payload['frame'], reference_base], float)
                        xy_anchor = np.asarray(measured, float) - ref_xy
                        xy_anchor[2] = 0.
                        reference['body_pos_w'][..., :2] += xy_anchor[:2]
                aligned = True
                print(f'[shadow] 参考已对齐：航向 {math.degrees(align_yaw):+.2f} deg'
                      + (f'，XY 平移 {np.linalg.norm(xy_anchor[:2]):.3f} m' if xy_anchor is not None else ''),
                      flush=True)
            frame = payload['frame'] % len(reference['joint_pos'])
            q = np.asarray(payload['q'], float)
            order = [payload['joint_names'].index(n) for n in model_joints]
            quat = np.asarray(payload['quat'], float)
            if not (np.isfinite(q).all() and np.isfinite(quat).all()) or np.linalg.norm(quat) < 1e-6:
                raise ValueError('non-finite policy state in shadow record')
            quat = quat/np.linalg.norm(quat)
            ref_joints, ref_pos, ref_quat = reference_pose(frame)
            position = payload['position']
            if position is None:
                position = ref_pos
                if position_source is None:
                    position_source = 'reference'
                    print('[shadow] 记录里没有 rt/sportmodestate 位置：策略机器人按参考位置摆放，'
                          '只能看姿态与关节差异', flush=True)
            else:
                if position_source is None: position_source = 'sportmodestate'
            data.qpos[base_qpos:base_qpos+3] = np.asarray(position, float)
            data.qpos[base_qpos+3:base_qpos+7] = quat
            data.qpos[mapping['qpos_indices']] = q[order]
            mujoco.mj_forward(model, data)
            apply_reference_ghost(model, data, mapping['ghost'], ref_joints, ref_pos, ref_quat)
            if headless:
                ref_feet = np.asarray([reference['body_pos_w'][frame, i] for i in reference_feet], float)
                error = np.linalg.norm(feet_points()-ref_feet, axis=-1)
                samples.append((float(np.sqrt(np.mean((q[order]-ref_joints)**2))),
                                float(np.sqrt(np.mean(error**2))), float(error.max())))
            elif viewer is not None:
                viewer.sync()
                if not viewer.is_running():
                    status = 'viewer_closed'
                    break
            if args.record and viewer is not None:
                time.sleep(payload_tick_delay(args.replay_speed))
            else:
                time.sleep(1./args.follow_rate)
    except BaseException:
        close_viewer(viewer)
        raise
    result = dict(status=status, run_dir=str(args.run_dir), source='record' if args.record else 'live',
                  samples=len(samples), reference_frame=frame, position_source=position_source,
                  align_yaw_rad=align_yaw,
                  xy_anchor_m=None if xy_anchor is None else float(np.linalg.norm(xy_anchor[:2])),
                  note='joint_rms 与运行端 sdk_metrics.csv 同名口径（相位取记录 frame，相差不超过'
                       '一个控制步）；foot 指标是模型接触点与参考足端 body 原点的偏差（趋势量，'
                       '不作验收阈值）')
    if samples:
        result['joint_rms_rad'] = float(np.mean([s[0] for s in samples]))
        result['foot_proxy_rms_m'] = float(np.mean([s[1] for s in samples]))
        result['worst_foot_m'] = float(max(s[2] for s in samples))
        result['all_feet_within_2cm_fraction'] = float(np.mean([s[2] <= 0.02 for s in samples]))
    # 先出结果并冲刷，再关窗：部分 GL 栈在销毁窗口时会直接崩，不能让它带走已经算好的结果。
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    sys.stdout.flush()
    close_viewer(viewer)
    return 0 if status in ('completed', 'viewer_closed', 'record_end', 'live_end') else 2


def close_viewer(viewer):
    if viewer is not None:
        try:
            viewer.close()
        except Exception:
            pass


def payload_tick_delay(replay_speed):
    """留档与实时记录的公共控制周期（50 Hz），按倍数缩放。"""
    return 0.02/replay_speed


if __name__ == '__main__':
    code = main()
    # 本机 GL 栈在解释器退出销毁窗口时可能段错误；结果已经输出并冲刷，直接退出以免带走退出码。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
