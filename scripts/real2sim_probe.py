#!/usr/bin/env python3
"""real2sim 预演：在"已知被动参数"的仿真里验证辨识方法本身（离线，不需要机器人）。

存在意义：辨识方法（静平衡零位、等速扫描摩擦）在实机上是"没有真值"的。先在仿真里把
被动参数当已知量注入，再用同一套方法反推，才能知道：

  1. 方法能不能还原真值（可辨识性）；
  2. 各项陷阱各自贡献多大误差（Kp 声明误差、保持时长、dq 残留、τ 读取精度）；
  3. 实机实验需要什么规格（速度点、段长、方向对称）。

实验一  静平衡（不同 Kp）
  与实机 joint_zero 同一件事：PD 保持在参考姿态，读 q 与 tau，算
      offset = q - reference          (姿势相关)
      zero   = offset + tau / Kp      (应只与编码器零位有关)
  检验：两组 Kp 的 zero 是否重合；并单独量化"声明的 Kp 与真实 Kp 差 eps"带来的偏差。

实验二  等速扫描（基座固定 = 实机用吊带吊起的等价物）
  单关节以恒定速度 v 正/反各走一遍，取稳态 tau。对称平均消掉重力：
      (tau(+v) - tau(-v)) / 2 = tau_c + b * v
  线性拟合 -> 截距 = 库仑 frictionloss，斜率 = 黏性 damping。

用法：
  /home/donquiheto/miniconda3/envs/m2kdr/bin/python scripts/real2sim_probe.py
  ... --model assets/robots/go2/mujoco_training/model.xml
  ... --frictionloss 0.2 --damping 0.1 --armature 0.01   # 注入的"真值"
  ... --output outputs/real2sim/sim_probe
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "assets/robots/go2/mujoco_training/model.xml"
DEFAULT_REF = "outputs/real/onnxreal_iMto4tEp/runtime_reference.npz"

JOINTS = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]
# 关节类型 -> 注入值（hip/thigh 与 calf 分开，和导出配置的 armature 分组一致）
KIND = {j: ("calf" if j.endswith("calf_joint") else "hip" if j.endswith("hip_joint") else "thigh")
        for j in JOINTS}

# --dump-csv 的列名与实机 src/sim2real/cli/joint_sweep.py 的 CSV 逐字相同：
# 仿真与实机产出同格式文件，同一套离线拟合器吃两边数据。
DUMP_COLS = (['time', 'round', 'phase', 'joint', 'speed_cmd', 'sign', 't_seg', 'kp', 'kd',
              'cmd_q', 'q_err_others_max', 'volt', 'temp_max', 'foot_force_total']
             + [f'{f}_{n}' for f in ('q', 'dq', 'tau') for n in JOINTS]
             + [f'foot_force_{i}' for i in range(4)])


def load_reference(path: str) -> dict[str, float]:
    """参考姿态（实机标定用的同一份 reference 首帧），按 MJCF 关节名对齐。"""
    fb = {"hip_joint": 0.0, "thigh_joint": 0.78, "calf_joint": -1.43}
    p = ROOT / path
    if not p.exists():
        print(f"[ref] {path} 不存在，回退到常量站姿 {fb}")
        return {j: fb[KIND[j] + "_joint"] for j in JOINTS}
    z = np.load(p, allow_pickle=False)
    names = [str(s) for s in z["joint_names"]]
    q0 = np.asarray(z["joint_pos"], dtype=np.float64)[0]
    lut = {n: float(v) for n, v in zip(names, q0)}
    ref, missing = {}, []
    for j in JOINTS:
        if j in lut:
            ref[j] = lut[j]
        else:  # 名称大小写/前后缀差异
            hit = [n for n in names if n.lower().replace("_joint", "") == j.lower().replace("_joint", "")]
            if hit:
                ref[j] = lut[hit[0]]
            else:
                missing.append(j)
                ref[j] = fb[KIND[j] + "_joint"]
    print(f"[ref] {path}: 用 {len(JOINTS) - len(missing)}/{len(JOINTS)} 个关节"
          + (f"；未匹配 {missing} 用常量站姿" if missing else ""))
    return ref


def build_model(model_path: str, frictionloss: float, damping: float, armature: float,
                fix_base: bool, timestep: float):
    """载入 MJCF；把被动参数从 XML 的 0 覆盖成注入的"真值"。

    fix_base=True 时去掉 freejoint 并移掉地面：基座焊死 + 腿悬空 =
    实机"吊带把机器人吊起、关节自由"的等价物。这样才能对单关节做等速扫描而
    不会踩在地上（否则足端被地面挡住，扭矩立刻饱和，读不到摩擦）。
    """
    import mujoco

    text = (ROOT / model_path).read_text()
    if fix_base:
        text, n = re.subn(r"\s*<freejoint\s*/>", "", text)
        assert n == 1, f"没找到 freejoint（替换 {n} 次）"
        text, n = re.subn(r"\s*<geom name=\"floor\"[^>]*/>", "", text)
        assert n == 1, f"没找到 floor geom（替换 {n} 次）"
        tmp = tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False)
        tmp.write(text)
        tmp.close()
        model = mujoco.MjModel.from_xml_path(tmp.name)
        os.unlink(tmp.name)
    else:
        model = mujoco.MjModel.from_xml_path(str(ROOT / model_path))

    model.opt.timestep = timestep
    fl, dp = parse_passive(frictionloss), parse_passive(damping)
    for j in JOINTS:
        dof = model.joint(j).dofadr[0]
        model.dof_armature[dof] = armature if KIND[j] != "calf" else armature if armature == 0 else 2 * armature
        model.dof_damping[dof] = dp[KIND[j]]
        model.dof_frictionloss[dof] = fl[KIND[j]]
    return model


def parse_passive(value):
    """把被动参数解析成 {hip/thigh/calf: float}。

    接受三种写法：
      - 标量 0.2                  -> 三个部位同值
      - "calf=0.9,thigh=0.15,hip=0.25"（实机辨识结果就是**按部位分档**的）
      - 已经是解析好的 dict       -> 原样返回（幂等）
    """
    if isinstance(value, dict):
        return {k: float(value[k]) for k in ("hip", "thigh", "calf")}
    if isinstance(value, (int, float)):
        return {k: float(value) for k in ("hip", "thigh", "calf")}
    out, text = {}, str(value)
    if "=" not in text:
        return {k: float(text) for k in ("hip", "thigh", "calf")}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        key, _, val = item.partition("=")
        key = key.strip().lower().replace("_joint", "")
        if key not in ("hip", "thigh", "calf"):
            raise ValueError(f"未知部位 {key}（只支持 hip/thigh/calf）")
        out[key] = float(val)
    missing = {"hip", "thigh", "calf"} - set(out)
    if missing:
        raise ValueError(f"缺部位 {sorted(missing)}：要么给标量，要么三个都给")
    return out


def set_pose(model, data, ref: dict[str, float], base_z: float, yaw: float = 0.0):
    import mujoco
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, base_z]
    data.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    for j in JOINTS:
        data.qpos[model.joint(j).qposadr[0]] = ref[j]
    mujoco.mj_forward(model, data)


def foot_min_z(model, data) -> float:
    import mujoco
    lo = np.inf
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "foot" in name or "calf" in name:
            pass
    for b in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if "foot" in name.lower():
            for g in range(model.ngeom):
                if model.geom_bodyid[g] == b:
                    lo = min(lo, data.geom_xpos[g][2] - model.geom_size[g][0])
    return float(lo)


def place_on_ground(model, data, ref, base_z0=None):
    """把基座高度调到"最低足底刚好贴地"，站位姿态即参考姿态。"""
    z = 0.345 if base_z0 is None else base_z0
    for _ in range(6):
        set_pose(model, data, ref, z)
        lo = foot_min_z(model, data)
        if not np.isfinite(lo):
            break
        if abs(lo) < 1e-5:
            break
        z -= lo
    set_pose(model, data, ref, z)
    return z


def pd_hold(model, data, q_target, kp, kd, duration, settle, tau_quant=None):
    """PD 保持 q_target 一段时间，返回稳态窗口内的 (q, dq, tau_cmd, extra)。"""
    import mujoco
    n = int(round(duration / model.opt.timestep))
    i0 = int(round(settle / model.opt.timestep))
    qs, dqs, taus = [], [], []
    for k in range(n):
        q = np.array([data.qpos[model.joint(j).qposadr[0]] for j in JOINTS])
        dq = np.array([data.qvel[model.joint(j).dofadr[0]] for j in JOINTS])
        tau = np.clip(kp * (q_target - q) - kd * dq, -23.7, 23.7)
        if tau_quant:
            tau = np.round(tau / tau_quant) * tau_quant
        for i, j in enumerate(JOINTS):
            data.ctrl[model.actuator(j).id] = tau[i]
        mujoco.mj_step(model, data)
        if k >= i0:
            qs.append(q)
            dqs.append(dq)
            taus.append(tau)
    return (np.median(np.array(qs), axis=0), np.median(np.array(dqs), axis=0),
            np.median(np.array(taus), axis=0))


def exp1_hold(model_path, ref, args):
    """实验一：静平衡，检验 zero 的 Kp 不变性 + Kp 声明误差的量级。"""
    out = {}
    for tag, kp, kd in (("A", args.kp_a, args.kd_a), ("B", args.kp_b, args.kd_b)):
        model = build_model(model_path, args.frictionloss, args.damping, args.armature,
                            fix_base=False, timestep=1.0 / args.rate)
        import mujoco
        data = mujoco.MjData(model)
        z = place_on_ground(model, data, ref)
        q_t = np.array([ref[j] for j in JOINTS])
        # 先让它自己沉降一小会儿再统计（模拟实机"过渡完成后再录"）
        q, dq, tau = pd_hold(model, data, q_t, kp, kd, args.hold, args.settle)
        base = data.qpos[2]
        ff = np.zeros(4)
        out[tag] = dict(kp=kp, kd=kd, base_z=float(base), q=q, dq=dq, tau=tau,
                        ncon=int(data.ncon), foot_min_z=foot_min_z(model, data))
        print(f"[exp1/{tag}] Kp={kp:.0f} Kd={kd:.1f} 基座 z={base:.3f}m 接触数={data.ncon} "
              f"|dq|max={np.abs(dq).max():.4f} |tau|max={np.abs(tau).max():.2f}Nm base漂移={base - z:+.4f}m")
    return out


def exp2_sweep(model_path, ref, args, dump=None):
    """实验二：等速扫描，用 ±v 对称平均反推 frictionloss / damping。

    基座焊死 + 无地面（腿悬空）= 实机"吊带吊起后单手扫关节"的等价物。

    关键设计：正/反两趟必须**走同一段姿态区间、以同一姿态为中心、往返方向相反**。
    这样两趟采到的重力力矩集合完全相同，对称相减才能把重力彻底消掉；
    若让两趟各自从参考点朝一个方向走，两趟落在不同姿态上，重力残差会直接
    污染截距（上一版就是这样错的，thigh 截距被抬到 0.51）。
    """
    import mujoco
    model = build_model(model_path, args.frictionloss, args.damping, args.armature,
                        fix_base=True, timestep=1.0 / args.rate)
    data = mujoco.MjData(model)
    sweep = [j for j in args.sweep_joints.split(",") if j]
    res = {}
    for j in sweep:
        jid = model.joint(j).id
        lo, hi = model.jnt_range[jid]
        q0 = ref[j]
        # 两侧都要有余量，行程才是中心对称的
        travel = min(args.travel, max(hi - q0 - 0.05, 0.0), max(q0 - lo - 0.05, 0.0))
        if travel <= 1e-3:
            print(f"[exp2] {j}: 行程不足，跳过")
            continue
        rows = []
        dt = model.opt.timestep
        qa, dof = model.joint(j).qposadr[0], model.joint(j).dofadr[0]

        def step_cmd(cmd_q, kd):
            """把第 i 个关节指令设为 cmd_q（其余保持参考），走一步，返回指令力矩与全状态。

            用**已知的非零 Kd**：Kd=0 时摩擦约束会抖振（实测 dq 标准差可达 2 rad/s），
            读数完全不可用。Kd 项在稳态下本来就被负载平衡掉（tau_cmd == 负载力矩），
            所以不需要额外扣除；实机上同样如此（Kd 用正常值即可）。
            """
            q_t = np.array([ref[k] for k in JOINTS])
            q_t[i] = cmd_q
            q = np.array([data.qpos[model.joint(kk).qposadr[0]] for kk in JOINTS])
            dq = np.array([data.qvel[model.joint(kk).dofadr[0]] for kk in JOINTS])
            tau = np.clip(args.sweep_kp * (q_t - q) - kd * dq, -23.7, 23.7)
            for m2, jj in enumerate(JOINTS):
                data.ctrl[model.actuator(jj).id] = tau[m2]
            mujoco.mj_step(model, data)
            return float(tau[i]), q, dq, tau

        # 每个速度点可跑两遍：正常 Kd（sweep）与放大 Kd（scale）。
        # scale 段用于标定 Kp：交付力矩恒等于负载（Δτ≈0），Kd 变化落在位置误差上
        # （Δerr = ΔKd·dq/Kp）。它**不能**标定 τ 的读取尺度 —— 这条正是本次预演证伪的。
        variants = [("sweep", args.sweep_kd)]
        if args.scale_kd != args.sweep_kd:
            variants.append(("scale", args.scale_kd))

        for v in args.speeds:
            if v <= 0:
                continue
            for sign in (+1, -1):
                for phase, kd in variants:
                    if phase == "scale" and v not in args.scale_speeds:
                        continue
                    set_pose(model, data, ref, 0.345)
                    i = JOINTS.index(j)
                    q_start = q0 - sign * travel / 2.0
                    # 阶段 0：从"当前姿态"以低速平滑走到区间起点（避免阶跃暂态污染读数）
                    cmd = float(data.qpos[qa])
                    for _ in range(int(60.0 / dt)):          # 上限 60s，防死循环
                        if sign * (cmd - q_start) >= 0:
                            break
                        cmd += sign * args.v_pre * dt
                        step_cmd(min(cmd, q_start) if sign > 0 else max(cmd, q_start), kd)
                    # 阶段 1：在起点静置，等暂态衰减
                    for _ in range(max(int(round(args.settle_pre / dt)), 1)):
                        step_cmd(q_start, kd)
                    # 阶段 2：恒速测量段
                    n = int(round((travel / v) / dt))
                    warm = max(int(round(args.warm / dt)), 1)
                    acc = []
                    for k in range(n):
                        tau_i, q_all, dq_all, tau_all = step_cmd(q_start + sign * v * (k * dt), kd)
                        if k >= warm:
                            acc.append((data.qpos[qa], data.qvel[dof], tau_i))
                        if dump is not None and k % max(int(round(args.rate / args.dump_rate)), 1) == 0:
                            cmd_q = q_start + sign * v * (k * dt)
                            others = float(np.max(np.abs(np.delete(q_all, i) - [ref[x] for x in JOINTS if x != j])))
                            dump.append([f"{k * dt:.6f}", 1, phase, j, f"{v:g}", sign,
                                         f"{k * dt:.6f}", f"{args.sweep_kp:g}", f"{kd:g}",
                                         f"{cmd_q:.6f}", f"{others:.6f}", '0', '0', '0']
                                        + [f"{float(x):.6f}" for x in q_all]
                                        + [f"{float(x):.6f}" for x in dq_all]
                                        + [f"{float(x):.6f}" for x in tau_all]
                                        + ['0', '0', '0', '0'])
                    acc = np.array(acc)
                    # 中位数：对同一区间同样中心对称（=区间中点的值），但抗尖峰，比均值稳
                    tau_m, dq_m = float(np.median(acc[:, 2])), float(np.median(acc[:, 1]))
                    rows.append(dict(v=sign * v, travel=travel, phase=phase, kd=kd,
                                     q_mean=float(acc[:, 0].mean()),
                                     dq_mean=dq_m, dq_std=float(acc[:, 1].std()),
                                     tau_mean=tau_m, tau_std=float(acc[:, 2].std()),
                                     tau_sat=bool(np.abs(tau_m) > 23.0),
                                     speed_ok=bool(abs(abs(dq_m) - v) < 0.10 * v + 0.01)))
        res[j] = rows
        print(f"[exp2] {j}: " + " | ".join(
            f"{r['phase'][0]}v={r['v']:+.2f} dq={r['dq_mean']:+.3f}±{r['dq_std']:.3f}"
            f"{'' if r['speed_ok'] else '✗未跟上'} "
            f"tau={r['tau_mean']:+.3f}±{r['tau_std']:.3f}{' SAT' if r['tau_sat'] else ''}"
            for r in rows))
    return res, dump


def _pd_run(model, data, ref, joint_index, cmd_fn, steps, dt, kp, kd, delay_steps):
    """通用闭环：cmd_fn(t) 给被扫关节的指令，其余保持 ref；**施加力矩**延迟 delay_steps 步。

    延迟必须加在"施加的力矩"上（actuation delay），才是"命令晚到执行"的模型：
    PD 按当前实测算力矩，但这份力矩要等 delay_steps 步之后才真正加到关节上。
    若把延迟加在"观测回看"上，目标一跳变力矩立刻变，运动起始**不会**被推迟 ——
    阶跃法就永远读不出延迟（第一版就是这么错的，注入 0~20ms 全读成 4.0ms）。
    """
    import mujoco
    taus = []
    out = []
    for k in range(steps):
        q = np.array([data.qpos[model.joint(j).qposadr[0]] for j in JOINTS])
        dq = np.array([data.qvel[model.joint(j).dofadr[0]] for j in JOINTS])
        q_t = np.array([ref[x] for x in JOINTS])
        if joint_index is not None:
            q_t[joint_index] = cmd_fn(k * dt)
        taus.append(np.clip(kp * (q_t - q) - kd * dq, -23.7, 23.7))
        tau_apply = taus[-1 - delay_steps] if len(taus) > delay_steps else taus[0]
        for m, jj in enumerate(JOINTS):
            data.ctrl[model.actuator(jj).id] = tau_apply[m]
        mujoco.mj_step(model, data)
        out.append((k * dt, q, dq, tau_apply))
    return out


def exp3_delay(model_path, ref, args):
    """实验三：延时辨识（注入已知真值）+ 延时对辨识的影响。

    三个问题分别对应三组小实验：
      E3a 阶跃法能不能量出已知延迟（给出偏差 = 该方法的系统偏差）
      E3b 相位法 d_eq(ω) 在 2/5/10Hz 上是否恒定（区分纯延迟 vs 低通）
      E3c/E3d 注入延迟后，零位与摩擦辨识是否被污染（检验"静平衡/等速对延迟免疫"）
    """
    import mujoco
    dt = 1.0 / args.rate
    model = build_model(model_path, args.frictionloss, args.damping, args.armature,
                        fix_base=True, timestep=dt)
    data = mujoco.MjData(model)
    j = args.sweep_joints.split(",")[0]
    i = JOINTS.index(j)
    q0 = ref[j]
    res = {"joint": j, "injected_ms": args.delay_inject_ms, "step": [], "phase": [],
           "static": {}, "constant_velocity": {}}

    # ---- E3a 阶跃法：注入不同已知延迟，看"首次可检测运动"能否还原 ----
    print("\n== E3a 阶跃法：注入已知延迟 -> 反推延迟 ==")
    for d_ms in args.delay_list:
        n = int(round((d_ms / 1e3) / dt))
        set_pose(model, data, ref, 0.345)
        t_step = 1.0                     # 先让它垂荡稳住，再打阶跃
        rec = _pd_run(model, data, ref, i,
                      lambda t: q0 + (args.step_amp if t >= t_step else 0.0),
                      int(round(2.2 / dt)), dt, args.sweep_kp, args.sweep_kd, n)
        pre = [float(x[1][i]) for x in rec if t_step - 0.25 <= x[0] < t_step]
        base = float(np.median(pre)) if pre else float(rec[0][1][i])
        after = [(x[0], float(x[1][i])) for x in rec if x[0] >= t_step]
        thresh = max(args.step_thresh, 5 * float(np.std(pre)) if pre else args.step_thresh)
        first = None
        for k in range(max(len(after) - 2, 0)):     # 连续 3 帧超阈值才算检出
            if all(abs(after[k + j][1] - base) > thresh for j in range(3)):
                first = after[k][0] - t_step
                break
        est = (first * 1e3) if first is not None else float('nan')
        res["step"].append(dict(injected_ms=d_ms, estimate_ms=est, bias_ms=est - d_ms,
                                thresh=thresh))
        print("  注入 %5.1f ms -> 阶跃法读出 %6.1f ms（偏差 %+6.1f ms，阈值 %.4f rad）%s" % (
            d_ms, est, est - d_ms, thresh,
            "" if first is not None else "  ← 未检出"))
    biases = [s["bias_ms"] for s in res["step"] if np.isfinite(s["bias_ms"])]
    if biases:
        print("  阶跃法偏置: 中位 %+.1f ms —— 它量的是【纯延迟 + 惯性上升时间】，" % np.median(biases))
        print("             上升时间有闭式解 sqrt(2*J*theta/(Kp*amp))：改幅度/阈值都会按它变，")
        print("             所以减掉上升时间才是延迟，或直接用两次测量的差（偏置自动抵消）。")

    # ---- E3b 相位法：d_eq(ω) = -φ/ω，看它随频率是否恒定 ----
    print(f"\n== E3b 相位法：注入 {args.delay_inject_ms:g} ms，看 d_eq(ω) 是否恒定 ==")
    n_inj = int(round((args.delay_inject_ms / 1e3) / dt))
    for f in args.freqs:
        w = 2 * np.pi * f
        cycles = 10
        steps = int(round(cycles / f / dt))
        set_pose(model, data, ref, 0.345)
        rec = _pd_run(model, data, ref, i,
                      lambda t: q0 + args.sine_amp * np.sin(w * t), steps, dt,
                      args.sweep_kp, args.sweep_kd, n_inj)
        t = np.array([x[0] for x in rec])
        cmd = np.array([q0 + args.sine_amp * np.sin(w * tt) for tt in t])
        meas = np.array([float(x[1][i]) for x in rec])
        keep = t >= t[0] + (cycles - 6) / f        # 丢开头几个周期，取稳态
        tt, aa, bb = t[keep], cmd[keep] - cmd[keep].mean(), meas[keep] - meas[keep].mean()
        # 在同一频率上投影求相位（比整段互相关稳，不受别的最低点干扰）
        pa = np.arctan2(np.sum(aa * np.cos(w * tt)), np.sum(aa * np.sin(w * tt)))
        pb = np.arctan2(np.sum(bb * np.cos(w * tt)), np.sum(bb * np.sin(w * tt)))
        lag = float(np.angle(np.exp(1j * (pa - pb))))   # >0 表示实测滞后
        d_eq = lag / w
        gain = float(np.sqrt(np.sum(bb ** 2) / max(np.sum(aa ** 2), 1e-12)))
        res["phase"].append(dict(f_hz=f, phase_deg=float(np.degrees(lag)),
                                 d_eq_ms=float(d_eq * 1e3), gain=gain))
        print("  f=%4.1f Hz  相位滞后 %+7.2f deg  等效时延 d_eq=%+7.2f ms  增益 %.3f" % (
            f, np.degrees(lag), d_eq * 1e3, gain))
    low = [p["d_eq_ms"] for p in res["phase"] if p["f_hz"] <= 2.0]
    if low:
        print("  低频段(≤2Hz) d_eq %.1f~%.1f ms，跨度 %.1f ms（注入真值 %.1f ms）→ %s" % (
            min(low), max(low), max(low) - min(low), args.delay_inject_ms,
            "跨度小 = 纯延迟，d_eq 可直接当延迟用" if max(low) - min(low) < 3
            else "跨度大 = 混有低通/带宽成分，不能只报一个延迟数"))
    bad = [p["f_hz"] for p in res["phase"] if abs(p["gain"] - 1.0) > 0.15]
    if bad:
        print("  ⚠ 增益偏离 1 的频率 %s Hz：已进入共振区，这些点的相位不可用（实机同理）" % bad)

    # ---- E3b' 正确做法：把 (增益, 相位) 一起拟合，分离"伺服自身滞后"与"纯延迟" ----
    # 只报 d_eq 会被伺服自身相位淹没（低频 d_eq 虚高）。给定延迟 d，模型对 J、b 是
    # **线性**的：1/(T·e^{jωd}) = (J(jω)²+(b+Kd)(jω)+Kp)/(Kp+Kd(jω))，
    # 所以对 d 做一维网格 + 线性最小二乘，就能把 J、b、d 三者分开。
    freqs = np.array([p["f_hz"] for p in res["phase"]])
    T = np.array([p["gain"] for p in res["phase"]]) * np.exp(
        -1j * np.radians([p["phase_deg"] for p in res["phase"]]))
    w = 2 * np.pi * freqs
    s = 1j * w
    kp, kd = args.sweep_kp, args.sweep_kd
    den = kp + kd * s
    best = None
    for d_try in np.arange(0.0, 0.0505, 0.0005):
        A = np.vstack([(s ** 2 / den), (s / den)]).T
        y = np.exp(1j * w * d_try) / T - kp / den
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        Jt, bt = float(coef[0].real), float(coef[1].real) - kd
        if Jt <= 0 or bt < -1.0:      # 非物理解直接丢掉
            continue
        pred = (kp + kd * s) / (Jt * s ** 2 + (bt + kd) * s + kp) * np.exp(-1j * w * d_try)
        err = float(np.sum(np.abs(pred - T) ** 2))
        if best is None or err < best["err"]:
            best = dict(d_ms=d_try * 1e3, J=Jt, b=bt, err=err, resid=float(np.sqrt(err / len(T))))
    if best:
        res["joint_fit"] = best
        print("  == 联合拟合 A：J、b、d 全自由 ==")
        print("     辨识延迟 %+.2f ms（注入真值 %.1f ms，偏差 %+.2f ms）" % (
            best["d_ms"], args.delay_inject_ms, best["d_ms"] - args.delay_inject_ms))
        print("     被控对象 J=%.4f kg·m²  b=%.4f N·m·s/rad  残差 %.4f" % (
            best["J"], best["b"], best["resid"]))
    # 联合拟合 B：把黏性一项用**已知量**固定（关节阻尼 + Kd）。阻尼正好是上一个实验
    # 辨识出来的 b -- 两项实验在这里互锁。若 A 失败而 B 成功，就说明延迟的可辨识性
    # 取决于"黏性是否已知"，而不是相位法本身。
    dp_inj = parse_passive(args.damping)[KIND[j]]
    b_fix = dp_inj + kd
    bestB = None
    for d_try in np.arange(0.0, 0.0505, 0.0005):
        Y = np.exp(1j * w * d_try) / T * den - (b_fix + kd) * s - kp
        Jt = float(np.sum(np.conj(s ** 2) * Y).real / max(np.sum(np.abs(s ** 2) ** 2), 1e-12))
        if Jt <= 0:
            continue
        pred = (kp + kd * s) / (Jt * s ** 2 + (b_fix + kd) * s + kp) * np.exp(-1j * w * d_try)
        err = float(np.sum(np.abs(pred - T) ** 2))
        if bestB is None or err < bestB["err"]:
            bestB = dict(d_ms=d_try * 1e3, J=Jt, b=b_fix, err=err,
                         resid=float(np.sqrt(err / len(T))))
    if bestB:
        res["joint_fit_b_fixed"] = bestB
        print("  == 联合拟合 B：b 固定在 %.4f（已知：关节阻尼 %.3f + Kd %.3f）==" % (b_fix, dp_inj, kd))
        print("     辨识延迟 %+.2f ms（注入真值 %.1f ms，偏差 %+.2f ms）  J=%.4f  残差 %.4f" % (
            bestB["d_ms"], args.delay_inject_ms, bestB["d_ms"] - args.delay_inject_ms,
            bestB["J"], bestB["resid"]))

    # ---- E3c 静平衡：注入延迟是否污染 zero ----
    print("\n== E3c 延迟对零位辨识的影响（Kp=60 静平衡）==")
    for d_ms in (0.0, args.delay_inject_ms):
        n = int(round((d_ms / 1e3) / dt))
        set_pose(model, data, ref, 0.345)
        rec = _pd_run(model, data, ref, None, None, int(round(4.0 / dt)), dt,
                      args.kp_a, args.kd_a, n)
        tail = rec[int(len(rec) * 0.5):]
        q = np.median([x[1] for x in tail], axis=0)
        tau = np.median([x[3] for x in tail], axis=0)
        zero = (q - np.array([ref[x] for x in JOINTS])) + tau / args.kp_a
        res["static"][f"{d_ms:g}ms"] = dict(q=q.tolist(), tau=tau.tolist(), zero=zero.tolist())
        print("  延迟 %5.1f ms: |dq|max %.4f  扫关节 zero=%+.5f rad  全关节 |zero|中位 %.5f rad" % (
            d_ms, np.abs(np.median([x[2] for x in tail], axis=0)).max(),
            zero[i], np.median(np.abs(zero))))
    z0 = np.array(res["static"]["0ms"]["zero"])
    zd = np.array(res["static"][f"{args.delay_inject_ms:g}ms"]["zero"])
    print("  Δzero = %+.5f rad (%.2f deg) → %s" % (
        (zd - z0)[i], np.degrees(abs(zd - z0)[i]),
        "静平衡对延迟免疫" if np.degrees(np.abs(zd - z0).max()) < 0.2 else "延迟污染了零位！"))

    # ---- E3d 等速段：注入延迟是否污染摩擦辨识 ----
    print("\n== E3d 延迟对摩擦辨识的影响（v=0.5 等速段）==")
    v = 0.5
    travel = min(args.travel, max(float(model.jnt_range[model.joint(j).id][1]) - q0 - 0.05, 0.0),
                 max(q0 - float(model.jnt_range[model.joint(j).id][0]) - 0.05, 0.0))
    for d_ms in (0.0, args.delay_inject_ms):
        n = int(round((d_ms / 1e3) / dt))
        for sign in (+1, -1):
            set_pose(model, data, ref, 0.345)
            q_start = q0 - sign * travel / 2.0
            rec = _pd_run(model, data, ref, i,
                          lambda t: q_start + sign * v * t, int(round((travel / v) / dt)),
                          dt, args.sweep_kp, args.sweep_kd, n)
            tail = rec[int(len(rec) * 0.5):]
            tau_m = float(np.median([x[3][i] for x in tail]))
            dq_m = float(np.median([x[2][i] for x in tail]))
            res["constant_velocity"].setdefault(f"{d_ms:g}ms", {})[f"{sign:+d}"] = dict(
                tau=tau_m, dq=dq_m)
    for tag, d in res["constant_velocity"].items():
        gamma = (d["+1"]["tau"] - d["-1"]["tau"]) / 2.0
        print("  延迟 %5s: τ(+)%+.4f τ(-)%+.4f → γ=(τ+-τ-)/2=%+.4f N·m  |dq| 中位 %.3f" % (
            tag, d["+1"]["tau"], d["-1"]["tau"], gamma,
            (abs(d["+1"]["dq"]) + abs(d["-1"]["dq"])) / 2))
    g0 = (res["constant_velocity"]["0ms"]["+1"]["tau"] - res["constant_velocity"]["0ms"]["-1"]["tau"]) / 2
    gd = (res["constant_velocity"][f"{args.delay_inject_ms:g}ms"]["+1"]["tau"] -
          res["constant_velocity"][f"{args.delay_inject_ms:g}ms"]["-1"]["tau"]) / 2
    print("  Δγ = %+.4f N·m (%.1f%%) → %s" % (
        gd - g0, 100 * abs(gd - g0) / max(abs(g0), 1e-9),
        "等速段对延迟免疫" if abs(gd - g0) < 0.02 else "延迟污染了摩擦辨识！"))

    # ---- E3e：延迟对"跟随误差"的影响（决定 sim-real 一致性要不要管它）----
    # 用**策略实际使用的增益**（导出配置里 RL PD：hip/thigh 20/1、calf 40/2）跑一段
    # 参考式正弦，量 RMS 跟随误差随延迟的变化。这是"要不要建模延迟"的判据：
    # 若 10ms 只把误差抬高几个百分点，那它远小于零位(±5.5°)与摩擦(仿真 0 vs 实机 0.2)
    # 带来的不一致，不值得占用机器人时段去精测。
    print("\n== E3e 延迟对跟随误差的影响（策略增益 calf Kp=40/Kd=2，正弦 1.5Hz 幅 0.1rad）==")
    kp_pol, kd_pol = 40.0, 2.0
    f_ref, amp_ref = 1.5, 0.1
    w_ref = 2 * np.pi * f_ref
    base_rms = None
    res["tracking"] = []
    for d_ms in args.tracking_delays:
        n = int(round((d_ms / 1e3) / dt))
        set_pose(model, data, ref, 0.345)
        steps = int(round(6.0 / f_ref / dt))
        rec = _pd_run(model, data, ref, i,
                      lambda t: q0 + amp_ref * np.sin(w_ref * t), steps, dt,
                      kp_pol, kd_pol, n)
        keep = [x for x in rec if x[0] >= rec[0][0] + 2.0 / f_ref]
        err = np.array([float(x[1][i]) - (q0 + amp_ref * np.sin(w_ref * x[0])) for x in keep])
        rms = float(np.sqrt(np.mean(err ** 2)))
        if base_rms is None:
            base_rms = rms
        res["tracking"].append(dict(delay_ms=d_ms, rms_rad=rms, ratio=rms / base_rms))
        print("  延迟 %5.1f ms -> RMS 跟随误差 %.5f rad（相对 0ms 延迟 %.2f 倍，峰值幅 %.3f rad）" % (
            d_ms, rms, rms / base_rms, amp_ref))
    # 找"崩塌阈值"：误差倍数超过 1.5 倍的最小延迟
    cliff = next((t["delay_ms"] for t in res["tracking"] if t["ratio"] > 1.5), None)
    safe = [t["delay_ms"] for t in res["tracking"] if t["ratio"] <= 1.05]
    print("  结论：这是**阈值型**而不是渐进型 —— 延迟 ≤ %.1f ms 时跟随误差几乎不变（≤1.05 倍），"
          % (max(safe) if safe else float('nan')))
    print("        超过后急剧变差（首次超标在 %.1f ms）。" % cliff if cliff else "        扫描范围内未出现崩塌。")
    if cliff:
        print("        所以：先判断『真实延迟是否 < %.1f ms』；若在下面，建模延迟没有一致性收益。"
              % (max(safe) if safe else cliff))
        print("        DR 区间取 [0, %.1f] ms 就够（≈ 崩塌阈值的 60%%）。" % (0.6 * cliff))
    print("        对比：零位偏差 ±5.5deg、摩擦 0 vs 0.2N·m 的量级更大，优先补那两项。")
    return res


def fit_friction(rows, min_v=0.2, quadratic=True):
    """(tau(+v) - tau(-v))/2 对实际速度 |dq| 拟合 -> 截距 tau_c，斜率 b。

    自变量用**实际 dq**（不是指令 v）：MuJoCo/实机的被动项是
    damping*dq + frictionloss*sign(dq)，回归量必须是真实速度。

    两个实测到的系统偏差（本脚本预演出来的，实机同样存在）：
      - **低速端**（≲0.2 rad/s）摩擦被正则化/Stribeck 削弱，读数偏低 -> 用 min_v 截断；
      - **高速端**混入 ∝v² 的科氏/离心项 -> 一并拟合 a + b*v + c*v²，
        取 a 为库仑、b 为黏性（c 只作为干扰项吸收，不解释为物理参数）。
    """
    by_v = {}
    for r in rows:
        if r.get("phase", "sweep") != "sweep":   # scale 段只用于标定尺度，不进摩擦拟合
            continue
        if r.get("tau_sat") or abs(r["v"]) < min_v:
            continue
        by_v.setdefault(abs(r["v"]), {})[np.sign(r["v"])] = r
    xs, ys = [], []
    for v, d in sorted(by_v.items()):
        if 1 in d and -1 in d:
            xs.append((abs(d[1]["dq_mean"]) + abs(d[-1]["dq_mean"])) / 2.0)
            ys.append((d[1]["tau_mean"] - d[-1]["tau_mean"]) / 2.0)
    xs, ys = np.array(xs), np.array(ys)
    need = 3 if quadratic else 2
    if len(xs) < need:
        return None
    A = np.vstack([np.ones_like(xs), xs] + ([xs ** 2] if quadratic else [])).T
    coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
    pred = A @ coef
    return dict(tau_c=float(coef[0]), b=float(coef[1]),
                c=float(coef[2]) if quadratic else 0.0, quadratic=quadratic,
                points=len(xs),
                pts=[(float(x), float(y)) for x, y in zip(xs, ys)],
                resid=float(np.abs(pred - ys).max()))


def main():
    ap = argparse.ArgumentParser(description="real2sim 方法预演（离线）")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--reference", default=DEFAULT_REF)
    ap.add_argument("--output", default="outputs/real2sim/sim_probe")
    ap.add_argument("--rate", type=float, default=500.0, help="PD 下发频率 Hz（实机 LowCmd 同量级）")
    ap.add_argument("--frictionloss", default="0.2",
                    help="注入的库仑摩擦 N·m（MuJoCo frictionloss）；标量或 calf=0.9,thigh=0.15,hip=0.25")
    ap.add_argument("--damping", default="0.1",
                    help="注入的黏性摩擦 N·m·s/rad（MuJoCo damping）；标量或按部位分档")
    ap.add_argument("--armature", type=float, default=0.01, help="注入的 hip/thigh 惯量；calf 取其 2 倍")
    ap.add_argument("--kp-a", type=float, default=60.0)
    ap.add_argument("--kd-a", type=float, default=5.0)
    ap.add_argument("--kp-b", type=float, default=20.0)
    ap.add_argument("--kd-b", type=float, default=1.0)
    ap.add_argument("--hold", type=float, default=6.0)
    ap.add_argument("--settle", type=float, default=4.0)
    ap.add_argument("--kp-err", type=float, default=0.03, help="用于演示的 Kp 声明误差（真实=声明*(1+err)）")
    ap.add_argument("--sweep-joints", default="FR_calf_joint,FR_thigh_joint")
    ap.add_argument("--sweep-kp", type=float, default=60.0)
    ap.add_argument("--sweep-kd", type=float, default=1.0, help="必须>0：Kd=0 时摩擦约束会抖振")
    ap.add_argument("--travel", type=float, default=0.6, help="往返总弧度（两侧对称，自动被关节限位收窄）")
    ap.add_argument("--v-pre", type=float, default=0.1, help="预置到区间起点的低速 rad/s")
    ap.add_argument("--settle-pre", type=float, default=0.3, help="预置后静置秒数")
    ap.add_argument("--warm", type=float, default=0.15, help="每趟开头跳过的加速段秒数（两趟等长）")
    ap.add_argument("--speeds", type=float, nargs="+",
                    default=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
    ap.add_argument("--fit-min-v", type=float, default=0.2, help="参与拟合的最低速度 rad/s（低速端摩擦不可信）")
    ap.add_argument("--linear-fit", action="store_true", help="只用线性项（默认带 v² 吸收科氏项）")
    ap.add_argument("--scale-kd", type=float, default=3.0,
                    help="Kd 尺度段的 Kd（等于 --sweep-kd 时不做该段）")
    ap.add_argument("--scale-speeds", type=float, nargs="+", default=[0.5, 1.0],
                    help="做 Kd 尺度段的速度子集")
    ap.add_argument("--dump-csv", default=None,
                    help="把扫描样本写成与实机 joint_sweep.csv 同列名的文件（相对仓库根）")
    ap.add_argument("--dump-rate", type=float, default=100.0, help="--dump-csv 的采样率 Hz")
    ap.add_argument("--skip-exp2", action="store_true")
    ap.add_argument("--skip-exp3", action="store_true", help="跳过延时辨识实验")
    ap.add_argument("--delay-list", type=float, nargs="+",
                    default=[0.0, 2.0, 5.0, 10.0, 20.0], help="E3a 注入的已知延迟 ms")
    ap.add_argument("--delay-inject-ms", type=float, default=10.0, help="E3b/c/d 的注入延迟 ms")
    ap.add_argument("--freqs", type=float, nargs="+", default=[0.2, 0.5, 1.0, 2.0],
                    help="E3b 正弦频率 Hz（必须落在共振区以下；Kp=60 时约 5.5Hz 起振）")
    ap.add_argument("--step-amp", type=float, default=0.15, help="E3a 阶跃幅度 rad")
    ap.add_argument("--step-thresh", type=float, default=0.005, help="E3a 判首次运动的阈值 rad")
    ap.add_argument("--sine-amp", type=float, default=0.05, help="E3b 正弦幅度 rad")
    ap.add_argument("--tracking-delays", type=float, nargs="+",
                    default=[0.0, 2.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0],
                    help="E3e 扫描的延迟 ms（用于找跟随崩塌阈值）")
    args = ap.parse_args()

    ref = load_reference(args.reference)
    q_ref = np.array([ref[j] for j in JOINTS])
    report = dict(args=vars(args), joints=JOINTS, reference={j: ref[j] for j in JOINTS},
                  injected=dict(frictionloss=parse_passive(args.frictionloss),
                                damping=parse_passive(args.damping),
                                armature=args.armature))

    print("\n===== 实验一：静平衡，zero 的 Kp 不变性 =====")
    e1 = exp1_hold(args.model, ref, args)
    A, B = e1["A"], e1["B"]
    off_a, off_b = np.degrees(A["q"] - q_ref), np.degrees(B["q"] - q_ref)
    zero_a = np.degrees((A["q"] - q_ref) + A["tau"] / A["kp"])
    zero_b = np.degrees((B["q"] - q_ref) + B["tau"] / B["kp"])
    # 声明误差下的 zero（真实 Kp = 声明*(1+eps)，但按声明值做补偿）
    zero_a_e = np.degrees((A["q"] - q_ref) + A["tau"] / (A["kp"] / (1 + args.kp_err)))
    zero_b_e = np.degrees((B["q"] - q_ref) + B["tau"] / (B["kp"] / (1 + args.kp_err)))
    print("\n  joint            offsetA   offsetB   zeroA    zeroB    dZero   dZero(eps=%.0f%%)" % (args.kp_err * 100))
    for i, j in enumerate(JOINTS):
        print("  %-16s %+8.3f  %+8.3f  %+7.3f  %+7.3f  %+7.4f  %+10.4f" % (
            j, off_a[i], off_b[i], zero_a[i], zero_b[i], zero_b[i] - zero_a[i],
            zero_b_e[i] - zero_a_e[i]))
    dz = np.abs(zero_b - zero_a)
    dze = np.abs(zero_b_e - zero_a_e)
    print("\n  |dOffset| 中位 %.3f 最大 %.3f deg   (换 Kp 后原始偏差漂多少)" % (
        np.median(np.abs(off_b - off_a)), np.abs(off_b - off_a).max()))
    print("  |dZero|   中位 %.4f 最大 %.4f deg  (eps=0，纯代数 -> 应≈0)" % (np.median(dz), dz.max()))
    print("  |dZero|   中位 %.4f 最大 %.4f deg  (声明 Kp 偏 %.0f%% -> 这就是实机看到的那 0.3deg 的来源)" % (
        np.median(dze), dze.max(), args.kp_err * 100))
    report["exp1"] = dict(
        A={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in A.items()},
        B={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in B.items()},
        offset_a=off_a.tolist(), offset_b=off_b.tolist(),
        zero_a=zero_a.tolist(), zero_b=zero_b.tolist(),
        dzero_med=float(np.median(dz)), dzero_max=float(dz.max()),
        dzero_eps_med=float(np.median(dze)), dzero_eps_max=float(dze.max()))

    dump = [] if args.dump_csv else None
    if not args.skip_exp2:
        print("\n===== 实验二：等速扫描反推库仑/黏性 =====")
        e2, dumped = exp2_sweep(args.model, ref, args, dump=dump)
        if dumped:
            out_csv = ROOT / args.dump_csv
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            with out_csv.open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow(DUMP_COLS)
                w.writerows(dumped)
            print(f"[dump] {out_csv}（{len(dumped)} 行，与实机 joint_sweep.csv 同列名）")
        fits = {}
        fl_true, dp_true = parse_passive(args.frictionloss), parse_passive(args.damping)
        for j, rows in e2.items():
            f = fit_friction(rows, min_v=args.fit_min_v, quadratic=not args.linear_fit)
            fits[j] = f
            if f:
                tag = "二次" if f["quadratic"] else "线性"
                tc_t, b_t = fl_true[KIND[j]], dp_true[KIND[j]]
                print("  %-16s %s拟合(v>=%.2f, %d点) tau_c=%.4f (真值 %.4f, 差 %+.1f%%)  "
                      "b=%.4f (真值 %.4f, 差 %+.1f%%)  c=%.4f  最大残差 %.4f" % (
                          j, tag, args.fit_min_v, f["points"], f["tau_c"], tc_t,
                          100 * (f["tau_c"] / tc_t - 1), f["b"], b_t,
                          100 * (f["b"] / b_t - 1), f["c"], f["resid"]))
        print("\n  结论：截距=库仑(frictionloss)、斜率=黏性(damping)；c 只吸收高速端的科氏项。")
        print("  低速点(<--fit-min-v)与高速点都不该直接当纯库仑/纯黏性解释 —— 这正是实机也要遵守的取点规则。")
        report["exp2"] = dict(rows=e2, fits=fits)

    if not args.skip_exp3:
        print("\n===== 实验三：延时辨识（注入已知真值）+ 对辨识的影响 =====")
        report["exp3"] = exp3_delay(args.model, ref, args)

    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "sim_probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n[done] 结果写入 {out / 'sim_probe.json'}")


if __name__ == "__main__":
    main()
