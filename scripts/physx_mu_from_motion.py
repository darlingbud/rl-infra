"""把 real2sim 辨识出的库仑力矩(N·m)换成 PhysX 关节摩擦系数 mu 的初值。

PhysX 5 文档：关节摩擦是库仑模型，“可用摩擦冲量 = mu * |关节传递力| * dt”，
传递力即 incoming joint force（含关节驱动、限位；不含重力腱与 armature）。
因此等效库仑力矩  =  mu * |tau_transmitted|。

tau_transmitted 随姿态/负载变化，单个 mu 复现不了恒定力矩，只能按典型量级匹配：

    mu_j = tau_c_j / RMS(|tau_cmd_j|)

tau_cmd 用仓库自己的 PD 增益跟踪参考动作得到 —— 稳态下它约等于关节需要传递的
力矩（含驱动项），与 PhysX 的 incoming joint force 口径一致。

重要：这里只是**初值**。PhysX 在 TGS 求解器下的摩擦明显弱于 PGS，最终值必须在
训练用的求解器上实测（见文件末尾的协议）。
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REF = "outputs/real/onnxreal_iMto4tEp/runtime_reference.npz"
DEFAULT_MODEL = "assets/robots/go2/mujoco_training/model.xml"

# 实机辨识出的库仑力矩（N·m），按部位；与 configs/environment/robot/go2_default.yaml 一致。
TAU_C = {"hip_joint": 0.25, "thigh_joint": 0.15, "calf_joint": 0.90}
# 仓库默认 PD（configs/environment/robot/go2_default.yaml）。
KP = {"hip_joint": 20.0, "thigh_joint": 20.0, "calf_joint": 40.0}
KD = {"hip_joint": 1.0, "thigh_joint": 1.0, "calf_joint": 2.0}
EFFORT = {"hip_joint": 23.5, "thigh_joint": 23.5, "calf_joint": 45.0}


def kind_of(joint):
    for k in ("hip_joint", "thigh_joint", "calf_joint"):
        if joint.endswith(k):
            return k
    raise ValueError(joint)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", default=DEFAULT_REF)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--rate", type=float, default=500.0, help="PD 下发频率 Hz")
    ap.add_argument("--output", default="outputs/real2sim/physx_mu.json")
    args = ap.parse_args()

    import mujoco
    model = mujoco.MjModel.from_xml_path(str(ROOT / args.model))
    data = mujoco.MjData(model)
    names = [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]

    z = np.load(ROOT / args.reference, allow_pickle=False)
    ref_names = [str(s) for s in z["joint_names"]]
    q_ref = np.asarray(z["joint_pos"], dtype=np.float64)          # (frames, 12)
    order = [ref_names.index(n) for n in names]
    q_ref = q_ref[:, order]

    # 按 500 Hz 用仓库 PD 跟踪 50 Hz 的参考；记录每个关节的指令力矩。
    dt = 1.0 / args.rate
    decim = max(int(round((1.0 / 50.0) / dt)), 1)
    model.opt.timestep = dt
    # 必须先落到参考首帧姿态（悬浮基座、关节角=参考、速度 0），否则记到的是
    # "从零位扑向参考"的初始瞬态力矩，会得出量级完全错误的 RMS。
    data.qpos[0:3] = [0.0, 0.0, 0.345]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for i, n in enumerate(names):
        data.qpos[model.joint(n).qposadr[0]] = q_ref[0, i]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    tau_log = []
    for frame in range(q_ref.shape[0]):
        target = q_ref[frame]
        for _ in range(decim):
            mujoco.mj_forward(model, data)
            q = np.array([data.qpos[model.joint(n).qposadr[0]] for n in names])
            dq = np.array([data.qvel[model.joint(n).dofadr[0]] for n in names])
            tau = np.array([
                np.clip(KP[kind_of(n)] * (target[i] - q[i]) - KD[kind_of(n)] * dq[i],
                        -EFFORT[kind_of(n)], EFFORT[kind_of(n)])
                for i, n in enumerate(names)])
            for i, n in enumerate(names):
                data.ctrl[model.actuator(n).id] = tau[i]
            mujoco.mj_step(model, data)
            tau_log.append(tau)
    tau_log = np.array(tau_log)
    # 丢掉前 0.5 s 的启动暂态（与实机取数规则一致：不看阶跃段）
    skip = int(0.5 * args.rate)
    tau_use = tau_log[skip:]

    print("== PhysX 关节摩擦系数初值（mu = tau_c / RMS|tau_cmd|）==")
    print("%-16s %10s %12s %12s %10s" % ("关节", "tau_c(N·m)", "RMS|tau|", "  mu 初值", "峰值|tau|"))
    out = {}
    for i, n in enumerate(names):
        rms = float(np.sqrt(np.mean(tau_use[:, i] ** 2)))
        peak = float(np.max(np.abs(tau_use[:, i])))
        k = kind_of(n)
        mu = TAU_C[k] / rms if rms > 1e-9 else float("nan")
        out[n] = dict(kind=k, tau_c=TAU_C[k], rms_tau=rms, peak_tau=peak, mu=mu)
        print("%-16s %10.3f %12.4f %12.4f %10.3f" % (n, TAU_C[k], rms, mu, peak))

    print("\n== 按部位汇总（12 关节平均）==")
    by_kind = {}
    for k in ("hip_joint", "thigh_joint", "calf_joint"):
        mus = [v["mu"] for v in out.values() if v["kind"] == k]
        rmss = [v["rms_tau"] for v in out.values() if v["kind"] == k]
        by_kind[k] = dict(mu=float(np.mean(mus)), rms_tau=float(np.mean(rmss)))
        print("  %-12s mu=%.4f   (RMS|tau|=%.4f N·m, tau_c=%.2f N·m)" % (
            k, np.mean(mus), np.mean(rmss), TAU_C[k]))

    print("\n注意：PhysX 的 TGS 求解器下摩擦明显弱于 PGS，且 mu 乘的传递力本身含驱动项，")
    print("      所以这只作**初值**。最终值需在训练用的求解器上实测（协议见下）。")
    print("实测协议：同一姿态、同一恒速段，只改 mu（0 / 初值 / 2倍），记录维持该速度")
    print("          所需的力矩差 Δtau -> 等效库仑力矩；再线性反解 mu* = mu0 * tau_c/Δtau。")

    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dict(
        units="tau in N·m; mu dimensionless",
        source_reference=args.reference, per_joint=out, by_kind=by_kind,
        note="PhysX equivalent torque = mu * |transmitted joint force|; initial value only",
    ), ensure_ascii=False, indent=2))
    print(f"\n[done] {out_path}")


if __name__ == "__main__":
    main()
