#!/usr/bin/env bash
# 初筛扫描：奖励跟踪核 σ（关卡 2）与探索参数（关卡 3）。
# 每组都是"从头训练 + train.iterations=<ITER>"，跑完自己停，互不干扰；
# 全部结束后自动把关键训练参数与窗口指标汇总到 <out>/summary.csv。
#
# 用法：
#   SIM2REAL_PYTHON=/path/to/python bash scripts/sweep_slow140.sh [JOBS] [ITER]
#   JOBS 默认 2（并发条数），ITER 默认 300（每组迭代数）
set -uo pipefail

JOBS=${1:-2}
ITER=${2:-300}
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
py="${SIM2REAL_PYTHON:-$HOME/miniconda3/envs/env_isaaclab/bin/python}"
motion="assets/motions/kuabu_freebase_dynamics_experimental_slow140"
ts="$(date -u +%Y%m%dT%H%MZ)"
out="$root/outputs/sweep/$ts"
mkdir -p "$out"
cd "$root"

# 四个活跃跟踪核的 σ（×base / ×orientation / ×joint / ×keybody）
sig1="reward.terms.base_position.parameters.sigma=0.05 reward.terms.base_orientation.parameters.sigma=0.10 reward.terms.joint_position.parameters.sigma=0.10 reward.terms.keybody_position.parameters.sigma=0.01"
sig2="reward.terms.base_position.parameters.sigma=0.10 reward.terms.base_orientation.parameters.sigma=0.20 reward.terms.joint_position.parameters.sigma=0.20 reward.terms.keybody_position.parameters.sigma=0.02"
sig3="reward.terms.base_position.parameters.sigma=0.15 reward.terms.base_orientation.parameters.sigma=0.25 reward.terms.joint_position.parameters.sigma=0.25 reward.terms.keybody_position.parameters.sigma=0.05"

# 名称                        覆盖项（都显式写出 σ，避免默认值日后变化影响对照）
names=(  R0_base              R1_gradx2            R2_gradx3            R3_ent002                     R4_ent005                     R5_minstd002                  R6_gradx2_ent002 )
ovs=(   "$sig1"               "$sig2"              "$sig3"              "$sig1 algorithm.entropy_coef=0.002" "$sig1 algorithm.entropy_coef=0.005" "$sig1 network.min_noise_std=0.02" "$sig2 algorithm.entropy_coef=0.002" )

echo "== sweep $ts | jobs=$JOBS | iterations=$ITER | out=$out =="
for i in "${!names[@]}"; do
  name="${names[$i]}"; ov="${ovs[$i]}"; rn="$ts-sweep-$name"
  (
    echo "[$name] start $(date +%H:%M:%S) $rn"
    PYTHONPATH=src "$py" -u -m sim2real.cli.train --run-name "$rn" \
      motion.bundle="$motion" rsi.bin_length=5 train.iterations="$ITER" $ov >"$out/$name.log" 2>&1
    echo "[$name] exit=$? $(date +%H:%M:%S)"
  ) &
  while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 10; done
done
wait
echo "== 全部结束，开始汇总 =="

SWEEP_TS="$ts" SWEEP_OUT="$out" "$py" - <<'PY'
import csv, glob, json, math, os, re, yaml

ts, out = os.environ["SWEEP_TS"], os.environ["SWEEP_OUT"]
KEYS = ["Termination/failure_episode_fraction", "Sampling/episode_similarity",
        "Tracking/foot_position_rms_m", "Tracking/joint_position_rms_rad", "Tracking/base_position_m",
        "Tracking/all_feet_within_2cm_fraction", "Reward/total_per_step", "Loss/entropy",
        "PPO/approx_kl", "PPO/explained_variance", "Assistance/beta",
        "RewardPercent/base_position", "RewardPercent/base_orientation",
        "RewardPercent/joint_position", "RewardPercent/keybody_position"]
rows = []
for d in sorted(glob.glob("runs/*/%s-sweep-*" % ts)):
    name = os.path.basename(d).split("-sweep-", 1)[1]
    cfg = yaml.safe_load(open(os.path.join(d, "resolved_config.yaml")))
    terms = cfg["reward"]["terms"]
    row = {"group": name,
           "sigma_base_position": terms["base_position"]["parameters"]["sigma"],
           "sigma_base_orientation": terms["base_orientation"]["parameters"]["sigma"],
           "sigma_joint_position": terms["joint_position"]["parameters"]["sigma"],
           "sigma_keybody_position": terms["keybody_position"]["parameters"]["sigma"],
           "entropy_coef": cfg["algorithm"]["entropy_coef"],
           "min_noise_std": cfg["network"]["min_noise_std"],
           "wrench": cfg["assistive_wrench"]["enabled"],
           "rsiv2_bin": cfg["rsi"]["bin_length"],
           "bundle": os.path.basename(str(cfg["motion"]["bundle"]))}
    L = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl")) if l.strip()]
    row["iterations"] = len(L)
    win = L[-100:]                                   # 末 100 迭代窗口，压掉单点噪声
    for k in KEYS:
        vals = [x[k] for x in win if k in x]
        row[k.split("/")[-1] if k.startswith("RewardPercent") else k] = (sum(vals) / len(vals)) if vals else float("nan")
    e = row.get("Loss/entropy")
    row["action_sigma"] = math.exp(e / 12 - 1.4189) if isinstance(e, float) and e == e else float("nan")
    row["last_failure"] = L[-1].get("Termination/failure_episode_fraction") if L else float("nan")
    rows.append(row)

if not rows:
    print("no run dirs found for %s" % ts); raise SystemExit(1)
cols = list(rows[0])
with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print("%-20s %6s %7s %7s %8s %8s %8s %7s %6s" % ("group", "entropy", "sigma", "fail", "sim", "foot_cm", "joint", "base_cm", "actσ"))
for r in rows:
    print("%-20s %6.3f %7.3f %7.4f %8.4f %8.2f %8.4f %7.2f %6.3f" % (
        r["group"], r["entropy_coef"], r["action_sigma"], r["Termination/failure_episode_fraction"],
        r["Sampling/episode_similarity"], r["Tracking/foot_position_rms_m"] * 100,
        r["Tracking/joint_position_rms_rad"], r["Tracking/base_position_m"] * 100, r["action_sigma"]))
print("\nsummary.csv -> %s" % os.path.join(out, "summary.csv"))
PY
