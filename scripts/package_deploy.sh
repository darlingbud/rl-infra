#!/usr/bin/env bash
# 把一个已导出的 ONNX 包打成「可直接交付下游」的部署包。
# 只读原包，不修改仓库里任何现有文件；产物全部写在 --out 下。
#
# 用法:
#   bash scripts/package_deploy.sh <EXPORT_ONNX_DIR> [--out DIR] [--loop-stationary-s S]
#                                  [--with-motion] [--no-tar] [--force]
#
# 产物:
#   <out>/<name>_deploy/          包目录
#   <out>/<name>_deploy.tar.gz    压缩包（默认生成；--no-tar 关闭）
#
# 包内文件:
#   policy.onnx export_manifest.json policy_interface.json parity_samples.npz resolved_config.yaml
#   runtime.json               prepare 产物（保留原始绝对路径，便于追溯）
#   runtime_reference.npz      prepare 产物（运行时参考，含 loop 设定）
#   relocalize.py              把 runtime.json 的 model/motion 改写成包内相对路径
#   run.sh                     下游入口：自动定位包内路径后调用 sim2real.cli.sdk_validate run
#   motion/                    可选（--with-motion）：运动包，供下游自行 prepare 或核对
#   MANIFEST.sha256            包内全部文件的哈希
#   README_deploy.txt          环境依赖、模型参数、运行方式与安全说明
set -uo pipefail

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
fi

export_dir="$1"; shift
out_dir="$(pwd)/dist"; loop_stationary=""; with_motion=0; make_tar=1; force=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) out_dir="${2:?--out 需要目录}"; shift ;;
        --loop-stationary-s) loop_stationary="${2:?}"; shift ;;
        --with-motion) with_motion=1 ;;
        --no-tar) make_tar=0 ;;
        --force) force=1 ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
    shift
done

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/.." && pwd)"
export_dir="$(cd -- "$export_dir" && pwd)"

py_prepare="${SIM2REAL_MUJOCO_PYTHON:-$HOME/miniconda3/envs/m2kdr/bin/python}"
py_export="${SIM2REAL_EXPORT_PYTHON:-$HOME/miniconda3/envs/env_isaaclab/bin/python}"

[[ -f "$export_dir/policy.onnx" ]] || { echo "不是 ONNX 导出包（缺 policy.onnx）: $export_dir" >&2; exit 2; }
[[ -f "$export_dir/export_manifest.json" ]] || { echo "缺 export_manifest.json: $export_dir" >&2; exit 2; }

# 运行目录名（imports/<server>/default/<run>/<ckpt>/export_*_onnx）
run_name="$(basename "$(dirname "$(dirname "$export_dir")")")"
ckpt_name="$(basename "$(dirname "$export_dir")")"
name="${run_name}-${ckpt_name}"
pkg="$out_dir/${name}_deploy"

if [[ -e "$pkg" && "$force" -ne 1 ]]; then
    echo "已存在（用 --force 覆盖）: $pkg" >&2; exit 2
fi

echo "=== 交付打包 ==="
echo "导出包 : $export_dir"
echo "仓库   : $root"
echo "包名   : ${name}_deploy"
echo "输出   : $out_dir"

# 1) 校验导出包的完整性（manifest 记录的逐文件哈希）
echo
echo "--- [1/5] 校验导出包哈希 ---"
"$py_export" - "$export_dir" <<'PY'
import hashlib, json, os, sys
folder = sys.argv[1]
manifest = json.load(open(os.path.join(folder, 'export_manifest.json')))
files = manifest.get('files') or {}
bad = []
for name, sha in files.items():
    path = os.path.join(folder, name)
    digest = hashlib.sha256(open(path, 'rb').read()).hexdigest() if os.path.exists(path) else None
    if digest != sha:
        bad.append(name)
print(f'  manifest 覆盖 {len(files)} 个文件；completed_iterations={manifest.get("completed_iterations")}')
print('  哈希: ' + ('全部一致 ✓' if not bad else '不一致 ✗ ' + ', '.join(bad)))
if bad:
    raise SystemExit(1)
PY
[[ $? -eq 0 ]] || { echo "导出包哈希校验失败，终止" >&2; exit 1; }

# 2) 组装包目录
echo
echo "--- [2/5] 组装包目录 ---"
[[ -e "$pkg" ]] && rm -rf "$pkg"
mkdir -p "$pkg"
for f in policy.onnx export_manifest.json policy_interface.json parity_samples.npz resolved_config.yaml; do
    cp -p "$export_dir/$f" "$pkg/$f"
done
echo "  已复制导出包 5 个文件"

# 3) prepare（生成 runtime.json 与 runtime_reference.npz）
echo
echo "--- [3/5] prepare 运行时参考 ---"
prepare_args=( -B -m sim2real.cli.sdk_validate prepare "$export_dir"
               --project-root "$root" --output "$pkg/runtime.json" )
[[ -n "$loop_stationary" ]] && prepare_args+=( --loop-stationary-s "$loop_stationary" )
if ! PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}" "$py_prepare" "${prepare_args[@]}"; then
    echo "prepare 失败" >&2; exit 1
fi
mv "$pkg/../runtime_reference.npz" "$pkg/runtime_reference.npz" 2>/dev/null || true
[[ -f "$pkg/runtime_reference.npz" ]] || { echo "未生成 runtime_reference.npz" >&2; exit 1; }

# 4) 运动包（可选）、重定位脚本、下游入口、清单与说明
echo
echo "--- [4/5] 生成包内辅助文件 ---"
if [[ "$with_motion" -eq 1 ]]; then
    motion_dir="$("$py_export" - "$pkg/resolved_config.yaml" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))['motion']['bundle'])
PY
)"
    mkdir -p "$pkg/motion"
    cp -p "$root/$motion_dir"/* "$pkg/motion/" 2>/dev/null || true
    echo "  已附带运动包: $motion_dir → motion/"
fi

# 把包内 runtime.json 改写成相对路径（model="." / motion="motion"）。
# load_runtime 会按 runtime.json 所在目录解析相对路径，因此整包可搬到任意位置运行；
# 原始绝对路径版本留档为 runtime.absolute.json，便于追溯导出/运动来源。
"$py_export" - "$pkg" "$with_motion" <<'PY'
import json, os, shutil, sys
package, with_motion = sys.argv[1], sys.argv[2] == '1'
path = os.path.join(package, 'runtime.json')
data = json.load(open(path))
shutil.copy2(path, os.path.join(package, 'runtime.absolute.json'))
data['model'] = '.'
if with_motion and os.path.isdir(os.path.join(package, 'motion')):
    data['motion'] = 'motion'
else:
    data.pop('motion', None)
    data['note'] = ('motion package not bundled; re-package with --with-motion for a '
                    'fully self-contained folder')
json.dump(data, open(path, 'w'), indent=2)
print('  runtime.json 已改写为相对路径（原绝对路径留档 runtime.absolute.json）')
PY

cat > "$pkg/run.sh" <<'SH'
#!/usr/bin/env bash
# 下游入口：调用 SDK / 实机控制器，使用包内相对路径的 runtime.json（可从任意目录执行）。
# 需要的环境变量：
#   SIM2REAL_REPO       仓库根目录（默认 $HOME/work/rl-infra；必须含 src/sim2real）
#   SIM2REAL_SIMULATOR  仿真器路径（仅仿真路径）
#   SIM2REAL_ONNX_REAL_IFACE  给出后走实机入口（如 enp12s0）
# 用法: bash run.sh [额外参数，例如 --duration 8 / --sequence other/runtime.json]
set -uo pipefail
pkg="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="${SIM2REAL_REPO:-$HOME/work/rl-infra}"
python="${SIM2REAL_SDK_PYTHON:-$HOME/miniconda3/envs/deploy/bin/python}"
simulator="${SIM2REAL_SIMULATOR:-$HOME/work/unitree_mujoco/simulate/build/unitree_mujoco}"
if [[ ! -f "$repo/src/sim2real/cli/sdk_validate.py" ]]; then
    echo "找不到仓库代码: $repo/src/sim2real（用 SIM2REAL_REPO 指定仓库根目录）" >&2
    exit 3
fi
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${SIM2REAL_ONNX_REAL_IFACE:-}" ]]; then
    # 实机入口需要 legacy commissioning 树，与仿真入口分开
    exec "$python" -B -m sim2real.cli.onnx_real "$pkg/runtime.json" \
         --iface "$SIM2REAL_ONNX_REAL_IFACE" "${@}"
fi
exec "$python" -B -m sim2real.cli.sdk_validate run "$pkg/runtime.json" \
     --simulator "$simulator" "${@}"
SH
chmod +x "$pkg/run.sh"

"$py_export" - "$pkg" "$name" > "$pkg/README_deploy.txt" <<'PY'
import json, sys, yaml
import os
folder, name = sys.argv[1], sys.argv[2]
iface = json.load(open(os.path.join(folder, 'policy_interface.json')))
cfg = yaml.safe_load(open(os.path.join(folder, 'resolved_config.yaml')))
act, obs = cfg['action'], iface['observations']['actor']
print(f'# 部署包 {name}')
print()
print('## 内容')
print('- policy.onnx                       策略（归一化已烘焙在内，**不要**再归一化）')
print('- policy_interface.json            观测/动作契约与语义')
print('- resolved_config.yaml             该 run 的完整训练配置')
print('- export_manifest.json / parity_samples.npz   导出清单与一致性样本')
print('- runtime.json / runtime_reference.npz      SDK/实机运行时参考（**包内相对路径**，可整包搬移）')
print('- runtime.absolute.json                    同一份 runtime 的绝对路径留档（便于追溯来源）')
print('- run.sh                                   下游入口：自动定位包内路径后调用控制器')
print()
print('## 接口')
print(f'- 输入 observation_history: [batch, {obs["dimension"]}] float32')
print('- 输出 raw_action_mean: [batch, 12] float32（**未裁剪**，后处理见 policy_interface.json）')
print(f'- 动作: {act["kind"]}，scale={act["scale"]}，squash={act["squash"]}')
print(f'- 参考: 当前偏移 {iface["reference"]["current_offset_steps"]} 控制步，未来帧 {iface["reference"]["future_offsets"]}')
print()
print('## 增益与时长')
print(f'- kp: {cfg["robot"]["stiffness"]}')
print(f'- kd: {cfg["robot"]["damping"]}')
print(f'- episode_length_s: {cfg["task"]["episode_length_s"]}，terminate_at_motion_end: {cfg["task"]["terminate_at_motion_end"]}')
print(f'- loop_mode: {cfg["motion"]["loop_mode"]}，loop_stationary_s: {cfg["motion"]["loop_stationary_s"]}')
print()
print('## 运行环境')
print('- 推理: onnxruntime（仓库 envs/deploy 已具备）')
print('- 若现场重新 prepare: envs/m2kdr（MuJoCo + OmegaConf）+ 本包内 motion/ 与仓库配置')
print('- 实机: 需要 legacy commissioning 树（默认 ~/work/sim2real/deploy，可用 SIM2REAL_LEGACY_DEPLOY_DIR 指定）')
print()
print('## 运行（控制器代码来自仓库，用 SIM2REAL_REPO 指定仓库根目录）')
print('- 仿真: SIM2REAL_REPO=~/work/rl-infra SIM2REAL_SIMULATOR=/path/to/unitree_mujoco bash run.sh --duration 8')
print('- 实机: SIM2REAL_REPO=~/work/rl-infra SIM2REAL_ONNX_REAL_IFACE=enp12s0 bash run.sh --dry-run    # 先离线自检')
print('        ... SIM2REAL_ONNX_REAL_IFACE=enp12s0 bash run.sh                    # 只订阅检查')
print('        ... SIM2REAL_ONNX_REAL_IFACE=enp12s0 bash run.sh --execute --stand-only')
print('        ... SIM2REAL_ONNX_REAL_IFACE=enp12s0 bash run.sh --execute --duration 8   # 需输入 MOVE')
print('  说明: 包内自带 runtime_reference.npz 与（可选）motion/，无需现场再 prepare；')
print('        若现场重新 prepare，则只需 envs/m2kdr 与该运动包。')
print()
print('## 安全')
print('- 退出阻尼会让机器人下沉：必须使用防跌保护并准备独立急停；确认网卡与机器人身份、场地清空。')
print('- 站立相位把机器人摆到仓库标准站立（hip 0 / thigh 0.78 / calf -1.43）后再交接给策略。')
PY

( cd "$pkg" && find . -type f ! -name MANIFEST.sha256 -exec sha256sum {} + | sed 's|\./||' | sort -k2 > MANIFEST.sha256 )
echo "  已生成 MANIFEST.sha256（$(wc -l < "$pkg/MANIFEST.sha256") 个文件）"

# 5) 打包
echo
echo "--- [5/5] 打包 ---"
if [[ "$make_tar" -eq 1 ]]; then
    tar czf "$out_dir/${name}_deploy.tar.gz" -C "$out_dir" "${name}_deploy"
    echo "  $out_dir/${name}_deploy.tar.gz  ($(du -h "$out_dir/${name}_deploy.tar.gz" | cut -f1))"
else
    echo "  已跳过（--no-tar）"
fi
echo
echo "=== 完成 ==="
ls -la "$pkg" | tail -n +2 | awk '{printf "  %-26s %9s\n",$9,$5}'
