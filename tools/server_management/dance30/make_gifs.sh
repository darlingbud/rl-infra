#!/usr/bin/env bash
# 为每条轨迹渲染参考回放的 GIF（MuJoCo 运动学回放 -> MP4 -> 调色板 GIF）。
#
# 用法:
#   bash tools/server_management/dance30/make_gifs.sh [--cycles N] [--fps N] [--width N] [--force] [轨迹名 ...]
#
#   --cycles  渲染多少个循环（默认 1）
#   --fps     GIF 帧率（默认 15，源视频 50 fps）
#   --width   GIF 宽度像素（默认 480，源 960x720，等比缩放）
#   不带轨迹名时处理两个清单里的全部 30 条；带名字则只处理这些。
#
# 输出: outputs/gifs/<轨迹>.gif（中间 MP4 用完即删）
set -uo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/../../.." && pwd)"
cycles=1; fps=15; width=480; force=0; motions=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --cycles) cycles="${2:?}"; shift ;;
        --fps) fps="${2:?}"; shift ;;
        --width) width="${2:?}"; shift ;;
        --force) force=1 ;;
        *) motions+=("$1") ;;
    esac
    shift
done

if [[ ${#motions[@]} -eq 0 ]]; then
    while IFS='|' read -r _ bundle _; do
        motions+=("$(basename -- "$bundle")")
    done < <(cat "$root"/tools/server_management/dance30/server1.list "$root"/tools/server_management/dance30/server2.list)
fi

py="${SIM2REAL_PYTHON:-$HOME/miniconda3/envs/m2kdr/bin/python}"
command -v ffmpeg >/dev/null || { echo "缺少 ffmpeg" >&2; exit 2; }
out_dir="$root/outputs/gifs"; tmp_dir="$out_dir/_mp4"
mkdir -p "$out_dir" "$tmp_dir"
cd "$root"

echo "=== 渲染 GIF：${#motions[@]} 条 | cycles=$cycles fps=$fps width=${width}px ==="
ok=0; failed=0
for motion in "${motions[@]}"; do
    gif="$out_dir/$motion.gif"
    if [[ -f "$gif" && "$force" -eq 0 ]]; then
        echo "  $motion → 已存在，跳过"; ok=$((ok + 1)); continue
    fi
    mp4="$tmp_dir/$motion.mp4"
    if ! SIM2REAL_PYTHON="$py" ./scripts/play_motion.sh "$motion" --video "$mp4" --cycles "$cycles" >/dev/null 2>&1; then
        echo "  $motion → ✗ 渲染失败"; failed=$((failed + 1)); continue
    fi
    # 两遍调色板，避免 GIF 默认 256 色抖动破坏画面
    if ! ffmpeg -loglevel error -y -i "$mp4" \
            -vf "fps=$fps,scale=${width}:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" \
            -loop 0 "$gif" >/dev/null 2>&1; then
        echo "  $motion → ✗ 转 GIF 失败"; failed=$((failed + 1)); continue
    fi
    rm -f "$mp4"
    echo "  $motion → ✓ $(du -h "$gif" | cut -f1)"
    ok=$((ok + 1))
done

echo
echo "=== 完成 $ok 条 | 失败 $failed 条 | 输出目录 $out_dir ==="
du -sh "$out_dir" | cut -f1 | sed 's/^/总大小: /'
