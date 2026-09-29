#!/usr/bin/env python3
"""把一次 SDK 检查记录画成两张图：整体 rms 走势 + 逐关节误差，便于人工定位是哪一关节先崩。

用法：
  python3 tools/diagnostics/sdk_rms_plot.py <run 名或 sdk 记录目录> [输出 PNG]

  # 按 run 名（自动去 outputs/batch/sdk_checks.csv 里找它最近一次记录）
  python3 tools/diagnostics/sdk_rms_plot.py dance_g1_squat
  # 直接指定记录目录
  python3 tools/diagnostics/sdk_rms_plot.py outputs/sdk/onnxplay_KjGEk7QT /tmp/g1.png

判定口径与检查表一致：joint_rms_rad = sqrt(mean((measured_q - ref_q)^2))，12 个关节，单位 rad。
"""
from __future__ import annotations

import csv
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402  (必须在选择后端之后导入)

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def record_dir(target: str) -> str:
    """target 可以是记录目录，也可以是 run 名（从 sdk_checks.csv 里找最近一条）。"""
    if os.path.isdir(target):
        return target
    path = os.path.join(ROOT, 'outputs/batch/sdk_checks.csv')
    found = ''
    for row in csv.DictReader(open(path, newline='')):
        if row['run_name'].startswith(target):
            found = row['sdk_dir']          # 表里按写入顺序追加，最后一条即最近一次
    if not found:
        raise SystemExit(f'找不到 {target!r} 的 SDK 记录：先跑 sdk_check.sh，或用记录目录作参数')
    return found


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    directory = record_dir(argv[0])
    out = argv[1] if len(argv) > 1 else os.path.join(
        ROOT, 'outputs/batch', os.path.basename(directory.rstrip('/')) + '.png')
    rows = list(csv.DictReader(open(os.path.join(directory, 'sdk_metrics.csv'), newline='')))
    if not rows:
        raise SystemExit(f'{directory}/sdk_metrics.csv 为空')
    frames = [int(r['frame']) for r in rows]
    rms = [float(r['joint_rms_rad']) for r in rows]
    joints = [c[len('measured_q_'):] for c in rows[0] if c.startswith('measured_q_')]
    peak = frames[rms.index(max(rms))]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(frames, rms, lw=1)
    ax[0].axvline(peak, color='r', ls=':', lw=1)
    ax[0].annotate(f'peak {max(rms):.3f} @{peak}', xy=(peak, max(rms)), xytext=(5, 5),
                   textcoords='offset points', color='r', fontsize=8)
    ax[0].set_title('joint_rms_rad (peak frame marked)')
    ax[0].set_xlabel('frame')
    ax[0].grid(alpha=.3)
    for joint in joints:
        error = [float(r[f'measured_q_{joint}']) - float(r[f'ref_q_{joint}']) for r in rows]
        ax[1].plot(frames, error, lw=1, label=joint)
    ax[1].set_title('per-joint error: measured - ref (rad)')
    ax[1].set_xlabel('frame')
    ax[1].legend(fontsize=6, ncol=2)
    ax[1].grid(alpha=.3)
    fig.suptitle(os.path.basename(directory), fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f'记录: {directory}')
    print(f'中位 rms {sorted(rms)[len(rms) // 2]:.4f} rad | 峰值 {max(rms):.4f} rad @ frame {peak}')
    print(f'图片: {out}')


if __name__ == '__main__':  # pragma: no cover
    main(sys.argv[1:])
