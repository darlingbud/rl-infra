"""实机 vs SDK 闭环信号对比（可复现版）。

输入是 onnxreal_*/real_metrics.csv（实机）与 onnxplay_*/sdk_metrics.csv（SDK 闭环），
两者都由各自的入口自动产出，列名一致（target_q_* / measured_q_*）。

指标定义（务必固定，否则不同次对比不可比）：
  - 逐关节 RMS = sqrt(mean((target_q - measured_q)^2))，对整段逐帧求
  - 每周期 RXMS = 先求每帧的关节 RMS，再按 --cycle-frames 分窗取均值
本脚本只做"同一导出、同一动作"下的横向对比，不与训练奖励或世界系足端误差等价。

用法：
  python scripts/compare_real_sdk.py \
      --real outputs/real/onnxreal_Wo8a9R2i --real outputs/real/onnxreal_gk2OAlMc \
      --sdk  outputs/sdk/onnxplay_s31F22x0 --sdk outputs/sdk/onnxplay_P61qkSsp \
      --label 实机 --label SDK基线 --label SDK带摩擦 \
      --output outputs/analysis/compare_cexiang_real_vs_sdk.png
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ['FR_hip_joint', 'FR_thigh_joint', 'FR_calf_joint',
          'FL_hip_joint', 'FL_thigh_joint', 'FL_calf_joint',
          'RR_hip_joint', 'RR_thigh_joint', 'RR_calf_joint',
          'RL_hip_joint', 'RL_thigh_joint', 'RL_calf_joint']


def metrics_path(target):
    """接受运行目录或 CSV 本身；只在目录里找已知的两个文件名，不猜别的格式。"""
    p = Path(target)
    if p.is_dir():
        for name in ('real_metrics.csv', 'sdk_metrics.csv'):
            if (p / name).is_file():
                return p / name
        raise FileNotFoundError(f'{p} 里没有 real_metrics.csv / sdk_metrics.csv')
    if p.is_file():
        return p
    raise FileNotFoundError(target)


def load(target):
    path = metrics_path(target)
    rows = list(csv.DictReader(open(path, newline='')))
    if not rows:
        raise ValueError(f'{path} 没有数据行')
    cols = set(rows[0])
    missing = [j for j in JOINTS
               if f'target_q_{j}' not in cols or f'measured_q_{j}' not in cols]
    if missing:
        raise ValueError(f'{path} 缺少 target_q/measured_q 列: {missing[:3]}')
    err = np.array([[float(r[f'target_q_{k}']) - float(r[f'measured_q_{k}']) for k in JOINTS]
                    for r in rows])                       # (frames, 12)
    tgt = np.array([[float(r[f'target_q_{j}']) for j in JOINTS] for r in rows])
    mea = np.array([[float(r[f'measured_q_{j}']) for j in JOINTS] for r in rows])
    return dict(path=path, err=err, target=tgt, measured=mea)


def summarize(run, cycle_frames):
    per_joint = np.sqrt((run['err'] ** 2).mean(0))
    overall = float(np.sqrt((run['err'] ** 2).mean()))
    frame_rms = np.sqrt((run['err'] ** 2).mean(1))
    n = max(int(cycle_frames), 1)
    cycles = [frame_rms[i:i + n].mean() for i in range(0, len(frame_rms) - n + 1, n)]
    return dict(per_joint=per_joint, overall=overall, cycles=np.array(cycles),
                frames=len(run['err']))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--real', action='append', default=[], help='实机运行目录或 CSV，可多次')
    ap.add_argument('--sdk', action='append', default=[], help='SDK 运行目录或 CSV，可多次')
    ap.add_argument('--label', action='append', default=[], help='与上面按顺序对应的显示名')
    ap.add_argument('--cycle-frames', type=int, default=61, help='一个参考周期的帧数（1.22 s @50Hz）')
    ap.add_argument('--output', default='outputs/analysis/compare_real_vs_sdk.png')
    ap.add_argument('--trace-joint', default='FR_calf_joint')
    ap.add_argument('--trace-seconds', type=float, default=6.0)
    ap.add_argument('--rate', type=float, default=50.0)
    args = ap.parse_args()

    targets = [(p, 'real') for p in args.real] + [(p, 'sdk') for p in args.sdk]
    if not targets:
        ap.error('至少给一个 --real 或 --sdk')
    labels = list(args.label)
    if len(labels) != len(targets):
        if labels:
            print(f'[warn] --label 给了 {len(labels)} 个、输入有 {len(targets)} 个，忽略标签改用目录名')
        labels = [Path(p).name for p, _ in targets]

    runs, stats = [], []
    print('%-30s %8s %10s %10s %10s %10s' % ('运行', '帧数', '总体RMS', 'FR_calf', 'FL_calf', 'RXMS中位'))
    for (path, kind), label in zip(targets, labels):
        run = load(path)
        st = summarize(run, args.cycle_frames)
        runs.append((label, kind, run, st))
        stats.append(st)
        print('%-30s %8d %10.4f %10.4f %10.4f %10.4f' % (
            label, st['frames'], st['overall'], st['per_joint'][2], st['per_joint'][5],
            float(np.median(st['cycles'])) if len(st['cycles']) else float('nan')))

    real = [s for s, (_, k, _, _) in zip(stats, runs) if k == 'real']
    sdk = [s for s, (_, k, _, _) in zip(stats, runs) if k == 'sdk']
    if real and sdk:
        rm = float(np.mean([s['overall'] for s in real]))
        sm = float(np.mean([s['overall'] for s in sdk]))
        print('\n实机均值 %.4f  |  SDK 均值 %.4f  |  相对差 %+.1f%%' % (rm, sm, 100 * (sm - rm) / rm))
        if len(sdk) > 1:
            print('SDK 首个作基线: 后来者相对基线 %+.1f%%' % (
                100 * (sm - sdk[0]['overall']) / sdk[0]['overall']))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    x = np.arange(len(JOINTS))
    w = 0.8 / max(len(runs), 1)
    for i, (label, kind, _, st) in enumerate(runs):
        axes[0].bar(x + i * w - 0.4 + w / 2, st['per_joint'], w, label=label)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([j.replace('_joint', '') for j in JOINTS], rotation=90, fontsize=7)
    axes[0].set_ylabel('RMS (rad)')
    axes[0].set_title('Per-joint tracking RMS')
    axes[0].legend(fontsize=7)

    j = JOINTS.index(args.trace_joint)
    n = int(args.trace_seconds * args.rate)
    for i, (label, kind, run, _) in enumerate(runs):
        m = min(n, len(run['target']))
        # 时间轴按本条 run 自己的帧数生成：各 run 是独立一次采集，长度可以不同。
        t = np.arange(m) / args.rate
        axes[1].plot(t, run['target'][:m, j], '--', lw=0.8,
                     color=plt.cm.tab10(i), label=f'{label} ref')
        axes[1].plot(t, run['measured'][:m, j], '-', lw=1.0,
                     color=plt.cm.tab10(i), alpha=0.7, label=f'{label} measured')
    axes[1].set_xlabel('t (s)')
    axes[1].set_title(f'{args.trace_joint}, first {args.trace_seconds:g} s')
    axes[1].legend(fontsize=6)

    for i, (label, kind, _, st) in enumerate(runs):
        if len(st['cycles']):
            axes[2].plot(np.arange(len(st['cycles'])), st['cycles'], label=label,
                         color=plt.cm.tab10(i))
    axes[2].set_xlabel(f'cycle ({args.cycle_frames} frames)')
    axes[2].set_ylabel('RXMS (rad)')
    axes[2].set_title('Overall RXMS per cycle')
    axes[2].legend(fontsize=7)

    fig.tight_layout()
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f'\n[done] {out}')


if __name__ == '__main__':
    main()
