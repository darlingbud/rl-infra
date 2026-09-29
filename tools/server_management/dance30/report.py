#!/usr/bin/env python3
"""汇总 dance30 检查表：序号 | 轨迹名 | 训练关节rms | SDK检查rms | 实机rms

数据来源（三者口径相同：sqrt(mean((measured_q - ref_q)^2))，12 个关节，单位 rad）：
  训练关节rms  服务器 runs/default/<run>/metrics.jsonl 的 Tracking/joint_position_rms_rad
                （默认取最后 100 次迭代的均值，另有最后一值列）
  SDK检查rms   outputs/batch/sdk_checks.csv（由 sdk_check.sh 跑 unitree_mujoco 链路产出，
                每条窗口相同：站立 8 s + RL 8 s，每帧 [measured_q - ref_q] 的 RMS 再取均值）
  实机rms      outputs/real/onnxreal_*/ 中同轨迹记录，逐帧 RMS 的均值（无记录则为空）

用法：
  python3 tools/server_management/dance30/report.py [--iterations 100] [--server 1 2]
输出：
  outputs/batch/dance30_check_table.csv 与 .md
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
# 服务器清单优先来自 configs/infrastructure/servers.yaml（ssh 别名只写一处）；
# 该文件需要 PyYAML，缺失时退回静态映射，保证只读报表在任何环境都能出。
try:
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from sim2real.infra.servers import load_servers

    _SERVERS = load_servers(ROOT)
    LISTS = {int(sid): f'server{sid}.list' for sid in _SERVERS if f'server{sid}.list' in os.listdir(
        os.path.join(ROOT, 'tools/server_management/dance30'))}
    HOSTS = {int(sid): entry['ssh'] for sid, entry in _SERVERS.items() if int(sid) in LISTS}
except Exception:  # pragma: no cover - 兜底分支只在没有 PyYAML 时走到
    LISTS = {1: 'server1.list', 2: 'server2.list', 3: 'server3.list'}
    HOSTS = {1: 'server1', 2: 'server2', 3: 'server3'}


def read_list(server: int) -> list[tuple[str, str, str]]:
    path = os.path.join(ROOT, 'tools/server_management/dance30', LISTS[server])
    rows = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        run, bundle, ep = line.split('|')
        rows.append((run, os.path.basename(bundle), ep))
    return rows


def training_rms(server: int, runs: list[str], iterations: int) -> dict[str, tuple[str, float, float, int]]:
    """{run: (状态, 均值, 最后一值, 采样数)}；状态为 done 或 model_<最后检查点>。"""
    script = (
        'cd ~/work/rl-infra && for r in ' + ' '.join(runs) + '; do '
        'd=runs/default/$r; '
        'if [ -f "$d/training_result.json" ]; then st=done; else '
        'st=$(ls $d 2>/dev/null | grep -E "^model_[0-9]+\\.pt$" | sed "s/model_//;s/\\.pt//" '
        '| sort -n | tail -1); st="model_${st:-none}"; fi; '
        f'f=$d/metrics.jsonl; if [ ! -f "$f" ]; then echo "$r|$st|na"; continue; fi; '
        f'tail -n {iterations} "$f" | python3 -c "'
        "import sys,json;"
        "v=[json.loads(l).get('Tracking/joint_position_rms_rad') for l in sys.stdin];"
        "v=[x for x in v if isinstance(x,(int,float))];"
        "print('$r|$st|%.6f|%.6f|%d'%(sum(v)/len(v),v[-1],len(v))) if v else print('$r|$st|na')"
        '"; done'
    )
    out = subprocess.run(['ssh', '-o', 'BatchMode=yes', HOSTS[server], script],
                         capture_output=True, text=True).stdout
    result = {}
    for line in out.splitlines():
        parts = line.strip().split('|')
        if len(parts) != 5 or parts[2] == 'na':
            continue
        result[parts[0]] = (parts[1], float(parts[2]), float(parts[3]), int(parts[4]))
    return result


def sdk_rms() -> dict[str, tuple[float, str, str]]:
    """{run: (最好一次的均值, 记录目录, 稳定性)}。

    SDK 检查的单次测量会在"稳住/崩掉"间跳变（同模型同设置实测 0.019 与 0.499 都出现过），
    所以 CSV 里存的是 N 次抽样中**最好的一次**，这里把**是否稳定**一并带出来 —— 表格必须能
    区分"这个数是一次侥幸"还是"稳定水平"。
    """
    path = os.path.join(ROOT, 'outputs/batch/sdk_checks.csv')
    if not os.path.exists(path):
        return {}
    out = {}
    for row in csv.DictReader(open(path)):
        out[row['run_name']] = (float(row['mean_joint_rms_rad']), row['sdk_dir'],
                                row.get('stable') or '-')
    return out


def real_rms(motion: str) -> tuple[float, int, str] | None:
    """最新的同轨迹实机记录：逐帧 RMS 的均值。"""
    best = None
    for runtime in glob.glob(os.path.join(ROOT, 'outputs/real/onnxreal_*/runtime.json')):
        try:
            cfg = json.load(open(runtime))
        except Exception:
            continue
        if os.path.basename(str(cfg.get('motion', '')).rstrip('/')) != motion:
            continue
        metrics = os.path.join(os.path.dirname(runtime), 'real_metrics.csv')
        if not os.path.exists(metrics):
            continue
        with open(metrics) as fh:
            count = sum(1 for _ in csv.DictReader(fh))
        if count == 0:
            continue  # --stand-only 只写空表；不当作实机 RL 记录
        stamp = os.path.getmtime(metrics)
        model = str(cfg.get('model', ''))
        stem = next((p for p in reversed(model.split('/')) if p.startswith('export_model_')), '')
        stem = stem.replace('export_', '').replace('_onnx', '')
        if best is None or stamp > best[0]:
            best = (stamp, metrics, os.path.basename(os.path.dirname(runtime)), stem)
    if best is None:
        return None
    _, metrics, tag, stem = best
    rows = list(csv.DictReader(open(metrics)))
    if not rows:
        return None
    joints = [c[len('measured_q_'):] for c in rows[0] if c.startswith('measured_q_')]
    per_frame = []
    for r in rows:
        try:
            err = [float(r['measured_q_' + j]) - float(r['ref_q_' + j]) for j in joints]
        except (KeyError, ValueError):
            continue
        per_frame.append((statistics.mean(e * e for e in err)) ** 0.5)
    if not per_frame:
        return None
    return statistics.mean(per_frame), len(per_frame), f'{tag}/{stem}' if stem else tag


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--iterations', type=int, default=100, help='训练 rms 取最后多少次迭代')
    ap.add_argument('--server', type=int, nargs='*', default=sorted(LISTS), choices=sorted(LISTS))
    args = ap.parse_args()

    rows = []
    index = 0
    for server in args.server:
        entries = read_list(server)
        train = training_rms(server, [e[0] for e in entries], args.iterations)
        for run, motion, ep in entries:
            index += 1
            t = train.get(run)
            s = sdk_rms().get(run)
            r = real_rms(motion)
            note = []
            if t is None:
                note.append('无训练指标（未开始）')
            elif t[0] != 'done':
                note.append(f'训练中（{t[0]}）')
            if s is None:
                note.append('SDK 未检查')
            if r is None:
                note.append('无实机记录')
            elif 'model_2999' not in r[2]:
                note.append(f'实机记录来自 {r[2]}（非本批 model_2999 导出）')
            rows.append(dict(
                序号=index, 服务器=f'server{server}', 轨迹名=motion, run=run, 参考时长_s=ep,
                训练状态=t[0] if t else '',
                训练关节rms=f'{t[1]:.4f}' if t else '',
                训练末值rms=f'{t[2]:.4f}' if t else '',
                训练采样数=t[3] if t else '',
                SDK检查rms=f'{s[0]:.4f}' if s else '',
                SDK稳定性=s[2] if s else '',
                实机rms=f'{r[0]:.4f}' if r else '',
                实机帧数=r[1] if r else '',
                实机记录=r[2] if r else '',
                SDK记录=os.path.basename(s[1]) if s else '',
                备注='；'.join(note),
            ))

    out_csv = os.path.join(ROOT, 'outputs/batch/dance30_check_table.csv')
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    heads = ['序号', '轨迹名', '训练关节rms', 'SDK检查rms', 'SDK稳定性', '实机rms', '备注']
    md = ['# dance30 检查表',
          '',
          '关节 rms 口径相同：`sqrt(mean((measured_q - ref_q)^2))`，12 个关节，单位 rad。',
          f'训练 rms 取最后 {args.iterations} 次迭代的 `Tracking/joint_position_rms_rad` 均值；'
          'SDK 为 unitree_mujoco 链路（站立 8 s + RL 8 s）每帧 rms 再取均值；实机为 `outputs/real` 同轨迹最新记录。',
          '',
          '**SDK 值是 N 次抽样里最好的一次**；`SDK稳定性=no` 说明该动作在 SDK 链路里会在'
          '"稳住/崩掉"间跳变，单次数值不可作为结论。',
          '',
          '| ' + ' | '.join(heads) + ' |',
          '| ' + ' | '.join(['---'] * len(heads)) + ' |']
    for r in rows:
        md.append('| ' + ' | '.join(str(r[h]) for h in heads) + ' |')
    md_path = os.path.join(ROOT, 'outputs/batch/dance30_check_table.md')
    open(md_path, 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print(f'\nCSV: {out_csv}\nMD : {md_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
