"""SDK-chain acceptance test for `rl_infra.cli.joint_sweep` (local MuJoCo only).

`scripts/real2sim_probe.py` validates the *method* against known physics, but it drives
MuJoCo directly and never touches DDS. This driver closes that gap: it starts the local
`unitree_mujoco` binary on lo/domain 77 and runs **the real entry** as a subprocess, so
the whole chain is exercised before any hardware is involved:

    JointSweep(OnnxReal) → LowCmd(CRC) → DDS → unitree_mujoco
                         ← LowState ← DDS ←
    → CSV schema → offline fit → JSON

What is asserted (chain-level, not physics-level):
  A1  入口正常退出，日志里出现逐段 [sweep] 行
  A2  CSV 表头与 `rl_infra.cli.joint_sweep.CSV_COLS` **逐字一致**（schema 漂移就会红）
  A3  plan 展开正确：每个 (phase, 关节, 速度, 方向) 段都落到文件里，数量对得上
  A4  指令斜坡的行程 ≈ --travel（证明 target 数学没错）
  A5  **实测关节真的动了**（至少一个方向）→ 这是 LowCmd 真正到达仿真的证据
  A6  LowState 速率 ≈ --log-rate（证明状态回读链路）
  A7  'scale' 段带着放大后的 Kd（证明 Kp 标定段真的下发）
  A8  离线拟合在这份 CSV 上跑通且给出有限值
  A9  （--watchdog-test）运行中杀掉仿真 → 入口必须**非零退出并报 stale**，而不是继续跑

Physics accuracy (recovering injected friction) is NOT asserted here -- the robot stands
on the ground in this scene, so leg joints are loaded. That check lives in
`scripts/real2sim_probe.py`, which frees the leg.

Usage (deploy python: needs unitree_sdk2py):
    /home/donquiheto/miniconda3/envs/deploy/bin/python tests/integration/joint_sweep_sdk.py \
        --model imports/server1/default/<run>/model_6999/export_onnx --output /tmp/js_sdk_1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 仿真器是外部工具、不在本仓库内：只从环境变量取，不留外部默认路径。
SIM_DEFAULT = (Path(os.environ['SIM2REAL_UNITREE_MUJOCO'])
               if os.environ.get('SIM2REAL_UNITREE_MUJOCO') else None)
M2KDR = Path.home() / 'miniconda3/envs/m2kdr/bin/python'
SDK_PY = Path.home() / 'miniconda3/envs/deploy/bin/python'


def build_hang_scene(sim_binary, out_dir, robot='go2'):
    """造一个"腿悬空"的仿真场景，让 SDK 链路上也能复现实机吊装姿态。

    做法与 `scripts/real2sim_probe.py` 的 fix_base 完全一致：把机器人 XML 里的
    `<freejoint/>` 去掉（基座固定 = 吊带吊住机身）+ 不放地面（四足不接触）+
    同步裁掉 keyframe 里基座的 7 个 qpos / 6 个 qvel。**只在临时目录里改**，
    不动 unitree_mujoco 仓库。

    unitree 的 go2.xml 默认被动参数是 damping=0.1 / armature=0.01 / frictionloss=0.2，
    所以本场景下辨识结果有了真值可对照（A11）。
    """
    unitree = sim_binary.resolve().parents[2]          # simulate/build/<bin> -> 仓库根
    src = unitree / 'unitree_robots' / robot
    assets = src / 'assets'
    work = out_dir / 'hang_scene'
    work.mkdir(parents=True, exist_ok=True)
    body = (src / f'{robot}.xml').read_text()
    body, n = re.subn(r'\s*<freejoint\s*/>', '', body)
    if n != 1:
        raise RuntimeError(f'预期 1 个 freejoint，实际 {n} 个')
    body = body.replace('meshdir="assets"', f'meshdir="{assets}"')
    if 'texturedir=' in body:
        body = re.sub(r'texturedir="[^"]*"', f'texturedir="{assets}"', body)
    body = re.sub(r'qpos="([^"]*)"',
                  lambda m: 'qpos="%s"' % ' '.join(m.group(1).split()[7:]), body)
    body = re.sub(r'qvel="([^"]*)"',
                  lambda m: 'qvel="%s"' % ' '.join(m.group(1).split()[6:]), body)
    (work / f'{robot}_fixed.xml').write_text(body)
    scene = work / 'scene_hang.xml'
    scene.write_text(
        '<mujoco model="go2 hang (real2sim test)">\n'
        f'  <include file="{robot}_fixed.xml"/>\n'
        '  <worldbody><light pos="0 0 1.5" dir="0 0 -1" directional="true"/></worldbody>\n'
        '</mujoco>\n')
    return scene


def read_sim_truth(sim_binary, robot='go2'):
    """读仿真机器人 MJCF 里的被动参数真值，供断言对照。"""
    xml = (sim_binary.resolve().parents[2] / 'unitree_robots' / robot / f'{robot}.xml').read_text()
    out = {}
    for name in ('damping', 'armature', 'frictionloss'):
        m = re.search(name + r'="([\d.eE+-]+)"', xml)
        out[name] = float(m.group(1)) if m else None
    return out


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail=''):
        self.rows.append(dict(check=name, ok=bool(ok), detail=str(detail)))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ''))
        return bool(ok)

    @property
    def ok(self):
        return all(r['ok'] for r in self.rows)


def env_with_src():
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    return env


def run_sweep(out_dir, args, kill_sim_after=None, sim_proc=None):
    """跑一次实机入口（这里指向仿真）。返回 (CompletedProcess|None, 超时标志)。"""
    cmd = [str(SDK_PY), '-B', '-u', '-m', 'rl_infra.cli.joint_sweep',
           str(out_dir / 'runtime.json'),
           '--iface', 'lo', '--domain-id', '77', '--allow-loopback', '--yes',
           '--skip-sport-release', '--execute',
           '--sweep-joints', args.sweep_joints,
           '--speeds', *[str(v) for v in args.speeds],
           '--scale-speeds', *[str(v) for v in args.scale_speeds],
           '--rounds', str(args.rounds),
           '--travel', str(args.travel),
           '--kd-scale', str(args.kd_scale),
           '--log-rate', '500',
           '--prestand-damp-time', '0.05',   # 仿真里阻尼久了会塌下去起不来
           '--stand-time', '3',
           '--stand-hold', '0.3',
           '--preflight-time', '1',
           '--min-voltage', '0',             # 仿真不发电池电压
           '--max-foot-force-n', str(args.max_foot_force_n),
           '--state-timeout', '0.3']
    print('  + ' + ' '.join(cmd))
    if kill_sim_after is None:
        try:
            r = subprocess.run(cmd, cwd=str(ROOT), env=env_with_src(), capture_output=True,
                               text=True, timeout=args.timeout)
            return r, False
        except subprocess.TimeoutExpired as exc:
            return exc, True
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env_with_src(),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(kill_sim_after)
    if sim_proc is not None and sim_proc.poll() is None:
        print('  + 杀掉仿真进程，验证看门狗')
        sim_proc.terminate()
    try:
        out, _ = proc.communicate(timeout=args.timeout)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, ''), False
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        return subprocess.CompletedProcess(cmd, -9, out or '', ''), True


def load_groups(csv_path):
    rows = list(csv.DictReader(open(csv_path, newline='')))
    groups = {}
    for r in rows:
        key = (r['phase'], r['joint'], r['speed_cmd'], r['sign'])
        groups.setdefault(key, []).append(r)
    return rows, groups


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', type=Path, required=True, help='导出目录（含 policy.onnx）')
    ap.add_argument('--output', type=Path, required=True, help='证据目录（必须不存在）')
    ap.add_argument('--simulator', type=Path, default=SIM_DEFAULT)
    ap.add_argument('--scene-mode', choices=('hang', 'ground'), default='hang',
                    help='hang=腿悬空（自造场景，等价实机吊装；默认），ground=官方场景踩地')
    ap.add_argument('--scene', default='scene.xml', help='仅 --scene-mode ground 时用')
    ap.add_argument('--max-foot-force-n', type=float, default=None,
                    help='离地检查阈值；默认 hang 用 30（真查），ground 用 0（关掉）')
    ap.add_argument('--fit-min-v', type=float, default=0.2, help='离线拟合最低速度（透传给 --analyze）')
    ap.add_argument('--timeout', type=float, default=180.0)
    ap.add_argument('--sweep-joints', default='FR_calf_joint')
    # 5 个速度点：最低点实测 dq 可能略低于 0.2 被 --fit-min-v 丢掉，仍留 4 个有效点。
    # 只有 3 个点时二次拟合病态（实测 b 会在 0.03 与 -0.24 之间跳），所以这里必须多给点。
    ap.add_argument('--speeds', type=float, nargs='+', default=[0.2, 0.5, 1.0, 1.5, 2.0])
    ap.add_argument('--scale-speeds', type=float, nargs='+', default=[0.5])
    ap.add_argument('--rounds', type=int, default=1)
    ap.add_argument('--travel', type=float, default=0.25)
    ap.add_argument('--kd-scale', type=float, default=2.0)
    ap.add_argument('--watchdog-test', action='store_true', default=True)
    ap.add_argument('--no-watchdog-test', dest='watchdog_test', action='store_false')
    args = ap.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    checks = Checks()
    summary = dict(model=str(args.model.resolve()), output=str(out), scene=args.scene)
    print(f"[test] 证据目录 {out}")

    if not args.simulator.exists():
        print(f"[test] 找不到仿真二进制 {args.simulator}")
        return 2
    # 场景：hang = 自造"基座固定 + 无地面"（等价实机吊装），ground = 官方场景踩地
    if args.max_foot_force_n is None:
        args.max_foot_force_n = 30.0 if args.scene_mode == 'hang' else 0.0
    if args.scene_mode == 'hang':
        scene = build_hang_scene(args.simulator, out)
        sim_truth = read_sim_truth(args.simulator)
    else:
        scene, sim_truth = args.scene, None
    summary.update(scene=str(scene), scene_mode=args.scene_mode,
                   max_foot_force_n=args.max_foot_force_n, sim_truth=sim_truth)
    print(f'[test] 场景模式 {args.scene_mode}：{scene}')
    if sim_truth:
        print(f"[test] 仿真真值（来自 go2.xml）: frictionloss={sim_truth['frictionloss']} "
              f"damping={sim_truth['damping']} armature={sim_truth['armature']}")

    # --- 1) 准备 runtime.json（m2kdr：只做模型检查，不需要 SDK） -----------------
    print('[test] 1) sdk_validate prepare')
    r = subprocess.run([str(M2KDR), '-B', '-m', 'rl_infra.cli.sdk_validate', 'prepare',
                        str(args.model.resolve()), '--project-root', str(ROOT),
                        '--output', str(out / 'runtime.json')],
                       cwd=str(ROOT), env=env_with_src(), capture_output=True, text=True, timeout=300)
    (out / 'prepare.log').write_text(r.stdout + r.stderr)
    if not checks.add('prepare runtime.json', r.returncode == 0 and (out / 'runtime.json').exists(),
                      f'exit={r.returncode}'):
        print(r.stdout[-2000:], r.stderr[-2000:])
        (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        return 1

    # --- 2) 起仿真（lo / domain 77），跑实机入口 ---------------------------------
    print(f'[test] 2) 启动 unitree_mujoco -r go2 -n lo -i 77 -s {scene}')
    sim = subprocess.Popen([str(args.simulator.resolve()), '-r', 'go2', '-n', 'lo', '-i', '77',
                            '-s', str(scene)], cwd=str(args.simulator.resolve().parent),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(4.0)   # 等 DDS 起来
    checks.add('仿真进程存活', sim.poll() is None)
    try:
        r, timed_out = run_sweep(out, args)
        log = (r.stdout or '') + getattr(r, 'stderr', '')
        (out / 'sweep.log').write_text(log)
        summary['sweep_exit'] = r.returncode
        summary['sweep_timeout'] = timed_out
        checks.add('A1 入口正常退出', (r.returncode == 0) and not timed_out,
                   f'exit={r.returncode} timeout={timed_out}')
        checks.add('A1 [sweep] 段行存在', log.count('[sweep]') >= 1, f"n={log.count('[sweep]')}")
        if not log.count('[preflight] PASS'):
            print('  [warn] 日志里没有 [preflight] PASS，看 sweep.log')
        # A10 离地检查（hang 模式）：足力中位必须真的低于阈值，且没因此中止
        m = re.search(r'中位\s*([\d.]+)\s*N', log)
        med = float(m.group(1)) if m else float('nan')
        if args.scene_mode == 'hang':
            import math
            checks.add('A10 离地检查：足力中位 < 阈值',
                       math.isfinite(med) and med < args.max_foot_force_n,
                       f'中位 {med:.1f} N < 阈值 {args.max_foot_force_n:g} N')
            checks.add('A10 未因"踩在地上"中止', '像是踩在地面上' not in log)

        # --- 3) CSV schema 与内容 ---------------------------------------------
        sys.path.insert(0, str(ROOT))
        from rl_infra.cli.joint_sweep import CSV_COLS   # 单一真源：schema 漂移即失败
        csv_path = out / 'joint_sweep.csv'
        if not checks.add('A2 CSV 已落盘', csv_path.exists()):
            raise SystemExit(1)
        header = next(csv.reader(open(csv_path, newline='')))
        checks.add('A2 CSV 表头与 CSV_COLS 逐字一致', header == CSV_COLS,
                   f'got {len(header)} cols, want {len(CSV_COLS)}')
        rows, groups = load_groups(csv_path)
        summary['rows'] = len(rows)
        summary['groups'] = sorted('|'.join(k) for k in groups)
        checks.add('A2 CSV 有数据行', len(rows) > 100, f'rows={len(rows)}')

        want = {(p, args.sweep_joints, f'{v:g}', f'{s}')
                for p, v, s in [('sweep', v, s) for v in args.speeds for s in (1, -1)]
                + [('scale', v, s) for v in args.scale_speeds for s in (1, -1)]}
        got = {(k[0], k[1], k[2], k[3]) for k in groups}
        checks.add('A3 段数与 plan 一致', want <= got, f'缺 {sorted(want - got)}')

        # A4/A5：每个测量段的指令行程与实测行程
        print('  --- 每段：指令行程 vs 实测行程 (rad) ---')
        moved = 0
        for key, rs in sorted(groups.items()):
            phase, joint, speed, sign = key
            if phase not in ('sweep', 'scale'):
                continue
            cmd = [float(x['cmd_q']) for x in rs]
            q = [float(x[f'q_{joint}']) for x in rs]
            dq = [float(x[f'dq_{joint}']) for x in rs]
            import statistics as st
            span_cmd, span_q = max(cmd) - min(cmd), max(q) - min(q)
            if span_q > 0.02:
                moved += 1
            print('    %-5s v=%s sign=%+d  cmd行程 %.4f  实测行程 %.4f  dq中位 %+.3f' % (
                phase, speed, int(sign), span_cmd, span_q, st.median(dq)))
            if phase == 'sweep':
                checks.add(f'A4 指令行程≈travel [{speed},{sign}]',
                           abs(span_cmd / args.travel - 1) < 0.2, f'{span_cmd:.4f}/{args.travel:g}')
        checks.add('A5 关节实测真的动了（≥1 个方向）', moved >= 1, f'moved={moved}')

        # A6：状态速率
        import statistics as st
        t = [float(x['time']) for x in rows]
        dt = st.median([b - a for a, b in zip(t, t[1:]) if b > a])
        rate = 1.0 / dt
        summary['state_rate_hz'] = rate
        checks.add('A6 LowState 速率≈log-rate', 300 < rate < 900, f'{rate:.0f} Hz')

        # A7：scale 段必须带着放大后的 Kd，且与 sweep 段严格分开
        kd_by = {ph: {float(x['kd']) for k in groups if k[0] == ph for x in groups[k]}
                 for ph in ('sweep', 'scale')}
        checks.add('A7 scale 段 Kd 已放大且与 sweep 分离',
                   bool(kd_by['sweep']) and bool(kd_by['scale'])
                   and min(kd_by['scale']) > max(kd_by['sweep']),
                   f"sweep={sorted(kd_by['sweep'])} scale={sorted(kd_by['scale'])}")
    finally:
        if sim.poll() is None:
            sim.terminate()
        try:
            simo, _ = sim.communicate(timeout=5)
            (out / 'simulator.log').write_text(simo or '')
        except Exception:
            sim.kill()

    # --- 4) 离线拟合跑通 ---------------------------------------------------------
    print('[test] 4) 离线拟合 --analyze')
    # --fit-min-v 0.1：仿真场景里机器人踩在地面上，低速段只跟到八成速度，
    # 真实 dq 会低于 0.2 而被默认门槛丢掉；这里降到 0.1 只为覆盖二次拟合代码路径，
    # 不代表实机上也要这么取点（实机规则仍是 ≥0.2，见 joint_sweep.py 的说明）。
    r = subprocess.run([str(SDK_PY), '-B', '-m', 'rl_infra.cli.joint_sweep', '--analyze',
                        str(out / 'joint_sweep.csv'), '--fit-min-v', str(args.fit_min_v)],
                       cwd=str(ROOT), env=env_with_src(), capture_output=True, text=True, timeout=300)
    (out / 'analyze.log').write_text(r.stdout + r.stderr)
    fit_path = out / 'joint_sweep_fit.json'
    if checks.add('A8 拟合产出 JSON', r.returncode == 0 and fit_path.exists(), f'exit={r.returncode}'):
        rep = json.load(open(fit_path))
        summary['fit'] = {}
        fin = True
        for joint, per_round in rep['joints'].items():
            for rnd, data in per_round.items():
                fit = data.get('fit')
                if not fit:
                    fin = False
                    print('    %s r%s: 有效速度点不足，未拟合（pts=%d）' % (
                        joint, rnd, len(data.get('points', []))))
                    continue
                summary['fit'][f'{joint}_r{rnd}'] = {k: fit[k] for k in ('tau_c', 'b', 'points')}
                print('    %s r%s: tau_c=%.4f N·m  b=%.4f N·m·s/rad  (%d 点)' % (
                    joint, rnd, fit['tau_c'], fit['b'], fit['points']))
        checks.add('A8 拟合数值有限', fin and bool(summary['fit']))
        # A11 物理正确性（只在 hang 模式有意义）：辨识值应接近 MJCF 里的真值。
        # 容差放宽是因为这是整机动力学下的单关节读数（其余三腿由 PD 撑着）。
        if sim_truth and summary.get('fit'):
            f0 = next(iter(summary['fit'].values()))
            exp_c, exp_b = sim_truth['frictionloss'], sim_truth['damping']
            checks.add('A11 库仑摩擦复原（悬空 vs 官方场景对照）',
                       abs(f0['tau_c'] / exp_c - 1) < 0.4,
                       f"τ_c={f0['tau_c']:.4f} N·m，真值 {exp_c}")
            # 黏性在这套装置上本来就不稳（可用速度点少时会被二次项吸收，甚至压成负），
            # 所以只做"不越界"检查，精度不在测试里断言；严格断言的是库仑那一项。
            checks.add('A11 黏性不越界（精度不在此断言）',
                       abs(f0['b']) < 1.0,
                       f"b={f0['b']:.4f}，真值 {exp_b}（该装置上黏性本就脆弱）")
            print('    参照：官方场景（踩地）时 τ_c=1.34 / b=1.18，库仑被地面反力污染约 7 倍')

    # --- 5) 看门狗：杀掉仿真，入口必须停 -----------------------------------------
    if args.watchdog_test:
        print('[test] 5) 看门狗：运行中杀掉仿真')
        wd = out / 'watchdog'
        wd.mkdir()
        r2 = subprocess.run([str(M2KDR), '-B', '-m', 'rl_infra.cli.sdk_validate', 'prepare',
                             str(args.model.resolve()), '--project-root', str(ROOT),
                             '--output', str(wd / 'runtime.json')],
                            cwd=str(ROOT), env=env_with_src(), capture_output=True, text=True, timeout=300)
        sim2 = subprocess.Popen([str(args.simulator.resolve()), '-r', 'go2', '-n', 'lo', '-i', '77',
                                 '-s', str(scene)], cwd=str(args.simulator.resolve().parent),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(4.0)
        r, timed_out = run_sweep(wd, args, kill_sim_after=3.0, sim_proc=sim2)
        log = r.stdout or ''
        (wd / 'sweep.log').write_text(log)
        if sim2.poll() is None:
            sim2.terminate()
        summary['watchdog'] = dict(exit=r.returncode, timeout=timed_out,
                                   aborted=('stale' in log or 'ABORT' in log or 'No fresh' in log))
        checks.add('A9 看门狗中止扫描（非零退出且报 stale）',
                   (not timed_out) and r.returncode != 0 and summary['watchdog']['aborted'],
                   f"exit={r.returncode} timeout={timed_out} "
                   f"aborted={summary['watchdog']['aborted']}")

    summary['checks'] = checks.rows
    summary['result'] = 'PASS' if checks.ok else 'FAIL'
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[test] {summary['result']}  ({sum(1 for c in checks.rows if c['ok'])}/{len(checks.rows)} 项通过)")
    print(f"[test] 证据 {out/'summary.json'}")
    return 0 if checks.ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
