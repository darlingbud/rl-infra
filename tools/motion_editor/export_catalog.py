"""Build the motion-editor catalog: one JSON holding the rhythm and safety facts of every motion.

The editor itself does no signal processing: this script runs the same measurements that were
verified on the SDK/real chain, so the timeline can draw beat lines and snap clips to them.

    python tools/motion_editor/export_catalog.py [--out tools/motion_editor/catalog.json]

Per motion it records:
    frames/fps/clip_s      clip length from the motion manifest
    loop                   manifest loop mode (repeat = closed loop, none = one shot)
    beat_s/beat_count/cv   beat length = spacing of the largest-activity joint's extrema,
                           including the wrap interval so a looping clip stays phase locked;
                           cv = std/mean of those intervals (regularity of the rhythm)
    beats                  the detected instants (seconds), for drawing ticks inside a clip
    first_dev/last_dev     max joint deviation of frame 0 / last frame from the canonical stance
    ep_s/scale             contract fields (chained segments must agree)
    safe/reasons           whether this motion may be chained, and why not
    preview                reference mp4/gif when one exists
    signal                 normalized activity curve (99 values) for the clip waveform
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

STAND_JOINTS = np.array([0., 0.78, -1.43] * 4)
STAND_TOLERANCE_RAD = 0.02
STANCE_KEYS = ('names', 'base', 'dt', 'horizon_s', 'scale')
GRID_DEFAULT = 0.165
SIGNAL_POINTS = 99
CURVE_POINTS = 80
CURVE_JOINTS = 4


def beat_analysis(joint_pos, dt, clip_s, gap_s=0.30, relative=0.5):
    """Beat length/count/cv/instants of one clip (mirrors the verified SDK-side method)."""
    centred = joint_pos - joint_pos.mean(0)
    track = centred[:, int(np.argmax(centred.std(0)))]
    track = track - track.mean()
    peak = float(track.max())
    if not np.isfinite(peak) or peak <= 1e-9:
        return None
    gap = max(1, int(round(gap_s / dt)))
    limit = relative * float(np.percentile(track, 99.5))
    interior = []
    for index in range(1, len(track) - 1):
        if (track[index] >= track[index - 1] and track[index] >= track[index + 1]
                and track[index] > limit and (not interior or index - interior[-1] >= gap)):
            interior.append(index)
    base = [index * dt for index in interior]
    best = None
    for extra in ([], [0.0], [clip_s], [0.0, clip_s]):
        instants = sorted({round(value, 6) for value in base + extra})
        instants = [value for index, value in enumerate(instants)
                    if index == 0 or value - instants[index - 1] >= gap_s]
        if len(instants) < 2:
            continue
        intervals = np.diff(instants + [instants[0] + clip_s])
        candidate = dict(beat_s=float(intervals.mean()), beat_count=len(instants),
                         cv=float(intervals.std() / intervals.mean()),
                         beats=[round(value, 4) for value in instants])
        if best is None or candidate['cv'] < best['cv']:
            best = candidate
    return best


def activity_curve(joint_pos, points=SIGNAL_POINTS):
    """Downsampled, normalized activity of the clip, for the editor's waveform lane."""
    values = joint_pos.std(1)
    if len(values) < 2 or float(values.max() - values.min()) <= 0:
        return [0.0] * points
    sampled = np.interp(np.linspace(0, len(values) - 1, points), np.arange(len(values)), values)
    return [round(float(value), 4) for value in (sampled - sampled.min()) / (sampled.max() - sampled.min())]


def joint_curves(joint_pos, joint_names, points=CURVE_POINTS, count=CURVE_JOINTS):
    """Angle curves of the `count` most active joints, for the editor's display window.

    Videos only exist for part of the library, so every motion also carries these curves: the
    window can then animate the actual trajectory data of whatever is on the timeline.
    """
    if joint_pos.size == 0:
        return {}, []
    picked = np.argsort(joint_pos.std(0))[::-1][:count]
    picked = sorted(int(index) for index in picked)
    grid = np.linspace(0, len(joint_pos) - 1, points)
    curves = {}
    for index in picked:
        series = joint_pos[:, index]
        curves[str(index)] = [round(float(value), 3)
                              for value in np.interp(grid, np.arange(len(series)), series)]
    names = [str(joint_names[index]) for index in picked] if joint_names is not None and \
        len(joint_names) > max(picked, default=-1) else [str(index) for index in picked]
    return curves, names


def run_metadata(project_root, motion_id):
    """ep_s/scale of the exported run, when one exists (they must match across chained segments)."""
    for run_dir in sorted(glob.glob(str(project_root / 'imports' / '*' / 'default'
                                              / f'dance_{motion_id}-*' / 'model_*'))):
        config_path = os.path.join(run_dir, 'resolved_config.yaml')
        if not os.path.isfile(config_path):
            continue
        try:
            import yaml
            config = yaml.safe_load(open(config_path))
        except Exception:
            continue
        export_dir = sorted(glob.glob(os.path.join(run_dir, 'export_model_*_onnx')))
        return dict(ep_s=config.get('task', {}).get('episode_length_s'),
                    scale=config.get('action', {}).get('scale'),
                    export_dir=export_dir[0] if export_dir else None)
    return dict(ep_s=None, scale=None, export_dir=None)


def preview_path(project_root, bundle):
    for relative in (Path('outputs/videos/_seq') / f'{bundle.replace("dance_", "")}.mp4',
                     Path('outputs/gifs') / f'{bundle}.gif'):
        if (project_root / relative).is_file():
            return '/' + str(relative)
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'catalog.json')
    parser.add_argument('--grid', type=float, default=GRID_DEFAULT)
    args = parser.parse_args(argv)
    root = args.project_root.resolve()

    motions = []
    # 轨迹包可以位于 assets/motions/ 下，也可以位于其一层子目录里（dance/、step/）：
    # 先收顶层包，再把子目录里带 motion.npz 的包补进来。
    packages = []
    for entry in sorted(glob.glob(str(root / 'assets' / 'motions' / '*'))):
        if os.path.isfile(os.path.join(entry, 'motion.npz')):
            packages.append(entry)
        elif os.path.isdir(entry):
            packages.extend(sorted(path for path in glob.glob(os.path.join(entry, '*'))
                                   if os.path.isfile(os.path.join(path, 'motion.npz'))))
    for package in packages:
        motion_npz = os.path.join(package, 'motion.npz')
        manifest_path = os.path.join(package, 'motion_manifest.json')
        if not (os.path.isfile(motion_npz) and os.path.isfile(manifest_path)):
            continue
        bundle = os.path.basename(package)
        manifest = json.load(open(manifest_path))
        archive = np.load(motion_npz)
        joint_pos = np.asarray(archive['joint_pos'], float)
        joint_names = archive['joint_names'] if 'joint_names' in archive.files else None
        fps = float(manifest['sampling']['fps'])
        dt = 1.0 / fps
        clip_s = len(joint_pos) / fps
        beat = beat_analysis(joint_pos, dt, clip_s)
        curves, curve_names = joint_curves(joint_pos, joint_names)
        first_dev = float(np.abs(joint_pos[0] - STAND_JOINTS).max()) if len(joint_pos) else None
        last_dev = float(np.abs(joint_pos[-1] - STAND_JOINTS).max()) if len(joint_pos) else None
        run = run_metadata(root, bundle.replace('dance_', '')) if bundle.startswith('dance_') else \
            dict(ep_s=None, scale=None, export_dir=None)

        reasons = []
        if first_dev is None or first_dev > STAND_TOLERANCE_RAD:
            reasons.append('首帧不在标准站姿')
        if last_dev is None or last_dev > STAND_TOLERANCE_RAD:
            reasons.append('末帧不在标准站姿')
        beat_ok = False
        if beat is None:
            reasons.append('未检测到明确节拍')
        else:
            beat_ok = beat['cv'] <= 0.10 and abs(beat['beat_s'] / args.grid
                                                - round(beat['beat_s'] / args.grid)) <= 1e-6
            if not beat_ok:
                reasons.append('拍长不在 %.3f 网格上（或节奏不规整）' % args.grid)
        motions.append(dict(
            id=bundle.replace('dance_', ''), bundle=bundle,
            frames=len(joint_pos), fps=fps, clip_s=round(clip_s, 4),
            loop=(manifest.get('loop') or {}).get('mode'),
            beat_s=None if beat is None else round(beat['beat_s'], 4),
            beat_count=None if beat is None else beat['beat_count'],
            beat_cv=None if beat is None else round(beat['cv'], 4),
            beats=[] if beat is None else beat['beats'],
            first_dev=None if first_dev is None else round(first_dev, 4),
            last_dev=None if last_dev is None else round(last_dev, 4),
            ep_s=run['ep_s'], scale=run['scale'], export_dir=run['export_dir'],
            safe=not reasons, reasons=reasons, beat_on_grid=beat_ok,
            preview=preview_path(root, bundle),
            signal=activity_curve(joint_pos),
            curves=curves, curve_names=curve_names, curve_points=CURVE_POINTS))

    payload = dict(generated_at=__import__('datetime').datetime.now().isoformat(timespec='seconds'),
                   project_root=str(root), grid_default=args.grid,
                   stance_tolerance_rad=STAND_TOLERANCE_RAD, motions=motions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + '\n')
    safe = [item for item in motions if item['safe']]
    print('已写出 %s' % args.out)
    print('  运动包 %d 个 | 可串播 %d 个 | 有预览 %d 个'
          % (len(motions), len(safe), sum(1 for item in motions if item['preview'])))
    families = {}
    for item in safe:
        families.setdefault(item['beat_s'], []).append(item['id'])
    for beat_s, ids in sorted(families.items()):
        print('  拍长 %-7s : %2d 条  %s' % ('%s s' % beat_s, len(ids), ', '.join(ids)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
