"""Experimental 165-D external Mimic adapter; this CLI is simulation-only.

CSV order is an explicitly accepted hypothesis, not a verified training contract.
The separate external_mimic_real diagnostic reuses this explicit hypothesis;
never fabricate an infra export manifest or change production loaders globally.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

NAMES = [f'{leg}_{part}_joint' for part in ('hip', 'thigh', 'calf')
         for leg in ('FL', 'FR', 'RL', 'RR')]
TERMS = [('motion_command', 24), ('motion_anchor_ori_b', 6),
         ('base_ang_vel', 3), ('joint_pos_rel', 12), ('joint_vel_rel', 12),
         ('last_action', 12), ('motion_lookahead', 96)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(package, output, root):
    import yaml
    from rl_infra.cli.sdk_validate import SDK_NAMES
    package = package.resolve()
    cfg = yaml.safe_load((package / 'params/deploy.yaml').read_text())
    config_path = package / 'config.yaml'
    if config_path.is_file():
        states = yaml.safe_load(config_path.read_text())['FSM']
        mimic_names = [name for name, value in states['_'].items() if value.get('type') == 'Mimic']
        if len(mimic_names) != 1:
            raise ValueError('Expected exactly one Mimic state in external package')
        fsm = states[mimic_names[0]]
        # Packages retain upstream absolute paths; use the named bundled CSV only.
        motion_path = package / 'params' / Path(fsm['motion_file']).name
        if not motion_path.is_file():
            raise FileNotFoundError(motion_path)
    else:
        # m1zdr_deploy_* layout: config.yaml is a deployment-side FSM file and is not shipped
        # inside the package. Fall back to that layout's own convention -- the single reference
        # CSV under params/ -- to infer motion_file / fps / time_end. A package that does carry
        # config.yaml still wins, and the fps assertion below applies to both paths.
        csvs = sorted((package / 'params').glob('*.csv'))
        if len(csvs) != 1:
            raise FileNotFoundError('no config.yaml and not exactly one params/*.csv: '
                                    + ', '.join(p.name for p in csvs))
        motion_path = csvs[0]
        frames = sum(1 for _ in motion_path.open())
        fsm = dict(fps=50.)
        print(f'[external] 包内无 config.yaml，按 m1zdr_deploy_* 约定推断: '
              f'motion_file={motion_path.name} fps={fsm["fps"]:.0f} time_end={frames*0.02:.3f}s')
    assert [SDK_NAMES[int(i)] for i in cfg['joint_ids_map']] == NAMES
    assert list(cfg['observations']) == [n for n, _ in TERMS]
    for name, width in TERMS:
        term = cfg['observations'][name]
        assert len(term['scale']) == width and np.allclose(term['scale'], 1)
        assert term['history_length'] == 1 and term['clip'] is None
    assert cfg['observations']['motion_lookahead']['params']['lookahead'] == 8
    assert cfg['step_dt'] == .02 and fsm['fps'] == 50
    action = cfg['actions']['JointPositionAction']
    assert action['clip'] is None
    files = [f for f in (package / 'exported/policy.onnx', motion_path,
                         package / 'params/deploy.yaml', config_path) if f.is_file()]
    a = np.loadtxt(files[1], delimiter=',')
    assert a.ndim == 2 and a.shape[1] == 19 and len(a) > 8 and np.isfinite(a).all()
    assert np.allclose(np.linalg.norm(a[:, 3:7], axis=1), 1, atol=1e-5)
    asset = json.loads((root / 'assets/robots/go2/isaaclab/asset_manifest.json').read_text())
    lo = [asset['joints'][n]['lower'] for n in NAMES]
    hi = [asset['joints'][n]['upper'] for n in NAMES]
    assert np.all((a[:, 7:] >= lo) & (a[:, 7:] <= hi))
    assumptions = ['CSV already in policy order FL FR RL RR grouped by joint type',
                   'forward-difference reference velocity; repeat final derivative',
                   'future frames +1..+8 clamped; current-frame residual target',
                   'clip repeats; lookahead clamps within each cycle; yaw aligned once at start',
                   'native Unitree MuJoCo dynamics, not upstream training dynamics',
                   'action offset unresolved: yaml says default_joint_pos, tool applies reference+scale*raw']
    if not config_path.is_file():
        assumptions.append('no config.yaml: motion_file/fps=50/time_end inferred from the single params CSV')
    c = dict(model=str(package), names=NAMES, dt=.02, base=0,
             kp=cfg['stiffness'], kd=cfg['damping'], scale=action['scale'],
             default_joint_pos=cfg['default_joint_pos'], lower=lo, upper=hi,
             action=dict(squash='none', clip=None, scale=action['scale'], clip_target_to_limits=False),
             assumptions=assumptions,
             files={str(p): digest(p) for p in files})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        json.dump(c, f, indent=2)
    print('Prepared experimental joint-order hypothesis (not hardware certification):', output)


class Observation:
    def __init__(self, reference, default):
        self.r = reference
        self.default = np.asarray(default)
        self.sample_dt = .02

    def reset(self):
        pass

    def index(self, step):
        return int(step) % len(self.r['joint_pos'])

    def times(self, step, offsets):
        # Existing SDK logger requests [1] for its next-frame convention.
        return np.full(len(offsets), self.index(step) * self.sample_dt)

    def target_reference(self, step):
        return self.r['joint_pos'][self.index(step)]

    def frame_index(self, step):
        return self.index(step)

    def reference_quaternion(self, step):
        return self.r['body_quat_w'][self.index(step), 0]

    def build(self, *, step, base_quat, omega_body, q, dq, raw):
        from rl_infra.artifacts.kinematics import quaternion_matrix
        i = self.index(step)
        rot = quaternion_matrix(base_quat).T @ quaternion_matrix(self.r['body_quat_w'][i, 0])
        # Preserve the packaged lookahead convention: clamp, not wrap.
        future = [self.r['joint_pos'][min(i + k, len(self.r['joint_pos']) - 1)]
                  for k in range(1, 9)]
        obs = np.concatenate([self.r['joint_pos'][i], self.r['joint_vel'][i],
                              rot[:, :2].reshape(-1), omega_body, np.asarray(q)-self.default,
                              dq, raw, np.asarray(future).reshape(-1)]).astype(np.float32)[None]
        if obs.shape != (1, 165) or not np.isfinite(obs).all():
            raise ValueError('Invalid external observation')
        return obs


def load_runtime(path):
    import onnxruntime as ort
    c = json.loads(path.read_text())
    for p, sha in c['files'].items():
        if digest(p) != sha:
            raise ValueError('External package changed: ' + p)
    p = Path(c['model'])
    motion_files = [Path(name) for name in c['files'] if Path(name).suffix == '.csv']
    if len(motion_files) != 1:
        raise ValueError('Expected exactly one hash-verified reference CSV')
    a = np.loadtxt(motion_files[0], delimiter=',')
    q = a[:, 7:].astype(np.float32)
    dq = np.diff(q, axis=0) / c['dt']
    r = dict(joint_pos=q, joint_vel=np.vstack([dq, dq[-1:]]),
             body_quat_w=a[:, [6, 3, 4, 5]][:, None, :].copy(), fps=50.)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(p/'exported/policy.onnx'), opts, providers=['CPUExecutionProvider'])
    assert [(x.name, x.shape) for x in session.get_inputs()] == [('obs', [1, 165])]
    assert session.get_outputs()[0].shape == [1, 12]

    class Policy:
        def get_inputs(self):
            return session.get_inputs()

        def run(self, outputs, feed):
            return session.run(outputs, {'obs': feed['observation_history']})

    return c, r, Policy(), Observation(r, c['default_joint_pos'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', type=Path)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--simulate', action='store_true', help='Run local lo/domain77 ONLY')
    p.add_argument('--duration', type=float, default=30.,
                   help='Total simulation seconds; reference repeats automatically (default 30)')
    args, extra = p.parse_known_args()
    root = Path(__file__).resolve().parents[2]
    if args.package:
        prepare(args.package, args.runtime, root)
        return
    c, r, _, _ = load_runtime(args.runtime)
    clip_duration = len(r['joint_pos']) * c['dt']
    duration = args.duration
    if not np.isfinite(duration) or duration <= 0:
        p.error('--duration must be finite and positive')
    if args.simulate and (args.runtime.parent / 'sdk_metrics.csv').exists():
        p.error('sdk_metrics.csv already exists; prepare a fresh runtime directory to preserve prior data')
    print(f'Repeating {len(r["joint_pos"])} frames ({clip_duration:.3f}s), '
          f'total duration {duration:.3f}s; lookahead clamps at each cycle end; '
          'no state/action reset or yaw realignment between cycles')
    from rl_infra.cli import sdk_validate
    # Scoped to this diagnostic process; leave production loaders unchanged.
    sdk_validate.load_runtime = load_runtime
    # Build the run namespace from the shared argument definition instead of hand-listing fields:
    # a hand-written SimpleNamespace silently misses flags that run() reads unconditionally
    # (--sequence plus the stand/segment set), which is exactly how this entry broke.
    run_parser=argparse.ArgumentParser(prog='external_mimic_sdk', add_help=False)
    sdk_validate.add_run_arguments(run_parser)
    # Forward any extra run flags (--rl-ramp / --stand-pose / --joint-speed-mode ...) so the
    # external entry speaks exactly the same flag language as onnxplay.sh instead of a private subset.
    simulator = os.environ.get('SIM2REAL_SIMULATOR')
    if not simulator:
        raise SystemExit('--simulate 需要 unitree_mujoco 可执行文件：'
                         '用环境变量 SIM2REAL_SIMULATOR 指定（仿真器不在本仓库内）')
    ns=run_parser.parse_args([str(args.runtime), '--simulator', simulator]+list(extra))
    ns.dry_run=not args.simulate
    ns.duration=duration
    # 站立 2 s → 保持 1 s → 进入 RL（与实机入口 external_mimic_real 的时序对齐）。
    ns.stand_time=2.
    ns.stand_hold=1.
    sdk_validate.run(ns)


if __name__ == '__main__':
    main()
