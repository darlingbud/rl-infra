"""Record one real-time IsaacLab policy rollout as an AMP-compatible motion bundle.

Reference cadence may change; saved PD gains, physics dt and policy dt do not.
Use a fresh process per rate. A fall or early reset rejects the entire rollout.
"""
import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='Validated TorchScript export directory')
    parser.add_argument('--output', type=Path, required=True, help='Fresh recording directory')
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--reference-rate', type=float, default=1.)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args(argv)
    from rl_infra.validation.collection.expert import rate_label, retime_reference, ExpertObserver, write_expert
    rate_label(args.reference_rate)
    from rl_infra.validation.evaluation.isaaclab import prepare_playback
    from rl_infra.environment.motion.validation import inspect_motion
    from rl_infra.learning.preflight import preflight
    from omegaconf import OmegaConf, read_write
    from rl_infra.environment.robot.robot_asset import sha256
    experiment, motion, asset, model, manifest = prepare_playback(args.model, args.project_root, 1, args.device)
    c = experiment.config
    if c.algorithm.name != 'mimic_ppo' or len(motion.clips) != 1:
        raise ValueError('Expert recording requires one Mimic reference clip')
    if c.motion.extend_mode != 'none' or c.motion.loop_mode != 'manifest' or c.motion.chain != 'none':
        raise ValueError('Generated, chained or overridden loops need explicit recording support')
    if c.observation.future_reference_offsets:
        raise ValueError('Cadence retiming for future-reference actors is not yet supported')
    original = inspect_motion(experiment.paths()['motion.bundle'])
    if original.manifest['loop']['mode'] != 'none':
        raise ValueError('Record one non-looping clip; do not concatenate episode resets')
    if args.preflight:
        print(json.dumps(dict(status='expert_preflight_passed', model=str(model), requested_rate=args.reference_rate,
                              simulation_verified=False, saved_pd=OmegaConf.to_container(c.robot, resolve=True)), indent=2))
        return 0
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    reference, effective_rate = retime_reference(experiment.paths()['motion.bundle'], args.output/'reference', args.reference_rate)
    # These are explicit evaluation-reference overrides, never edits to an export.
    original_robot = OmegaConf.to_container(c.robot, resolve=True)
    original_sim = OmegaConf.to_container(c.sim, resolve=True)
    with read_write(c):
        c.motion.bundle = str(args.output/'reference')
        c.motion.bundles = []
        c.task.episode_length_s = float(reference.arrays['timestamps'][-1])
        c.train.seed = 42
    motion, asset, _, _ = preflight(experiment)
    assert OmegaConf.to_container(c.robot, resolve=True) == original_robot
    assert OmegaConf.to_container(c.sim, resolve=True) == original_sim
    import torch
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise RuntimeError('CUDA unavailable; run expert recording on an IsaacLab GPU host')
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=not args.gui, device=args.device).app
    env = None
    report = dict(status='error', requested_rate=args.reference_rate, effective_rate=effective_rate,
                  model_sha256=sha256(model), checkpoint=manifest['checkpoint'],
                  pd_unchanged=True, robot=original_robot, sim=original_sim,
                  disturbances_enabled=False, observation_noise_enabled=False,
                  reference_horizon_override_s=c.task.episode_length_s, seed=42)
    try:
        from rl_infra.backends.isaaclab.joint_env import environment_config, JointReferenceEnv
        env_cfg = environment_config(c, asset, Path(experiment.paths()['sim.robot.models.isaaclab.asset_manifest']), motion, args.output/'asset_cache')
        env = JointReferenceEnv(env_cfg, c, motion, asset)
        policy = torch.jit.load(str(model), map_location=env.device).eval()
        observer = ExpertObserver(env, reference.arrays['body_names'].tolist(), reference.arrays['contact_names'].tolist())
        obs, _ = env.reset()
        observer.capture(env, initial=True)
        env.collection_observer = observer
        steps = len(reference.arrays['timestamps'])-1
        with torch.inference_mode():
            for _ in range(steps):
                if not app.is_running():
                    raise RuntimeError('Simulation closed before the clip completed')
                raw = policy(obs['policy'])
                if raw.shape != (1, len(reference.arrays['joint_names'])) or not bool(torch.isfinite(raw).all()):
                    raise ValueError('Invalid policy output')
                obs, _, _, _, _ = env.step(raw)
                if observer.failed or observer.timeout:
                    break
        # Raw states remain available even if the rollout is rejected.
        import numpy as np
        np.savez_compressed(args.output/'rollout_raw.npz', **{k: np.asarray([r[k] for r in observer.rows]) for k in observer.rows[0]})
        complete = len(observer.rows) == steps+1
        report.update(frames=len(observer.rows), expected_frames=steps+1, simulated_s=(len(observer.rows)-1)*env.step_dt,
                      failed=observer.failed, termination_reasons=observer.reasons,
                      tracking_metrics={k: v for k, v in env.metrics.drain().items() if k.startswith('Tracking/')})
        if observer.failed or not complete:
            report['status'] = 'rejected'
            return 2
        provenance = dict(motion_id=f'{original.manifest["motion_id"]}_expert_rate_{rate_label(args.reference_rate)}', seed=42,
                          inputs=[dict(path=str(model), sha256=sha256(model))],
                          parameters=dict(checkpoint=manifest['checkpoint'], requested_rate=args.reference_rate,
                                          effective_rate=effective_rate, control_dt=env.step_dt,
                                          saved_kp=original_robot['stiffness'], saved_kd=original_robot['damping'],
                                          policy='deterministic mean with embedded frozen normalization',
                                          randomization=False, automatic_resets_included=False,
                                          reference_horizon_override_s=c.task.episode_length_s))
        _, validation = write_expert(args.output/'expert', observer.rows, reference,
                                     Path(experiment.paths()['sim.robot.models.isaaclab.asset_manifest']), provenance)
        report.update(status='accepted', validation=validation, expert=str(args.output/'expert'))
        return 0
    except Exception as exc:
        report.update(status='error', error=str(exc))
        raise
    finally:
        (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)
        if env is not None:
            env.close()
        app.close()


if __name__ == '__main__':
    raise SystemExit(main())
