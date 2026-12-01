"""Isaac Lab closed-loop policy playback, not kinematic reference playback."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
import signal
import sys
import traceback


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',help='Export directory or its policy.pt')
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--num-envs',type=int,default=1)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--motion',help='Optional motion name under assets/motions')
    parser.add_argument('--start-mode',choices=('first','random'),default='first')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--duration',type=float,help='Simulation seconds; default: unlimited GUI, 10s headless')
    parser.add_argument('--preflight',action='store_true',help='Validate export and resources without launching Isaac Lab')
    parser.add_argument('--record-csv', type=Path, help='Fresh collection output directory; nominal profile, saved termination rules')
    parser.add_argument('--benchmark-discard', action='store_true', help='Diagnostic baseline: retain timings only, NOT a collection')
    args = parser.parse_args(argv)
    duration = args.duration if args.duration is not None else (10. if args.headless else 0.)
    if args.num_envs < 1 or not math.isfinite(duration) or duration < 0:
        parser.error('num-envs must be positive; duration must be finite and nonnegative')
    if args.record_csv and (args.num_envs != 1 or args.start_mode != 'first' or args.motion):
        parser.error('Collection requires one environment, first frame, and the saved motion')
    if args.record_csv and args.duration is None:
        duration = 60.
    if args.record_csv and duration <= 0:
        parser.error('Collection duration must be positive and finite')
    app, env, directory = None,None,None
    recorder = collector = None
    collection_status = 'error'
    stop_requested = False
    original_signals = {}
    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
    try:
        from rl_infra.validation.evaluation.isaaclab import prepare_playback
        experiment,motion,asset,model,manifest = prepare_playback(
            args.model,args.project_root,args.num_envs,args.device,args.motion,args.start_mode, bool(args.record_csv))
        c,paths = experiment.config,experiment.paths()
        if args.record_csv:
            from omegaconf import read_write
            with read_write(c):
                c.collection.duration_s = duration
                c.collection.output_dir = str(args.record_csv.resolve())
        if args.preflight:
            print(json.dumps({'status':'playback_preflight_passed','model':str(model),
                              'num_envs':c.train.num_envs,'start_mode':c.initialization.start_mode,
                              'reset_noise':False,'simulation_verified':False},indent=2))
            return 0
        import torch
        if args.device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; run on an Isaac Lab GPU machine')
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=args.headless, device=args.device).app
        if args.record_csv:
            # SimulationApp's default SIGINT handler can close Kit before our
            # finally block. Request a boundary stop instead, then drain CSV.
            for signum in (signal.SIGINT, signal.SIGTERM):
                original_signals[signum] = signal.signal(signum, request_stop)
        from rl_infra.backends.isaaclab.joint_env import JointReferenceEnv, environment_config
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        directory = experiment.snapshot(Path(paths['machine.runs_dir'])/c.name/f'play-{stamp}')
        env_cfg = environment_config(c,asset,Path(paths['sim.robot.models.isaaclab.asset_manifest']),motion,directory/'asset_cache')
        base = motion.arrays['body_names'].tolist().index(asset['base_body_name'])
        position = motion.arrays['body_pos_w'][0,base]
        env_cfg.viewer.eye = tuple(float(v) for v in position+[2.5,2.5,1.5])
        env_cfg.viewer.lookat = tuple(float(v) for v in position)
        env = JointReferenceEnv(env_cfg,c,motion,asset)
        if args.record_csv:
            from omegaconf import OmegaConf
            from rl_infra.validation.collection.recorder import Recorder, sha256
            from rl_infra.validation.collection.isaaclab import IsaacCollector
            recorder = Recorder(args.record_csv, dict(
                backend='isaaclab', model_sha256=sha256(model), normalization_sha256=None,
                benchmark_discard=args.benchmark_discard,
                normalization='embedded in hashed policy.pt', motion_hashes=motion.hashes,
                resolved_config=OmegaConf.to_container(c, resolve=True),
                policy_interface=json.loads((model.parent/'policy_interface.json').read_text()),
                joint_names=motion.arrays['joint_names'].tolist(), foot_names=list(c.task.foot_names),
                software_versions={'torch':torch.__version__}, hardware_calibration=None,
                clock_definitions={'host_monotonic_s':'host monotonic seconds', 'sim_time_s':'elapsed physics seconds since initial reset'},
                effective_randomization={'enabled':c.randomization.enabled,'gravity_m_s2':9.81,
                                         'initial_state_noise':False},
                signal_sources_units_frames={'state':'PhysX truth; SI; base link origin; wxyz quaternion; world positions relative to environment origin',
                                             'gyro_b':'true link angular velocity in body frame, not simulated IMU',
                                             'accelerometer_b':'unavailable; NaN', 'obs':'actual input; normalization inside policy'},
                requested_duration_s=duration, control_dt=env.step_dt))
            collector = IsaacCollector(recorder, env)
            env.collection_observer = collector
        import omni.usd
        from rl_infra.backends.isaaclab.play_visuals import configure_play_visuals
        configure_play_visuals(omni.usd.get_context().get_stage(),
                               motion.manifest['environment']['ground_height_m'])
        policy = torch.jit.load(str(model),map_location=env.device).eval()
        obs,_ = env.reset()
        steps,failures,timeouts = 0,0,0
        total_reward = torch.zeros((),device=env.device)
        limit = math.ceil(duration/env.step_dt) if duration else None
        with torch.inference_mode():
            while not stop_requested and app.is_running() and (limit is None or steps < limit):
                if env.sim.is_stopped():
                    break
                if not env.sim.is_playing():
                    env.sim.render()
                    continue
                start = time.monotonic()
                raw = policy(obs['policy'])  # Normalization is inside policy.pt.
                if raw.shape != (env.num_envs,len(asset['joints'])) or not bool(torch.isfinite(raw).all()):
                    raise ValueError('Invalid exported policy action')
                if collector is not None:
                    collector.pre_action(env, obs['policy'], raw)
                obs,rewards,failed,truncated,_ = env.step(raw)
                if recorder is not None:
                    elapsed = time.monotonic()-start
                    recorder.write('timing', {'step':steps, 'control_elapsed_s':elapsed,
                                             'overrun_s':max(0.,elapsed-env.step_dt)})
                total_reward += rewards.mean()
                failures += int(failed.sum())
                timeouts += int(truncated.sum())
                steps += 1
                if not args.headless:
                    time.sleep(max(0.,env.step_dt-(time.monotonic()-start)))
        result = {'status':'interrupted' if stop_requested else 'completed' if limit is not None and steps >= limit else 'stopped',
                  'model':str(model),'checkpoint':manifest['checkpoint'],
                  'num_envs':env.num_envs,'steps':steps,'simulation_seconds':steps*env.step_dt,
                  'failure_terminations':failures,'time_limit_or_motion_end':timeouts,
                  'mean_env_reward_sum':float(total_reward),'reset_noise':False,
                  'start_mode':c.initialization.start_mode,'directory':str(directory)}
        result['tracking_metrics'] = {key:value for key,value in env.metrics.drain().items()
                                     if key.startswith(('Tracking/','FootAmplitude/'))}
        (directory/'play_result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2), flush=True)
        collection_status = result['status']
        return 0
    except KeyboardInterrupt:
        collection_status = 'interrupted'
        return 130
    except Exception as exc:
        # Kit fast shutdown can exit before Python prints a re-raised exception.
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        if directory is not None:
            (directory/'play_error.json').write_text(json.dumps({'error':str(exc)})+'\n')
        raise
    finally:
        try:
            if recorder is not None:
                recorder.close(collection_status)
        finally:
            try:
                if env is not None:
                    env.close()
            finally:
                if app is not None:
                    app.close()
                for signum, handler in original_signals.items():
                    signal.signal(signum, handler)


if __name__ == '__main__':
    raise SystemExit(main())
