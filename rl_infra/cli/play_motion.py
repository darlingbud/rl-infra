"""Preview a reference trajectory with the configured MuJoCo model."""
import argparse
import json
import sys

from rl_infra.config.runtime import compose_experiment, project_path
from rl_infra.motions.playback import PlaybackClock


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root')
    parser.add_argument('--motion', help='Source/training package, relative to project root; defaults to motion.bundle')
    parser.add_argument('--speed', type=float, default=1.0, help='0.1 to 4.0, default 1')
    parser.add_argument('--hold', type=float, default=0.2, help='Unpaused wall seconds at the final frame, default 0.2')
    parser.add_argument('--paused', action='store_true')
    parser.add_argument('--video', help='Render reference to an MP4 file without opening a window')
    parser.add_argument('--cycles', type=int, default=3, help='Number of cycles for video export')
    parser.add_argument('--headless-check', action='store_true', help='Check all frames and interpolation without a window')
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_intermixed_args(argv)
    try:
        experiment = compose_experiment(args.project_root, args.overrides)
        asset = experiment.paths()['robot.models.mujoco.asset_manifest']
        motion = project_path(experiment.root, args.motion) if args.motion else experiment.paths()['motion.bundle']
        if asset is None or motion is None:
            raise ValueError('Select robot.models.mujoco.asset_manifest and --motion (or motion.bundle)')
        from rl_infra.backends.mujoco.playback import ReferencePlayer
        player = ReferencePlayer(motion, asset, experiment.config.robot.models.mujoco.timestep,
                                 experiment.config.motion.loop_stationary_s,
                                 experiment.config.motion)
        clock = PlaybackClock(player.sampler.duration, args.speed, args.hold, args.paused)
        if args.video:
            if args.paused:
                raise ValueError('--paused cannot be combined with --video')
            print(json.dumps(player.video(args.video, clock, args.cycles)))
        elif args.headless_check:
            print(json.dumps(player.check()))
        else:
            print(json.dumps({'model_compatibility': player.compatibility}, ensure_ascii=False))
            print('Kinematic reference preview. Space: pause/resume; Up/Down: speed; R: restart. Close window to exit.')
            player.show(clock)
        return 0
    except (ValueError, OSError, ImportError) as exc:
        print(f'Playback error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
