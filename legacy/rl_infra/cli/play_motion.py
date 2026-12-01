"""Preview a reference trajectory with the configured MuJoCo model."""
import argparse
import json
import sys

from rl_infra.config.experiment import compose_experiment, project_path
from rl_infra.environment.motion.playback import PlaybackClock


def _loop_transform(player, args):
    """如实记录"显示用的每圈增量"：预览允许比训练多一层显示偏差，但输出里要写清楚。"""
    import math
    cycle = player.sampler.cycle
    if cycle is None:
        return {'requested': args.loop_transform, 'applied': False}
    return {'requested': args.loop_transform, 'applied': True,
            'yaw_deg': math.degrees(float(cycle['yaw_rad'])),
            'translation_w': cycle['translation_w'],
            'joint_residual_rad': cycle['joint_residual_rad']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root')
    parser.add_argument('--motion', help='Source/training package, relative to project root; defaults to motion.bundle')
    parser.add_argument('--speed', type=float, default=1.0, help='0.1 to 4.0, default 1')
    parser.add_argument('--hold', type=float, default=0.2, help='Unpaused wall seconds at the final frame, default 0.2')
    parser.add_argument('--paused', action='store_true')
    parser.add_argument('--video', help='Render reference to an MP4 file without opening a window')
    parser.add_argument('--cycles', type=int, default=3, help='Number of cycles for video export')
    parser.add_argument('--loop-transform', choices=('none', 'derive'), default='none',
                        help='derive: wrap each repeat by the measured base pose delta, so a '
                             'turning/travelling clip repeats continuously instead of snapping back')
    parser.add_argument('--headless-check', action='store_true', help='Check all frames and interpolation without a window')
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_intermixed_args(argv)
    try:
        experiment = compose_experiment(args.project_root, args.overrides)
        asset = experiment.paths()['sim.robot.models.mujoco.asset_manifest']
        motion = project_path(experiment.root, args.motion) if args.motion else experiment.paths()['motion.bundle']
        if asset is None or motion is None:
            raise ValueError('Select sim.robot.models.mujoco.asset_manifest and --motion (or motion.bundle)')
        from rl_infra.backends.mujoco.playback import ReferencePlayer
        player = ReferencePlayer(motion, asset, experiment.config.sim.robot.models.mujoco.timestep,
                                 experiment.config.motion.loop_stationary_s,
                                 experiment.config.motion,
                                 cycle_transform=args.loop_transform == 'derive')
        clock = PlaybackClock(player.sampler.duration, args.speed, args.hold, args.paused)
        if args.video:
            if args.paused:
                raise ValueError('--paused cannot be combined with --video')
            result = player.video(args.video, clock, args.cycles)
            print(json.dumps({**result, 'loop_transform': _loop_transform(player, args)},
                             ensure_ascii=False))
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
