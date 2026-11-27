"""Explicit G1 MuJoCo Warp entrypoint; resource checks do not certify training."""
from datetime import datetime, timezone
import json
from pathlib import Path

from rl_infra.config.runtime import ConfigurationError


def train(experiment, args):
    c = experiment.config
    if c.robot.name == 'go2_12dof_reference':
        raise ConfigurationError(
            'The Go2 tracking_shared training route has been retired. Use the go2_shared '
            'composition and explicitly configure observation terms/history/future windows; '
            'legacy two-input checkpoints cannot be resumed.'
        )
    if c.sim.backend != 'mujoco_warp':
        raise ConfigurationError('G1 tracking supports MuJoCo Warp only; '
                                 'Isaac PhysX tracking is not implemented. No backend fallback is permitted')
    if args.gui or args.rerun_url or args.rerun_recording_id:
        raise ConfigurationError('G1 MuJoCo Warp training is headless; GUI/Rerun is not implemented')
    resources = experiment.resources(strict=True)
    if args.preflight:
        print(json.dumps({'status': 'preflight_passed', 'scope': 'resource_metadata_and_configuration',
                          'simulation_verified': False, 'runtime_verified': False,
                          'training_quality_verified': False, 'resources': resources}, indent=2))
        return 0
    name = args.run_name or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    if not name or name in ('.', '..') or '/' in name or '\\' in name:
        raise ValueError('--run-name must be a directory name, not a path')
    from .runner import run
    output = Path(experiment.paths()['machine.runs_dir']) / c.name / name
    result = run(experiment, output)
    print(json.dumps({'output': str(output), **result}, indent=2))
    return 0
