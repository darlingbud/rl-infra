"""Fail closed until the new physical lifecycle has passed integration tests."""
from rl_infra.config.runtime import ConfigurationError


def train(experiment, args):
    experiment.resources(strict=True)
    raise ConfigurationError(
        'tracking_shared: the physical runner/data adapter passed synthetic MuJoCo Warp smoke tests; '
        'source G1 PhysX and training-quality acceptance remain incomplete; '
        'qualified Go2/Isaac smoke uses experiment=supermimic_go2 or ppo_go2_shared. '
        'No simulation or training was started; --preflight does not bypass this gate.'
    )
