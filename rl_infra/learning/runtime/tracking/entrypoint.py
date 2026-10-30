"""Fail closed until the new physical lifecycle has passed integration tests."""
from rl_infra.config.runtime import ConfigurationError


def train(experiment, args):
    experiment.resources(strict=True)
    raise ConfigurationError(
        'tracking_shared: the physical runner/data adapter passed synthetic MuJoCo Warp smoke tests; '
        'real G1 motion acceptance, PhysX and Go2 integration remain incomplete. '
        'No simulation or training was started; --preflight does not bypass this gate.'
    )
