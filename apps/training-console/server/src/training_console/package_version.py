"""Human-readable package versions, frozen when a training job is created."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re


def package_version(iterations, created_at):
    if type(iterations) is not int or iterations < 1:
        raise ValueError('Package version requires positive integer training iterations')
    day = datetime.fromtimestamp(created_at, timezone(timedelta(hours=8))).strftime('%Y%m%d')
    return f'{day}.model{iterations - 1}'


def validate_checkpoint_version(version, checkpoint):
    # Existing assignments keep their original UUID version when retried.
    match = re.fullmatch(r'\d{8}\.model(\d+)', version)
    if match and Path(checkpoint).name != f'model_{int(match[1])}.pt':
        raise ValueError('Package version and exported checkpoint disagree')
