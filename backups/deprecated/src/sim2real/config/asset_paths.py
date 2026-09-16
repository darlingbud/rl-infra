"""Archived historical asset path aliases; current contracts use exact paths."""
from pathlib import PurePosixPath

from omegaconf import OmegaConf


GO2_DIRECTORY_ALIASES = {
    'b56123ea2bf0': 'mujoco',
    'b56123ea2bf0-grounded': 'mujoco_grounded',
    'isaaclab-urdf-9d22e9df': 'isaaclab',
    'isaaclab-urdf-mjcf': 'mujoco_training',
}


def normalize_asset_paths(config):
    """Update only known project-relative model paths in a mutable config."""
    for key in ('robot.asset_manifest', 'robot.models.mujoco.asset_manifest',
                'robot.models.isaaclab.asset_manifest'):
        value = OmegaConf.select(config, key)
        if value is None:
            continue
        parts = PurePosixPath(value).parts
        if len(parts) >= 5 and parts[:3] == ('assets', 'robots', 'go2'):
            replacement = GO2_DIRECTORY_ALIASES.get(parts[3])
            if replacement:
                OmegaConf.update(config, key, str(PurePosixPath(*parts[:3], replacement, *parts[4:])))
