"""Backend-free selection of one deployment reference from a trained motion library."""
from pathlib import Path

from rl_infra.environment.motion.validation import inspect_motion


def select_trained_motion(config, metadata, root, motion_name=None):
    """Select one saved clip and reject references absent from the training contract."""
    candidates = [str(config.motion.bundle), *map(str, config.motion.bundles or [])]
    if motion_name:
        requested = str(motion_name).strip()
        matches = [item for item in candidates
                   if item == requested or Path(item).name == requested
               or (item[len('assets/motions/'):] if item.startswith('assets/motions/') else item)
               == requested]
        if len(matches) != 1:
            available = ', '.join(Path(item).name for item in candidates)
            reason = 'not in the training library' if not matches else 'ambiguous'
            raise ValueError(f'--motion {requested!r} is {reason}; available: {available}')
        selected = matches[0]
    else:
        selected = candidates[0]
    motion = inspect_motion(Path(root)/selected)
    saved = metadata['motion_hashes']
    identities = (saved.values() if saved and all(isinstance(value,dict) for value in saved.values())
                  else [saved])
    if motion.hashes not in identities:
        raise ValueError('Selected reference was not part of the exported training motion library')
    from rl_infra.environment.motion.contract import reorder_joints
    motion.arrays = reorder_joints(motion.arrays, metadata['joint_names'])
    config.motion.bundle = selected
    config.motion.bundles = []
    return motion
