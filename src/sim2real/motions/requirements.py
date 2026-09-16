"""Reward-specific reference requirements, independent of Torch and simulators."""
from sim2real.motions.validation import require
import math


def check_training_rate(motion):
    """Current training contract: 50 Hz references; never silently resample."""
    fps = float(motion.arrays['fps'])
    require(math.isfinite(fps) and math.isclose(fps,50.,rel_tol=0.,abs_tol=1e-8),
            'motion.fps', 'training reference must be 50 Hz; preprocess the asset before training')


def check_reward_reference(reward, motion, asset):
    require(reward.kind == 'zest', 'reward.kind', 'only the current ZEST contract is supported')
    settings = reward.zest
    path = 'reward.zest.keybody_names'
    names = list(settings.keybody_names)
    require(motion.manifest['base_body_name'] not in names, path,
            'base is tracked separately and must not be repeated as a keybody')
    for source, available in [('asset',asset['body_names']), ('motion',motion.arrays['body_names'].tolist())]:
        missing = sorted(set(names)-set(available))
        require(not missing, f'{path} ({source})',
                f'missing keybodies {missing}; supply body_pos_w/body_quat_w for every selected body')
    if 'feet_slip' in reward.terms:
        require('contact_names' in motion.arrays and 'contact_state' in motion.arrays,
                'motion.contacts', 'foot slip requires reference contact labels')
        contact_names = motion.arrays['contact_names'].tolist()
        missing = sorted(set(names)-set(contact_names))
        require(not missing, 'reward.zest.keybody_names (contacts)',
                f'missing contact labels {missing}; foot slip requires one label per keybody')
        indices = [contact_names.index(name) for name in names]
        labels = motion.arrays['contact_state'][:,indices]
        require(bool(((labels == 0) | (labels == 1)).all()), 'motion.contact_state',
                'foot slip requires known binary contact labels for every selected keybody')
