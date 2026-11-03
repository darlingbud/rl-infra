"""Complete Board54 NPZ references with explicit order, hashes and clip boundaries."""
import hashlib
import json
from pathlib import Path


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_board_manifest(path, *, joint_names, minimum_frames):
    """Read metadata only; every consumed file must remain within the dataset."""
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if data.get('schema_version') != 'rl-infra.expert-reference-set.v1' or data.get('robot_interface_id') != 'go2-12dof-v1' or data.get('fps') != 50:
        raise ValueError('Expected 50 Hz Go2 expert-reference dataset')
    clips, assets, names = [], [path], set()
    for clip in data['clips']:
        name = clip['action_id']
        folder = (path.parent / clip['path']).resolve()
        if not folder.is_relative_to(path.parent) or name in names:
            raise ValueError('Duplicate or out-of-bundle reference clip')
        names.add(name)
        npz, meta = folder/'motion.npz', folder/'motion_manifest.json'
        if not npz.resolve().is_relative_to(path.parent) or not meta.resolve().is_relative_to(path.parent):
            raise ValueError('Reference symlink escapes dataset')
        for file, field in ((npz, 'motion_npz_sha256'), (meta, 'motion_manifest_sha256')):
            if _digest(file) != clip[field]:
                raise ValueError(f'Reference hash mismatch: {file}')
        m = json.loads(meta.read_text())
        if m['coordinates']['quaternion_order'] != 'wxyz' or m['sampling']['fps'] != 50 or m['sampling']['frames'] != clip['frame_count']:
            raise ValueError('Reference clock/quaternion mismatch')
        if clip['frame_count'] < minimum_frames:
            raise ValueError(f'{name}: fewer than {minimum_frames} frames')
        clips.append((name, npz, clip['frame_count']))
        assets.extend((npz, meta))
    if not clips or len(clips) != data['clip_count'] or sum(c[2] for c in clips) != data['total_frames']:
        raise ValueError('Reference dataset counts mismatch')
    from rl_infra.environment.task.reference_tracking.robot import GO2_JOINT_NAMES
    if list(joint_names) != GO2_JOINT_NAMES:
        raise ValueError('Go2 reference SDK order required')
    return clips, assets


def read_board_arrays(path, *, joint_names, minimum_frames):
    import numpy as np
    import torch
    clips, _ = read_board_manifest(path, joint_names=joint_names, minimum_frames=minimum_frames)
    for name, npz, length in clips:
        with np.load(npz, allow_pickle=False) as z:
            if len(z['joint_names']) != len(joint_names) or set(z['joint_names']) != set(joint_names) or list(z['body_names']) != ['base','FL_foot','FR_foot','RL_foot','RR_foot']:
                raise ValueError(f'{name}: joint/body order mismatch')
            expected = dict(joint_pos=(length,12), joint_vel=(length,12), body_pos_w=(length,5,3),
                            body_quat_w=(length,5,4), body_lin_vel_w=(length,5,3), body_ang_vel_w=(length,5,3))
            arrays = {}
            for key, shape in expected.items():
                a = z[key]
                if a.shape != shape or not np.isfinite(a).all():
                    raise ValueError(f'{name}: invalid {key}')
                if key in ('joint_pos', 'joint_vel'):
                    a = a[:, [list(z['joint_names']).index(n) for n in joint_names]]
                arrays[key] = torch.from_numpy(a.copy()).float()
            if not np.allclose(np.diff(z['timestamps']), .02, atol=1e-7, rtol=0):
                raise ValueError(f'{name}: timestamps are not 50 Hz')
            if not torch.allclose(arrays['body_quat_w'].norm(dim=-1), torch.ones(length,5), atol=1e-4, rtol=0):
                raise ValueError(f'{name}: quaternion is not unit length')
        yield name, arrays
