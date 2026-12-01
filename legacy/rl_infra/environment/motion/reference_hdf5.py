"""Complete HoloMotion v2 clips, without importing its training framework.

The manifest owns order and timing. This adapter intentionally accepts only the
50 Hz G1 reference contract; it never splits, pads or resamples these clips.
CSV resampling remains in MotionLib. Velocities/FK are recomputed there from the
normalized poses, as in HoloMotion's reference_tracking MotionLib.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Clip:
    name: str
    shard: int
    start: int
    length: int


@dataclass(frozen=True)
class Manifest:
    path: Path
    shards: tuple[Path, ...]
    clips: tuple[Clip, ...]


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'motion manifest: duplicate key {key!r}')
        result[key] = value
    return result


def read_manifest(path, *, joint_names, minimum_frames):
    """Validate metadata without Torch, h5py or simulator imports."""
    path = Path(path).resolve()
    metadata = json.loads(path.read_text(), object_pairs_hook=_unique_object)
    if not isinstance(metadata, dict):
        raise ValueError('motion manifest: expected object')
    if metadata.get('dof_names') != list(joint_names):
        raise ValueError('motion.dof_names: source SDK joint order required')
    if metadata.get('root_quaternion_order') != 'xyzw':
        raise ValueError('motion.quaternion_order: expected xyzw')
    if type(metadata.get('motion_fps')) not in (int, float) or metadata['motion_fps'] != 50:
        raise ValueError('motion.fps: expected 50 Hz')
    if type(minimum_frames) is not int or minimum_frames < 2:
        raise ValueError('minimum_frames: expected integer >= 2')
    entries = metadata.get('hdf5_shards')
    if not isinstance(entries, list) or not entries:
        raise ValueError('motion.hdf5_shards: expected nonempty list')
    shards = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get('file'), str) or not entry['file']:
            raise ValueError('motion.hdf5_shards: each shard requires a file')
        target = (path.parent / entry['file']).resolve()
        if not target.is_relative_to(path.parent) or not target.is_file():
            raise ValueError(f'motion.hdf5_shards: missing or out-of-bundle shard {entry["file"]}')
        if target in shards:
            raise ValueError('motion.hdf5_shards: duplicate shard')
        shards.append(target)
    entries = metadata.get('clips')
    if not isinstance(entries, dict) or not entries:
        raise ValueError('motion.clips: expected named nonempty complete clips')
    clips, intervals = [], [[] for _ in shards]
    for name, entry in entries.items():
        if not name or not isinstance(entry, dict):
            raise ValueError('motion.clips: expected named clip object')
        for key in ('shard', 'start', 'length'):
            if type(entry.get(key)) is not int:
                raise ValueError(f'motion.clips.{name}.{key}: explicit integer required')
        shard, start, length = (entry[k] for k in ('shard', 'start', 'length'))
        if not 0 <= shard < len(shards) or start < 0 or length < minimum_frames:
            raise ValueError(f'motion.clips.{name}: invalid shard/start or fewer than {minimum_frames} frames')
        details = entry.get('metadata', {})
        if not isinstance(details, dict):
            raise ValueError(f'motion.clips.{name}.metadata: expected object')
        # The original reader consumes per-clip fps, not the top-level fps.
        fps = details.get('motion_fps', entry.get('motion_fps'))
        if type(fps) not in (int, float) or not math.isfinite(fps) or fps != 50:
            raise ValueError(f'motion.clips.{name}.motion_fps: explicit 50 Hz required')
        intervals[shard].append((start, start + length, name))
        clips.append(Clip(name, shard, start, length))
    for spans in intervals:
        spans.sort()
        for left, right in zip(spans, spans[1:]):
            if left[1] > right[0]:
                raise ValueError(f'motion.clips: overlapping clips {left[2]!r} and {right[2]!r}')
    return Manifest(path, tuple(shards), tuple(clips))


def read_complete_clips(manifest, *, normalize_initial_xy, normalize_initial_yaw):
    """Return CPU float32 (position, WXYZ orientation, SDK joint positions).

    Each HDF5 handle closes before yielding. External/virtual datasets are
    rejected so the bundle metadata cannot conceal an additional file source.
    """
    import h5py
    import numpy as np
    import torch

    for clip in manifest.clips:
        values = []
        with h5py.File(manifest.shards[clip.shard], 'r') as stream:
            total = None
            for name, width in (('ref_root_pos', 3), ('ref_root_rot', 4), ('ref_dof_pos', 29)):
                if not isinstance(stream.get(name, getlink=True), h5py.HardLink):
                    raise ValueError(f'{clip.name}: missing or indirect dataset {name}')
                dataset = stream[name]
                if not isinstance(dataset, h5py.Dataset) or dataset.is_virtual or dataset.external:
                    raise ValueError(f'{clip.name}: expected in-bundle dataset {name}')
                if dataset.ndim != 2 or dataset.shape[1] != width:
                    raise ValueError(f'{clip.name}: {name} must have shape (frames, {width})')
                if total is not None and total != dataset.shape[0]:
                    raise ValueError(f'{clip.name}: inconsistent dataset lengths')
                total = dataset.shape[0]
                if clip.start + clip.length > total:
                    raise ValueError(f'{clip.name}: declared clip exceeds {name}')
                if dataset.dtype != np.float32 and dataset.dtype.kind not in 'iu':
                    raise ValueError(f'{clip.name}: {name} expected float32 or integer dtype')
                value = torch.from_numpy(np.asarray(dataset[clip.start:clip.start + clip.length])).float()
                if not torch.isfinite(value).all():
                    raise ValueError(f'{clip.name}: nonfinite {name}')
                values.append(value)
            if 'frame_flag' in stream:
                if not isinstance(stream.get('frame_flag',getlink=True),h5py.HardLink):
                    raise ValueError(f'{clip.name}: indirect frame_flag')
                flags_dataset = stream['frame_flag']
                if not isinstance(flags_dataset,h5py.Dataset) or flags_dataset.is_virtual or flags_dataset.external:
                    raise ValueError(f'{clip.name}: expected in-bundle frame_flag')
                flags = flags_dataset[clip.start:clip.start + clip.length]
                # A complete clip cannot contain another reset boundary.
                if flags.shape not in ((clip.length,), (clip.length, 1)):
                    raise ValueError(f'{clip.name}: invalid frame_flag shape')
                flags = flags.reshape(-1)
                if flags[0] != 0 or flags[-1] != 2 or not np.all(flags[1:-1] == 1):
                    raise ValueError(f'{clip.name}: frame_flag is not a complete clip')
        p, xyzw, joints = values
        if not torch.allclose(xyzw.norm(dim=-1), torch.ones(clip.length), atol=1e-4, rtol=0):
            raise ValueError(f'{clip.name}: root quaternion must be unit length')
        if normalize_initial_xy:
            p[:, :2] -= p[0, :2].clone()
        if normalize_initial_yaw:
            x, y, z, w = xyzw[0]
            yaw = torch.atan2(2 * (w*z + x*y), w*w + x*x - y*y - z*z)
            c, s = torch.cos(yaw), torch.sin(yaw)
            px, py = p[:, 0].clone(), p[:, 1].clone()
            p[:, 0], p[:, 1] = c*px + s*py, -s*px + c*py
            # Left multiply by the inverse initial heading in XYZW order.
            sh, ch = torch.sin(-yaw/2), torch.cos(-yaw/2)
            x, y, z, w = xyzw.unbind(-1)
            xyzw = torch.stack((ch*x - sh*y, ch*y + sh*x, ch*z + sh*w, ch*w - sh*z), -1)
        yield clip.name, p, torch.cat((xyzw[:, 3:], xyzw[:, :3]), -1), joints
