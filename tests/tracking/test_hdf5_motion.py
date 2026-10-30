"""Full clips, corrupted bundles and temporal boundaries."""
import json

import h5py
import numpy as np
import pytest
import torch

from rl_infra.environment.motion.reference_hdf5 import read_manifest, read_complete_clips
from rl_infra.environment.task.reference_tracking.motion import MotionLib
from rl_infra.environment.task.reference_tracking.robot import G1_JOINT_NAMES
from tests.tracking.test_source_reference import FixtureKinematics


def make_bundle(tmp_path):
    # Deliberately nonalphabetic clip order, nonzero shard offsets and headings.
    length = 64
    time = np.arange(2*length, dtype=np.float32)*.02
    yaw = .7 + time*.1
    p = np.stack((3+time*.1, -2+time*.02, .8+np.sin(time)*.01), -1)
    q = np.stack((yaw*0, yaw*0, np.sin(yaw/2), np.cos(yaw/2)), -1)
    joints = np.sin(time[:, None] + np.arange(29, dtype=np.float32)[None, :])*.02
    with h5py.File(tmp_path/'motion.h5', 'w') as stream:
        for name, value in zip(('ref_root_pos', 'ref_root_rot', 'ref_dof_pos'), (p,q,joints)):
            stream[name] = value.astype(np.float32)
        stream['frame_flag'] = np.tile([0]+[1]*62+[2], 2)
    metadata = dict(dof_names=G1_JOINT_NAMES, root_quaternion_order='xyzw', motion_fps=50,
        hdf5_shards=[dict(file='motion.h5')], clips={
            'z_clip': dict(shard=0, start=64, length=64, metadata=dict(motion_fps=50)),
            'a_clip': dict(shard=0, start=0, length=64, motion_fps=50)})
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps(metadata))
    return path, metadata, (p,q,joints)


def load(path, **options):
    return MotionLib.from_hdf5(path, FixtureKinematics(), 'cpu', minimum_frames=44,
                              normalize_initial_xy=options.get('xy', True),
                              normalize_initial_yaw=options.get('yaw', True))


def test_complete_clips_order_normalization_velocity_and_future(tmp_path):
    path, _, _ = make_bundle(tmp_path)
    motion = load(path)
    assert motion.names == ['z_clip', 'a_clip']
    assert motion.clip_start.tolist() == [0,64]
    assert motion.clip_end.tolist() == [63,127]
    torch.testing.assert_close(motion.root_p[[0,64], :2], torch.zeros(2,2), atol=1e-6, rtol=0)
    torch.testing.assert_close(motion.root_R[[0,64]], torch.eye(3).expand(2,3,3), atol=1e-6, rtol=0)
    assert motion.future_frames(torch.tensor([62,63,126,127]), 3).tolist() == [[63,63,63],[63,63,63],[127,127,127],[127,127,127]]
    assert torch.isfinite(motion.goal(torch.tensor([0,63,64,127]), 10)).all()
    # Central differences must never cross the concatenated clip boundary.
    for start,end in ((0,63),(64,127)):
        torch.testing.assert_close(motion.root_v[start], (motion.root_p[start+1]-motion.root_p[start])/.02)
        torch.testing.assert_close(motion.root_v[end], (motion.root_p[end]-motion.root_p[end-1])/.02)


@pytest.mark.parametrize('xy,yaw', [(False,False),(False,True),(True,False),(True,True)])
def test_normalization_options_are_consumed(tmp_path, xy, yaw):
    path, _, (p,q,_) = make_bundle(tmp_path)
    motion = load(path, xy=xy, yaw=yaw)
    if not xy and not yaw:
        torch.testing.assert_close(motion.root_p[:64], torch.from_numpy(p[64:]))
    if xy:
        torch.testing.assert_close(motion.root_p[0,:2], torch.zeros(2), atol=1e-6, rtol=0)
    if not yaw:
        assert abs(float(motion.root_R[0,1,0])) > .5
    else:
        torch.testing.assert_close(motion.root_R[0], torch.eye(3), atol=1e-6, rtol=0)


@pytest.mark.parametrize('mutation', ['negative_start','bool_shard','missing_fps','wrong_fps','overlap','short','outside','bad_order','duplicate'])
def test_manifest_rejects_ambiguous_or_inconsistent_metadata(tmp_path, mutation):
    path, m, _ = make_bundle(tmp_path)
    clip = m['clips']['a_clip']
    if mutation == 'negative_start': clip['start'] = -1
    if mutation == 'bool_shard': clip['shard'] = False
    if mutation == 'missing_fps': del clip['motion_fps']
    if mutation == 'wrong_fps': clip['metadata'] = {'motion_fps':30}
    if mutation == 'overlap': clip['start'] = 32
    if mutation == 'short': clip['length'] = 2
    if mutation == 'outside': m['hdf5_shards'][0]['file'] = '../motion.h5'
    if mutation == 'bad_order': m['dof_names'] = G1_JOINT_NAMES[::-1]
    path.write_text(json.dumps(m))
    if mutation == 'duplicate': path.write_text('{"clips":{},"clips":{}}')
    with pytest.raises(ValueError):
        load(path)


@pytest.mark.parametrize('mutation', ['overflow','nonfinite','nonunit','width','length','float64','internal_boundary','external'])
def test_hdf5_contents_are_validated(tmp_path, mutation):
    path, m, _ = make_bundle(tmp_path)
    if mutation == 'overflow':
        m['clips']['z_clip']['length'] = 65
        path.write_text(json.dumps(m))
    with h5py.File(tmp_path/'motion.h5', 'r+') as stream:
        if mutation == 'nonfinite': stream['ref_root_pos'][70,0] = np.nan
        if mutation == 'nonunit': stream['ref_root_rot'][70] = 0
        if mutation in ('width','length','float64','external'):
            del stream['ref_dof_pos']
            if mutation == 'external': stream['ref_dof_pos'] = h5py.ExternalLink('other.h5','data')
            else: stream['ref_dof_pos'] = np.zeros((127 if mutation == 'length' else 128, 28 if mutation == 'width' else 29), dtype=np.float64 if mutation == 'float64' else np.float32)
        if mutation == 'internal_boundary': stream['frame_flag'][70] = 0
    with pytest.raises(ValueError): load(path)
