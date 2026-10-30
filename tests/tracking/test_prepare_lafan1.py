"""The public source CSV conversion preserves full-clip data and timing."""
import json

import h5py
import numpy as np
import pytest

from rl_infra.environment.motion.prepare_reference_lafan1 import prepare,resample_csv


def raw_motion():
    t = np.arange(61)/30
    yaw = .7+.2*t
    result = np.zeros((61,36))
    result[:,:3] = np.stack((t+3,t*.2-1,t*0+.8),-1)
    result[:,5:7] = np.stack((np.sin(yaw/2),np.cos(yaw/2)),-1)
    result[:,7:] = np.sin(t[:,None]+np.arange(29))*.1
    return result


def test_resample_and_full_clip_provenance(tmp_path):
    source = tmp_path/'source'
    source.mkdir()
    raw = raw_motion()
    np.savetxt(source/'walk.csv',raw,delimiter=',')
    output = tmp_path/'converted'
    report = prepare(source,output,expected_clips=1)
    assert report['clips'] == 1 and report['frames'] == 101
    metadata = json.loads((output/'manifest.json').read_text())
    assert metadata['clips']['walk']['length'] == 101
    assert metadata['root_quaternion_order'] == 'xyzw'
    assert metadata['provenance']['files'][0]['source_frames'] == 61
    with h5py.File(output/'motions.h5') as stream:
        np.testing.assert_allclose(stream['ref_root_pos'][0],raw[0,:3])
        np.testing.assert_allclose(stream['ref_root_pos'][-1],raw[-1,:3])
        assert stream['ref_dof_pos'].shape == (101,29)
    with pytest.raises(ValueError,match='empty output'): prepare(source,output,expected_clips=1)


@pytest.mark.parametrize('mutation',['zero_quaternion','nan','shape','single'])
def test_converter_rejects_invalid_input(mutation):
    raw = raw_motion()
    if mutation == 'zero_quaternion': raw[1,3:7] = 0
    if mutation == 'nan': raw[0,0] = np.nan
    if mutation == 'shape': raw = raw[:,:35]
    if mutation == 'single': raw = raw[:1]
    with pytest.raises(ValueError): resample_csv(raw)
