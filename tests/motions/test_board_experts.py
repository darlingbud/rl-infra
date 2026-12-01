"""Lossless expert conversion, clip boundaries and hostile/corrupt source rejection."""
from pathlib import Path
import io
import json
import hashlib
import zipfile
import numpy as np
import pytest

from rl_infra.environment.motion.prepare_board_experts import build,CATALOG
from rl_infra.environment.motion.validation import inspect_motion,MotionValidationError

ROOT=Path(__file__).resolve().parents[2]
ASSET=ROOT/'assets/robots/go2/isaaclab/asset_manifest.json'


def archive(tmp_path,*,action='stand',bad_hash=False,wrong_count=False,duplicate=False):
    with np.load(ROOT/'assets/motions/go2_stand_10s/motion.npz',allow_pickle=False) as a:
        names=a['joint_names'].tolist(); bodies=a['body_names'].tolist()
        arrays={k:a[k][:5] for k in ('joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w')}
    for key,parent in [('base_pos_w','body_pos_w'),('base_quat_w','body_quat_w'),('base_lin_vel_w','body_lin_vel_w'),('base_ang_vel_w','body_ang_vel_w')]: arrays[key]=arrays[parent][:,bodies.index('base')]
    files={k:'assets/'+k+'.npy' for k in arrays}
    runtime=dict(robot='unitree_go2',reference=dict(fields=[dict(name='joint_pos',joint_names=names)]),
        annotations=dict(frontend_reference=dict(component_order='wxyz',rotation_direction='local_to_world',
            base_body_name='base',joint_names=names,body_names=bodies,fps=50.,fields=files)))
    motion=dict(identity=dict(action_id=action,action_version='v1'),reference=dict(fps=50.,frame_count=5))
    blob=io.BytesIO()
    with zipfile.ZipFile(blob,'w') as z:
        for key,value in arrays.items():
            data=io.BytesIO();np.save(data,value,allow_pickle=False);z.writestr('root/v1/'+files[key],data.getvalue())
        z.writestr('root/v1/runtime.json',json.dumps(runtime));z.writestr('root/v1/motion.json',json.dumps(motion))
        z.writestr('root/v1/policy.onnx',b'not-needed-for-expert-references')
    entry=dict(action_id=action,new_version='v1',sha256='0'*64 if bad_hash else hashlib.sha256(blob.getvalue()).hexdigest(),
               name='测试站立',frame_count=6 if wrong_count else 5,fps=50.)
    target=tmp_path/'backup.zip'
    with zipfile.ZipFile(target,'w') as z:
        z.writestr(CATALOG,json.dumps([entry,entry] if duplicate else [entry]))
        z.writestr(f'packages/{action}-v1.go2pkg.zip',blob.getvalue())
    return target,arrays


def test_lossless_complete_clip_and_explicit_estimated_contacts(tmp_path):
    source,arrays=archive(tmp_path); output=tmp_path/'dataset'
    result=build(source,ASSET,output,expected_clips=1)
    assert result['clip_count']==1 and result['total_frames']==5
    assert result['playback_duration_s']==.1 and result['sample_span_s']==.08
    motion=inspect_motion(output/'stand')
    assert motion.manifest['loop']=={'mode':'none'}
    for key in result['preserved_fields']:
        np.testing.assert_array_equal(motion.arrays[key],arrays[key])
    assert motion.arrays['contact_state'].shape==(5,4)
    assert set(np.unique(motion.arrays['contact_state'])) <= {0,1}
    assert 'estimated' in motion.manifest['contacts']['source']
    assert not list(output.rglob('*.onnx')) and not result['raw_actions_available']
    assert result['clips'][0]['reference_fk_position_max_m']<1e-5
    with pytest.raises(MotionValidationError,match='overwrite'): build(source,ASSET,output,expected_clips=1)


@pytest.mark.parametrize('kwargs,expected',[
    ({'bad_hash':True},'checksum'),({'wrong_count':True},'catalog/package'),
    ({'action':'../escape'},'safe single'),({'duplicate':True},'duplicate action')])
def test_corrupt_or_unsafe_source_leaves_no_partial_dataset(tmp_path,kwargs,expected):
    source,_=archive(tmp_path,**kwargs);output=tmp_path/'dataset'
    with pytest.raises(MotionValidationError,match=expected):
        build(source,ASSET,output,expected_clips=2 if kwargs.get('duplicate') else 1)
    assert not output.exists() and not (tmp_path/'escape').exists()


def test_54_config_preserves_all_independent_nonperiodic_clips():
    from rl_infra.config.experiment import compose_experiment
    from rl_infra.learning.preflight import preflight
    data=json.loads((ROOT/'assets/motions/board_actions54/dataset_manifest.json').read_text())
    for name in ('supermimic_go2_expert54','ppo_go2_expert54'):
        ex=compose_experiment(ROOT,['experiment='+name,'train.num_envs=4'])
        library,_,_,_=preflight(ex)
        assert len(library.clips)==54 and library.frame_count==18477
        assert library.identities==[f"{c['action_id']}@expert-{c['source_version']}" for c in data['clips']]
        assert not any(c.periodic for c in library.clips)
        assert library.frame_counts.tolist()==[c['frame_count'] for c in data['clips']]
