"""Lossless board deployment references -> native, independently indexed expert clips.

Keeps supplied state/velocity arrays; derives explicitly labelled contact estimates
from the target URDF. Never imports policies, fabricates raw actions, concatenates
clips, resamples, recenters trajectories, or turns one-shot motions into loops.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import zipfile

import numpy as np

from rl_infra.environment.motion.validation import (require,validate_arrays,MotionInspection,inspect_motion)
from rl_infra.environment.motion.prepare_npz import _infer_contacts,sphere_contact_points
from rl_infra.environment.robot.kinematics import forward,reference_fk_report
from rl_infra.environment.robot.robot_asset import resolve_asset,contained,sha256,check_motion_asset

VERSION='1.0.0'
CATALOG='records/supplement11/all54-manifest.json'
FIELDS=('joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w')
BASE_FIELDS={'base_pos_w':'body_pos_w','base_quat_w':'body_quat_w',
             'base_lin_vel_w':'body_lin_vel_w','base_ang_vel_w':'body_ang_vel_w'}


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def checked_id(value):
    require(isinstance(value,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',value)
            and value not in ('.','..'),'action_id','expected a safe single directory name')
    return value


def load_package(blob,entry,asset):
    """Read named fields in memory; archive paths are never extracted to disk."""
    require(hashlib.sha256(blob).hexdigest()==entry['sha256'],'package.sha256','catalog checksum mismatch')
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names=z.namelist()
        require(len(names)==len(set(names)),'package','duplicate ZIP paths')
        runtimes=[n for n in names if n.endswith('/runtime.json')]
        require(len(runtimes)==1,'runtime','expected exactly one runtime.json')
        prefix=runtimes[0][:-len('runtime.json')]
        runtime=json.loads(z.read(runtimes[0])); motion=json.loads(z.read(prefix+'motion.json'))
        require(runtime['robot']=='unitree_go2','robot','requires Go2 references')
        require(motion['identity']['action_id']==entry['action_id'] and
                motion['identity']['action_version']==entry['new_version'],'identity','catalog/package mismatch')
        front=runtime['annotations']['frontend_reference']
        require(front['component_order']=='wxyz' and front['rotation_direction']=='local_to_world',
                'coordinates','requires declared wxyz local-to-world rotations')
        require(front['base_body_name']==asset['base_body_name'],'base','asset mismatch')
        joints,bodies=front['joint_names'],front['body_names']
        desired_joints=asset['joint_sdk_names']
        desired_bodies=[asset['base_body_name']]+[p['body_name'] for p in asset['contacts']]
        require(len(joints)==len(set(joints)) and set(joints)==set(desired_joints),'joint_names','asset mismatch')
        require(len(bodies)==len(set(bodies)) and set(bodies)==set(desired_bodies),'body_names','asset mismatch')
        fps=float(front['fps']); count=entry['frame_count']
        require(fps==50. and fps==float(entry['fps']) and fps==float(motion['reference']['fps']),
                'fps','requires consistent 50 Hz references')
        require(type(count) is int and count>=2 and motion['reference']['frame_count']==count,
                'frame_count','catalog/package mismatch')
        runtime_joint=next(f['joint_names'] for f in runtime['reference']['fields'] if f['name']=='joint_pos')
        require(runtime_joint==joints,'joint_names','frontend/runtime mismatch')
        raw={}; hashes={}
        for key in (*FIELDS,*BASE_FIELDS):
            relative=front['fields'][key]
            require(not Path(relative).is_absolute() and '..' not in Path(relative).parts,
                    'reference.path','unsafe package path')
            data=z.read(prefix+relative)
            raw[key]=np.load(io.BytesIO(data),allow_pickle=False)
            hashes[relative]=hashlib.sha256(data).hexdigest()
            require(raw[key].dtype==np.float32 and len(raw[key])==count and np.isfinite(raw[key]).all(),
                    key,'requires finite float32 arrays on the catalog frame grid')
        bi=bodies.index(asset['base_body_name'])
        for key,parent in BASE_FIELDS.items():
            require(np.array_equal(raw[key],raw[parent][:,bi]),key,'base/full-body arrays disagree')
        ji=[joints.index(n) for n in desired_joints]; body_indices=[bodies.index(n) for n in desired_bodies]
        arrays={key:raw[key][:,ji if key.startswith('joint_') else body_indices].copy() for key in FIELDS}
        arrays.update(timestamps=np.arange(count,dtype=np.float64)/fps,fps=np.array(fps,dtype=np.float64),
                      joint_names=np.asarray(desired_joints),body_names=np.asarray(desired_bodies))
        source=dict(package_sha256=entry['sha256'],array_file_sha256=hashes,
            runtime_sha256=hashlib.sha256(z.read(runtimes[0])).hexdigest(),
            motion_sha256=hashlib.sha256(z.read(prefix+'motion.json')).hexdigest(),
            source_joint_names=joints,source_body_names=bodies,joint_permutation=ji,body_permutation=body_indices)
        return arrays,source


def build_clip(entry,arrays,source,asset,asset_path,archive_name,archive_hash,package_name,out):
    fps=float(arrays['fps']); count=len(arrays['timestamps']); bi=0
    urdf=contained(asset_path.parent,asset['entrypoint'])
    poses=forward(urdf,asset['base_body_name'],arrays['body_pos_w'][:,bi],arrays['body_quat_w'][:,bi],
                  arrays['joint_names'].tolist(),arrays['joint_pos'])
    points,spheres=sphere_contact_points(urdf,poses,asset['contacts'])
    contacts,parameters=_infer_contacts(points,arrays['timestamps'],0.)
    parameters['collision_spheres']=spheres
    arrays['contact_names']=np.asarray([p['name'] for p in asset['contacts']])
    arrays['contact_state']=contacts.astype(np.int8)
    sampling=dict(frames=count,mode='uniform',fps=fps,span_s=float(arrays['timestamps'][-1]))
    quat=arrays['body_quat_w'][0,bi].astype(float); w,x,y,z=quat/np.linalg.norm(quat)
    manifest=dict(schema_version='1.0',profile='training',motion_id=entry['action_id'],
        revision='expert-'+entry['new_version'],robot_interface_id=asset['robot_interface_id'],
        asset=dict(id=asset['id'],version=asset['version'],manifest_sha256=sha256(asset_path)),
        base_body_name=asset['base_body_name'],
        coordinates=dict(handedness='right',up_axis='Z',base_axes=dict(x='forward',y='left',z='up'),
            quaternion_order='wxyz',rotation_direction='local_to_world',units='SI',
            world_origin='source deployment world origin preserved; no recentering',
            initial_heading_rad=float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))),
        environment=dict(kind='flat',ground_height_m=0.),sampling=sampling,loop=dict(mode='none'),
        contacts=dict(points=asset['contacts'],source='target-URDF collision-sphere kinematics (estimated)',
            method='height/speed hysteresis; estimated labels, not measured contact force',
            parameters=parameters,unknown_count=0),
        provenance=dict(inputs=[dict(path=archive_name,sha256=archive_hash),dict(path=package_name,sha256=source['package_sha256'])],
            generator=dict(name='rl-infra-board-expert-reference-import',version=VERSION),
            parameters=dict(source_action_id=entry['action_id'],display_name=entry['name'],
                source_version=entry['new_version'],**source,velocities='preserved from package',
                states='preserved with declared name-based permutation only',contacts='estimated_collision_spheres',
                resampling=False,frame_trimming=False,raw_actions_available=False),seed=None,parent=None),
        processing=[dict(operation='deployment_reference_import',tool='rl_infra',version=VERSION,
            parameters=dict(array_values='preserved',joint_permutation=source['joint_permutation'],body_permutation=source['body_permutation'],
                            no_policy_or_raw_action_labels=True),input_sampling=sampling,output_sampling=sampling),
            dict(operation='infer_contact_labels',tool='rl_infra',version=VERSION,
                 parameters=parameters,input_sampling=sampling,output_sampling=sampling)],
        arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in arrays.items()},
        files={'motion.npz':{'sha256':'0'*64}})
    validate_arrays(arrays,manifest)
    inspected=MotionInspection(arrays,manifest,{})
    limits=check_motion_asset(inspected,asset_path)
    fk=reference_fk_report(inspected,urdf,.005,.02)
    out.mkdir()
    np.savez_compressed(out/'motion.npz',**arrays)
    manifest['files']['motion.npz']['sha256']=sha256(out/'motion.npz')
    write_json(out/'motion_manifest.json',manifest)
    inspect_motion(out)
    report=dict(status='passed',asset_limits=limits,reference_fk=fk,source_arrays_preserved=True,
        contact_labels='estimated, not measured',joint_velocity_abs_max_rad_s=float(abs(arrays['joint_vel']).max()),
        contact_fraction_per_foot=contacts.mean(0).tolist(),raw_actions_available=False,
        physics_or_convergence_verified=False)
    write_json(out/'validation.json',report)
    return dict(action_id=entry['action_id'],display_name=entry['name'],source_version=entry['new_version'],
        path=entry['action_id'],frame_count=count,fps=fps,sample_span_s=(count-1)/fps,playback_duration_s=count/fps,
        package_sha256=source['package_sha256'],motion_npz_sha256=sha256(out/'motion.npz'),
        motion_manifest_sha256=sha256(out/'motion_manifest.json'),validation_sha256=sha256(out/'validation.json'),
        reference_fk_position_max_m=max(v['max_position_error_m'] for v in fk['bodies'].values()),
        reference_fk_orientation_max_rad=max(v['max_orientation_error_rad'] for v in fk['bodies'].values()))


def build(archive,asset_path,output,*,expected_clips=54):
    archive,asset_path,output=Path(archive).resolve(),Path(asset_path).resolve(),Path(output).resolve()
    require(not output.exists(),'output','refusing to overwrite an existing dataset')
    require(type(expected_clips) is int and expected_clips>0,'expected_clips','positive integer required')
    asset=resolve_asset(asset_path); archive_hash=sha256(archive)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.board-experts-',dir=output.parent) as temp:
        staging=Path(temp)/output.name;staging.mkdir()
        with zipfile.ZipFile(archive) as z:
            require(len(z.namelist())==len(set(z.namelist())),'archive','duplicate ZIP paths')
            catalog=json.loads(z.read(CATALOG))
            require(isinstance(catalog,list) and len(catalog)==expected_clips,'catalog','unexpected clip count')
            ids=[checked_id(e['action_id']) for e in catalog]
            require(len(ids)==len(set(ids)),'catalog','duplicate action IDs')
            clips=[]
            for entry in catalog:
                checked_id(entry['new_version'])
                package=f"packages/{entry['action_id']}-{entry['new_version']}.go2pkg.zip"
                arrays,source=load_package(z.read(package),entry,asset)
                clips.append(build_clip(entry,arrays,source,asset,asset_path,archive.name,archive_hash,
                                        package,staging/entry['action_id']))
        total=sum(c['frame_count'] for c in clips)
        manifest=dict(schema_version='rl-infra.expert-reference-set.v1',dataset_id='board_actions54',
            robot_interface_id=asset['robot_interface_id'],fps=50.,clip_count=len(clips),total_frames=total,
            sample_span_s=sum(c['sample_span_s'] for c in clips),playback_duration_s=total/50.,
            source=dict(archive_name=archive.name,archive_sha256=archive_hash,catalog=CATALOG),
            asset=dict(id=asset['id'],manifest_sha256=sha256(asset_path)),
            boundary_policy='independent nonperiodic clips; never concatenate/interpolate across clips',
            preserved_fields=list(FIELDS),generated_fields=['timestamps','contact_state'],
            contacts='estimated from target-URDF sphere-bottom height/speed hysteresis',
            raw_actions_available=False,contains_policy_weights=False,physics_or_convergence_verified=False,
            clips=clips)
        write_json(staging/'dataset_manifest.json',manifest)
        with (staging/'index.csv').open('w',encoding='utf-8-sig',newline='') as f:
            names=['action_id','display_name','source_version','frame_count','fps','sample_span_s','path','motion_npz_sha256']
            writer=csv.DictWriter(f,fieldnames=names,extrasaction='ignore');writer.writeheader();writer.writerows(clips)
        staging.rename(output)
    return manifest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--asset',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--expected-clips',type=int,default=54)
    args=p.parse_args(argv)
    result=build(args.archive,args.asset,args.output,expected_clips=args.expected_clips)
    print(json.dumps({k:result[k] for k in ('dataset_id','clip_count','total_frames','playback_duration_s')},indent=2))


if __name__=='__main__': main()
