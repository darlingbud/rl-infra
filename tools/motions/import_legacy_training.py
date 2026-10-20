"""Convert legacy Go2 mimic NPZ to a full v1 training bundle without pose edits."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from rl_infra.environment.robot.kinematics import forward, matrix_quaternion, reference_fk_report, origin
from rl_infra.environment.robot.robot_asset import contained, resolve_asset, sha256, check_motion_asset
from rl_infra.environment.motion.import_human2go2 import convert
from rl_infra.environment.motion.validation import inspect_motion, validate_arrays, MotionInspection, require
from rl_infra.environment.motion.prepare import angular_velocity


def convert_training(source, asset_path, config_path, output):
    require(not output.exists(),'output','refusing to overwrite existing bundle')
    asset = resolve_asset(asset_path)
    with tempfile.TemporaryDirectory(prefix='sim2real-legacy-') as tmp:
        source_bundle = Path(tmp)/'source'
        convert(source,asset_path,config_path,source_bundle)
        original = inspect_motion(source_bundle)
        m,a = copy.deepcopy(original.manifest),original.arrays
        require(m['sampling']['mode'] == 'uniform','sampling','uniform input required')
        fps = m['sampling']['fps']
        names = [asset['base_body_name'],'FL_foot','FR_foot','RL_foot','RR_foot']
        urdf = contained(asset_path.parent,asset['entrypoint'])
        poses = forward(urdf,names[0],a['base_pos_w'],a['base_quat_w'],a['joint_names'].tolist(),a['joint_pos'])
        body_pos = np.stack([poses[n][0] for n in names],axis=1).astype(np.float32)
        body_quat = np.stack([matrix_quaternion(poses[n][1]) for n in names],axis=1)
        # Preserve original base fields and legacy foot centers exactly after
        # verifying the source-specific FL/FR/RL/RR 4-point ordering against FK.
        body_pos[:,0] = a['base_pos_w']
        body_quat[:,0] = a['base_quat_w']
        old_fk = a.get('ext_legacy_fk_positions')
        require(old_fk is not None and old_fk.shape == (len(body_pos),16,3),'legacy.fk_positions','expected [T,16,3]')
        old_feet = old_fk[:,[3,7,11,15]]
        fk_error = float(np.linalg.norm(body_pos[:,1:]-old_feet,axis=-1).max())
        require(fk_error < .005,'legacy.fk_positions',f'foot point mapping/model mismatch: {fk_error}m')
        body_pos[:,1:] = old_feet
        body_velocity = np.gradient(body_pos.astype(np.float64),a['timestamps'],axis=0).astype(np.float32)
        z_offset = float(m['provenance']['parameters'].get('world_z_offset_m',0.))
        require(np.isfinite(z_offset),'world_z_offset_m','must be finite')
        body_pos[:,:,2] += z_offset
        # Continuous quaternion signs without changing represented rotations.
        for i in range(1,len(body_quat)):
            body_quat[i] *= np.where((body_quat[i]*body_quat[i-1]).sum(-1)<0,-1,1)[:,None]
        arrays = {'timestamps':a['timestamps'].copy(),'fps':np.array(fps,dtype=np.float64),
            'joint_names':a['joint_names'].copy(),'joint_pos':a['joint_pos'].copy(),
            'joint_vel':np.gradient(a['joint_pos'].astype(np.float64),a['timestamps'],axis=0).astype(np.float32),
            'body_names':np.array(names),'body_pos_w':body_pos,'body_quat_w':body_quat.astype(np.float32),
            'body_lin_vel_w':body_velocity,
            'body_ang_vel_w':np.stack([angular_velocity(body_quat[:,i],1/fps,False) for i in range(len(names))],axis=1).astype(np.float32),
            'contact_names':a['contact_names'].copy(),'contact_state':a['contact_state'].copy()}
        m['profile'],m['revision'] = 'training','legacy-mimic-import-v1'
        m['provenance']['generator'] = {'name':'sim2real-legacy-training-import','version':'0.1.0'}
        m['provenance']['parameters']['legacy_metadata'] = {
            k.removeprefix('ext_legacy_'):v.item() for k,v in a.items() if k.startswith('ext_legacy_') and v.ndim == 0}
        m['processing'].append({'operation':'fk','tool':'sim2real-legacy-training-import','version':'0.1.0',
            'asset_manifest_sha256':sha256(asset_path),'parameters':{
                'position_source':'preserved base_positions and validated legacy FK foot centers',
                'orientation_source':'URDF FK; wxyz; continuous signs',
                'linear_and_joint_velocity':'numpy.gradient timestamps, one-sided endpoints (legacy loader convention)',
                'angular_velocity':'world SO(3) central difference; one-sided endpoints',
                'resampling':False,'pose_smoothing':False,'ground_lift':False,'frames_dropped':0},
            'input_sampling':m['sampling'].copy(),'output_sampling':m['sampling'].copy()})
        if z_offset:
            m['processing'].append({'operation':'world_translation','tool':'sim2real-legacy-training-import','version':'0.1.0',
                'parameters':{'translation_m':[0.,0.,z_offset],
                    'reason':'user-approved ground-clearance correction; joints and rotations unchanged'},
                'input_sampling':m['sampling'].copy(),'output_sampling':m['sampling'].copy()})
        m['arrays'] = {k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in arrays.items()}
        validate_arrays(arrays,m)
        inspection = MotionInspection(arrays,m,{})
        report = check_motion_asset(inspection,asset_path)
        report['fk'] = reference_fk_report(inspection,urdf,.005,.02)
        report['checks']['kinematics'] = 'passed'
        foot_clearance = {}
        for link in ET.parse(urdf).getroot().findall('link'):
            name = link.get('name')
            if name not in names[1:]:
                continue
            p,r = poses[name]
            for collision in link.findall('collision'):
                sphere = collision.find('geometry/sphere')
                if sphere is None:
                    continue
                xyz,_ = origin(collision)
                centers = p+np.einsum('tij,j->ti',r,xyz)
                clearance = centers[:,2]+z_offset-float(sphere.get('radius'))-m['environment']['ground_height_m']
                foot_clearance[name] = {'minimum_clearance_m':float(clearance.min()),
                    'frames_below_minus_1mm':np.where(clearance < -.001)[0].tolist()}
        report['foot_sphere_ground_check'] = foot_clearance
        report['checks']['foot_sphere_ground'] = ('failed' if any(v['frames_below_minus_1mm'] for v in foot_clearance.values())
                                                 else 'passed' if foot_clearance else 'not_run')
        report['conversion'] = {'source_sha256':sha256(source),'source_foot_fk_max_error_m':fk_error,
            'poses_preserved':not bool(z_offset),'joint_positions_preserved':True,
            'world_translation_m':[0.,0.,z_offset], 'frames_preserved':len(body_pos),'dynamics':'not_run',
            'joint_seam_max_rad':float(abs(arrays['joint_pos'][-1]-arrays['joint_pos'][0]).max()),
            'base_seam_distance_m':float(np.linalg.norm(body_pos[-1,0]-body_pos[0,0]))}
        output.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(output/'motion.npz',**arrays)
        m['files']['motion.npz']['sha256'] = sha256(output/'motion.npz')
        (output/'motion_manifest.json').write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n')
        report['hashes'] = inspect_motion(output).hashes
        (output/'validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source','asset','config','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(convert_training(args.source,args.asset,args.config,args.output),indent=2))


if __name__ == '__main__':
    main()
