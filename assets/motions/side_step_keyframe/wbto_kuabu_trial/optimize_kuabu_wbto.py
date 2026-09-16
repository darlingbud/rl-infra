"""Adapt a v1 training motion to ordinary full-body WBTO, preserving NPZ schema."""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import crocoddyl
from scipy.spatial.transform import Rotation

sys.path.insert(0, '/home/donquiheto/work/sim-lab/v4/m2kdr/src')
from m2kdr.wbto import WholeBodyTrajectoryOptimizer
from m2kdr.contracts import RobotTrajectory
from m2kdr.ik import JOINT_NAMES, LEG_ORDER

ROOT = Path('/home/donquiheto/work/sim2real/refactor')
ASSET = ROOT/'assets/robots/go2/isaaclab-urdf-9d22e9df/asset_manifest.json'
MJCF = ROOT/'assets/robots/go2/b56123ea2bf0-grounded/model/go2.xml'

class Adapter(WholeBodyTrajectoryOptimizer):
    def __init__(self, iterations, state_weight):
        super().__init__(MJCF, max_iterations=iterations, state_weight=state_weight,
                         contact_timing_window=0, quality_gate=False,
                         takeoff_velocity_weight=0., min_takeoff_velocity=0.,
                         friction_cone_weight=10000., stopping_tolerance=1e-7,
                         velocity_limit_weight=10000., joint_position_limit_weight=10000.,
                         contact_position_weight=1000.)
        manifest = json.loads(ASSET.read_text())
        urdf = ASSET.parent/manifest['entrypoint']
        self.model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
        self._normalize_floating_base_joint()
        assert list(self.model.names)[2:] == list(JOINT_NAMES)
        self.control_upper = .9*np.asarray(self.model.effortLimit[6:]).copy()
        self.control_lower = -self.control_upper
        tree = ET.parse(urdf).getroot()
        self.radii = []
        ids = []
        for leg in LEG_ORDER:
            name = leg+'_foot'
            collision = tree.find(f"link[@name='{name}']/collision")
            radius = float(collision.find('geometry/sphere').get('radius'))
            offset = np.fromstring(collision.find('origin').get('xyz'), sep=' ')
            original = self.model.frames[self.model.getFrameId(name)]
            placement = original.placement*pin.SE3(np.eye(3), offset)
            ids.append(self.model.addFrame(pin.Frame(name+'_collision_center', original.parentJoint,
                        self.model.getFrameId(name), placement, pin.FrameType.OP_FRAME)))
            self.radii.append(radius)
        self.radii = np.asarray(self.radii)
        self.foot_ids = tuple(ids)
        self.state = crocoddyl.StateMultibody(self.model)
        self.actuation = crocoddyl.ActuationModelFloatingBase(self.state)
        self.actuation.u_lb = self.control_lower
        self.actuation.u_ub = self.control_upper
        assert self.actuation.nu == 12

    def _action_model(self, *args, **kwargs):
        euler = super()._action_model(*args, **kwargs)
        if getattr(self,'integrator','RK2') == 'Euler': return euler
        return crocoddyl.IntegratedActionModelRK(euler.differential, crocoddyl.RKType.two, euler.dt)

    def _contact_anchors(self, q, schedule):
        anchors = super()._contact_anchors(q, schedule)
        anchors[..., 2] = self.radii
        return anchors

    def _contact_forces(self, problem, nodes, schedules):
        forces = np.zeros((len(nodes), 4, 3))
        for frame, (node, active) in enumerate(zip(nodes, schedules)):
            # RK2's first differential stage is evaluated at the sampled state.
            ds=problem.runningDatas[node].differential
            stage=ds if hasattr(ds,'multibody') else ds[0]
            contacts = stage.multibody.contacts.contacts
            for leg in np.flatnonzero(active):
                forces[frame, leg] = contacts[f'{LEG_ORDER[leg]}_foot'].f.linear
        return forces

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=ROOT/'assets/motions/side_step_keyframe')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--iterations', type=int, default=300)
    p.add_argument('--state-weight', type=float, default=100.)
    p.add_argument('--substeps', type=int, default=1)
    p.add_argument('--warm', type=Path)
    p.add_argument('--integrator',choices=['RK2','Euler'],default='RK2')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    a = dict(np.load(args.source/'motion.npz', allow_pickle=False))
    assert tuple(a['joint_names']) == JOINT_NAMES
    assert tuple(a['contact_names']) == tuple(x+'_foot' for x in LEG_ORDER)
    assert set(np.unique(a['contact_state'])) <= {0,1}
    base = list(a['body_names']).index('base')
    n = len(a['timestamps'])
    q = np.zeros((n,19)); v = np.zeros((n,18))
    q[:,:3] = a['body_pos_w'][:,base]
    quat = a['body_quat_w'][:,base][:,[1,2,3,0]].astype(float)
    quat /= np.linalg.norm(quat,axis=1,keepdims=True)
    q[:,3:7] = quat; q[:,7:] = a['joint_pos']
    rot = Rotation.from_quat(quat)
    v[:,:3] = rot.inv().apply(a['body_lin_vel_w'][:,base])
    v[:,3:6] = rot.inv().apply(a['body_ang_vel_w'][:,base])
    v[:,6:] = a['joint_vel']
    opt = Adapter(args.iterations,args.state_weight)
    opt.integrator=args.integrator
    ref = RobotTrajectory(a['timestamps'], q, v, a['contact_state'].astype(bool), JOINT_NAMES, 'reference')
    data = opt.model.createData()
    fk_error = 0.
    for i in range(n):
        pin.forwardKinematics(opt.model,data,q[i]); pin.updateFramePlacements(opt.model,data)
        for j,name in enumerate(a['body_names']):
            fk_error = max(fk_error,float(np.linalg.norm(data.oMf[opt.model.getFrameId(str(name))].translation-a['body_pos_w'][i,j])))
    assert fk_error < 1e-6, fk_error
    print('input FK max error',fk_error, 'contacts',ref.contacts.sum(axis=0),flush=True)
    original_ref = ref
    if args.substeps > 1:
        qs=[];vs=[];ts=[];cs=[]
        for i in range(n-1):
            for j in range(args.substeps):
                alpha=j/args.substeps
                qs.append(pin.interpolate(opt.model,q[i],q[i+1],alpha))
                vs.append((1-alpha)*v[i]+alpha*v[i+1])
                ts.append((1-alpha)*ref.timestamps[i]+alpha*ref.timestamps[i+1])
                cs.append(ref.contacts[i])
        qs.append(q[-1]);vs.append(v[-1]);ts.append(ref.timestamps[-1]);cs.append(ref.contacts[-1])
        ref=RobotTrajectory(np.asarray(ts),np.asarray(qs),np.asarray(vs),np.asarray(cs),JOINT_NAMES,'reference')
    print('solving',args.integrator,'iterations',args.iterations,flush=True)
    warm=ref
    if args.warm:
        z=dict(np.load(args.warm,allow_pickle=False))
        warm=RobotTrajectory(ref.timestamps,z['q'],z['v'],ref.contacts,JOINT_NAMES,'warm',controls=z['tau'])
        assert warm.q.shape == ref.q.shape
    result = opt._solve(ref, warm, ref.contacts,anchors=opt._contact_anchors(ref.q,ref.contacts))
    print('SOLVED',json.dumps(result.diagnostics),flush=True)
    dense_result = result
    from dataclasses import replace
    result = replace(result,q=result.q[::args.substeps],v=result.v[::args.substeps])
    out = {k:x.copy() for k,x in a.items()}
    out['joint_pos'] = result.q[:,7:].astype(a['joint_pos'].dtype)
    out['joint_vel'] = result.v[:,6:].astype(a['joint_vel'].dtype)
    for i in range(n):
        pin.forwardKinematics(opt.model,data,result.q[i],result.v[i]); pin.updateFramePlacements(opt.model,data)
        for j,name in enumerate(a['body_names']):
            fid = opt.model.getFrameId(str(name)); transform = data.oMf[fid]
            velocity = pin.getFrameVelocity(opt.model,data,fid,pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            out['body_pos_w'][i,j] = transform.translation
            out['body_quat_w'][i,j] = Rotation.from_matrix(transform.rotation).as_quat()[[3,0,1,2]]
            out['body_lin_vel_w'][i,j] = velocity.linear
            out['body_ang_vel_w'][i,j] = velocity.angular
    for i in range(1,n):
        flip = np.sum(out['body_quat_w'][i]*out['body_quat_w'][i-1],axis=-1) < 0
        out['body_quat_w'][i,flip] *= -1
    for k in a:
        assert out[k].shape == a[k].shape and out[k].dtype == a[k].dtype
        if out[k].dtype.kind in 'fc': assert np.isfinite(out[k]).all()
    np.savez_compressed(args.output/'motion.npz',**out)
    np.savez_compressed(args.output/'wbto_dynamics.npz',q=dense_result.q,v=dense_result.v,
                        tau=result.controls,contact_forces=result.contact_forces,timestamps=ref.timestamps,contacts=ref.contacts)
    pos,_ = opt._foot_kinematics(result.q,result.v)
    report = dict(result.diagnostics, input_fk_max_error_m=fk_error, integration=args.integrator,
                  joint_deviation_rmse_rad=float(np.sqrt(np.mean((result.q[:,7:]-q[:,7:])**2))),
                  base_deviation_max_m=float(np.max(np.linalg.norm(result.q[:,:3]-q[:,:3],axis=1))),
                  min_collision_sphere_clearance_m=float(np.min(pos[...,2]-opt.radii)),
                  model=str(ASSET), contact_model='fixed collision sphere center at radius above ground',
                  velocity_export='WBTO tangent velocities transformed into world body twists',
                  same_fields_shapes_dtypes=True, contact_schedule_unchanged=True,
                  source=str(args.source), source_sha256=sha(args.source/'motion.npz'))
    manifest = json.loads((args.source/'motion_manifest.json').read_text())
    manifest['motion_id'] += '_wbto_'+args.integrator.lower()
    manifest['revision'] = 'wbto-'+args.integrator.lower()+'-candidate-v1'
    manifest['files'] = {'motion.npz':{'sha256':sha(args.output/'motion.npz')}}
    manifest['provenance'] = dict(inputs=[dict(path=str(args.source/'motion.npz'),sha256=report['source_sha256'])],
                                 generator=dict(name='optimize_kuabu_wbto',version='1'),parameters=vars(args)|{'source':str(args.source),'output':str(args.output),'warm':str(args.warm) if args.warm else None}, seed=None,
                                 parent=dict(motion_id=json.loads((args.source/'motion_manifest.json').read_text())['motion_id'], revision=json.loads((args.source/'motion_manifest.json').read_text())['revision'], manifest_sha256=sha(args.source/'motion_manifest.json')))
    manifest['processing'].append(dict(operation='full_body_wbto',tool='m2kdr',version='1',parameters=dict(integrator=args.integrator,fixed_contacts=True),input_sampling=manifest['sampling'],output_sampling=manifest['sampling']))
    for name,obj in [('motion_manifest.json',manifest),('wbto_report.json',report)]:
        (args.output/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print('OUTPUT',str(args.output),flush=True)

if __name__ == '__main__': main()
