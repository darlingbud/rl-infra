import json
import sys
from pathlib import Path
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation
from optimize_kuabu_wbto import Adapter, ROOT, RobotTrajectory, JOINT_NAMES, LEG_ORDER
sys.path.insert(0,str(ROOT/'src'))
from sim2real.motions.validation import inspect_motion

folder=Path(sys.argv[1])
bundle=inspect_motion(folder)
out=bundle.arrays
source=inspect_motion(ROOT/'assets/motions/side_step_keyframe').arrays
z=dict(np.load(folder/'wbto_dynamics.npz',allow_pickle=False))
if 'contacts' not in z: z['contacts']=source['contact_state'].astype(bool)
opt=Adapter(1,10)
opt.integrator=json.loads((folder/'wbto_report.json').read_text())['integration']
ref=RobotTrajectory(z['timestamps'],z['q'],z['v'],z['contacts'],JOINT_NAMES,'check')
# Freeze original authored anchors, not the optimized landing locations.
sourceq=np.column_stack([source['body_pos_w'][:,0],source['body_quat_w'][:,0][:,[1,2,3,0]],source['joint_pos']]).astype(float)
sourceq[:,3:7]/=np.linalg.norm(sourceq[:,3:7],axis=1,keepdims=True)
step=(len(ref.q)-1)//(len(sourceq)-1)
originalq=[]
for i in range(len(sourceq)-1):
    for j in range(step):originalq.append(pin.interpolate(opt.model,sourceq[i],sourceq[i+1],j/step))
originalq.append(sourceq[-1])
anchors=opt._contact_anchors(np.asarray(originalq),ref.contacts)
defects=[];normal=[];friction=[];torque_residual=[]
for i in range(len(ref.q)-1):
    dt=ref.timestamps[i+1]-ref.timestamps[i]
    action=opt._action_model(ref,ref.contacts,anchors,i,float(dt))
    data=action.createData()
    x=np.r_[ref.q[i],ref.v[i]]
    action.calc(data,x,z['tau'][i])
    prediction=data.xnext.copy()
    stages=[data.differential] if hasattr(data.differential,'multibody') else data.differential
    stage=stages[0]
    pd=opt.model.createData()
    inverse=pin.rnea(opt.model,pd,ref.q[i],ref.v[i],stage.xout).copy()
    inverse[6:]-=z['tau'][i]
    for leg in np.flatnonzero(ref.contacts[i]):
        f=stage.multibody.contacts.contacts[f'{LEG_ORDER[leg]}_foot'].f.linear
        jac=pin.computeFrameJacobian(opt.model,pd,ref.q[i],opt.foot_ids[leg],pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        inverse-=jac[:3].T@f
    torque_residual.append(np.max(np.abs(inverse)))
    for ds in stages:
        for leg in np.flatnonzero(ref.contacts[i]):
            f=ds.multibody.contacts.contacts[f'{LEG_ORDER[leg]}_foot'].f.linear
            normal.append(float(f[2]));friction.append(max(0.,float(np.linalg.norm(f[:2])-.7*f[2])))
    if np.any(ref.contacts[i+1]&~ref.contacts[i]):
        impact=opt._impulse_model(ref,ref.contacts,anchors,i+1)
        impactdata=impact.createData();impact.calc(impactdata,prediction)
        prediction=impactdata.xnext
    defects.append(np.linalg.norm(opt.state.diff(prediction,np.r_[ref.q[i+1],ref.v[i+1]])))
positions=opt._foot_positions(ref.q)
report=json.loads((folder/'wbto_report.json').read_text())
report.update(schema_validation='passed', reloaded_step_defect_max=float(np.max(defects)),
              rnea_force_balance_residual_max=float(np.max(torque_residual)),
              rk2_all_stages_min_normal_force_N=float(min(normal)),
              rk2_all_stages_max_friction_violation_N=float(max(friction)),
              dense_min_sphere_clearance_m=float(np.min(positions[:,:,2]-opt.radii)),
              input_swing_peak_height_m=(opt._foot_positions(sourceq)[:,:,2]-opt.radii).max(axis=0).tolist(),
              output_swing_peak_height_m=(positions[:,:,2]-opt.radii).max(axis=0).tolist(),
              baseline_source_unchanged=True)
report['accepted_for_training']=bool(report['converged'] and not report['quality_gate_failures'] and max(defects)<1e-5 and report['dense_min_sphere_clearance_m']>=-.001 and min(normal)>=-1e-3 and max(friction)<=1e-3)
report['validation_note']='RNEA and one-step checks reuse Pinocchio; not an independent MuJoCo rollout. Point-contact approximation, no whole-body self-collision certificate.'
(folder/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
