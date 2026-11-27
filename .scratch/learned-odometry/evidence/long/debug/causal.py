"""Diagnostic only: exact frame FK and bounded zero-residual physical replay."""
from pathlib import Path
import os
s=Path('.scratch/learned-odometry/evidence/long-evaluate.py').read_text().replace('ballet-off-frozen-final','ballet-causal-'+os.environ.get('CAUSAL_MODE','baseline')).replace('range(510)','range(20)')
patch='''backend=composition.backend
    mode=__import__('os').environ.get('CAUSAL_MODE','baseline')
    learner.act=lambda obs: (torch.zeros((obs.shape[0],backend.n),device=obs.device),torch.zeros(obs.shape[0],device=obs.device))
    original=backend.shared_task.evaluate
    def trace(*args,**kwargs):
        r=original(*args,**kwargs)
        print('CAUSAL',mode,'clock',backend.clock()[0].tolist(),'errors',{k:v[0].item() for k,v in r.errors.items()},'qerr',(r.current.joint_pos-r.reference.joint_pos)[0].tolist(),'torque',backend.actuator_force[0,backend.ai].tolist(),'base',backend.qpos[0,:7].tolist(),'foot',backend._keybody_positions()[0].tolist())
        return r
    backend.shared_task.evaluate=trace
    if mode=='kinematic':
        for frame in range(21):
            backend._sample_start_frames=lambda count,f=frame: backend.motion.locate(torch.full((count,),f,device=backend.device,dtype=torch.long))
            reset()
            backend.terms(backend.capture(),backend.clock())
        return
    if mode=='gravity0':
        backend.wp.to_torch(backend.model.opt.gravity).zero_()
    observations=reset()'''
s=s.replace('observations=reset()',patch).replace("(base/f'{arm}-evaluation.json').write_text(json.dumps(rows))","print('RESULT',[(r['step'],r['terminated'][0]) for r in rows])")
exec(compile(s,'causal','exec'))
