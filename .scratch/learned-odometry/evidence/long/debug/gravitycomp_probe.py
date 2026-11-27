from pathlib import Path
s=Path('.scratch/learned-odometry/evidence/long-evaluate.py').read_text().replace('ballet-off-frozen-final','ballet-contract-gravitycomp-1').replace('range(510)','range(20)')
p='''backend=composition.backend
    import numpy as np, mujoco
    m=backend.cpu_model
    print('CONTRACT-AUDIT model',m.opt.timestep,'substeps',getattr(backend,'control_substeps',None),'gain',m.actuator_gainprm.tolist(),'bias',m.actuator_biasprm.tolist(),'gear',m.actuator_gear.tolist(),'limits',m.actuator_forcerange.tolist(),'ctrlrange',m.actuator_ctrlrange.tolist())
    learner.act=lambda obs: (torch.zeros((obs.shape[0],backend.n),device=obs.device),torch.zeros(obs.shape[0],device=obs.device))
    original_target=backend.action_target
    def target(action,clock):
        t=original_target(action,clock)
        kd=torch.tensor(-m.actuator_biasprm[:,2],device=backend.device,dtype=torch.float32)
        kp=torch.tensor(m.actuator_gainprm[:,0],device=backend.device,dtype=torch.float32)
        d=mujoco.MjData(m)
        d.qpos[:]=backend.qpos[0].cpu().numpy()
        mujoco.mj_forward(m,d)
        g=torch.tensor(d.qfrc_bias[backend.vi.cpu().numpy() if hasattr(backend.vi,'cpu') else backend.vi],device=backend.device,dtype=torch.float32)
        return t+g/kp
    backend.action_target=target
    original=backend.shared_task.evaluate
    def trace(*args,**kwargs):
        r=original(*args,**kwargs)
        d=mujoco.MjData(m)
        d.qpos[:]=backend.qpos[0].cpu().numpy(); d.qvel[:]=backend.qvel[0].cpu().numpy(); d.ctrl[:]=backend.ctrl[0].cpu().numpy()
        mujoco.mj_forward(m,d)
        print('CONTRACT-AUDIT state',backend.clock()[0].tolist(),'qvel',d.qvel.tolist(),'ctrl',d.ctrl.tolist(),'cpu_force',d.actuator_force.tolist(),'bias',d.qfrc_bias.tolist(),'contact',d.ncon,'base',d.qpos[:7].tolist(),'foot_error',{k:v[0].item() for k,v in r.errors.items()})
        return r
    backend.shared_task.evaluate=trace
    observations=reset()'''
s=s.replace('observations=reset()',p).replace("(base/f'{arm}-evaluation.json').write_text(json.dumps(rows))","print('CONTRACT-AUDIT done')")
exec(compile(s,'contract-audit','exec'))
