"""Bounded independent frozen evaluation through the public Warp collector."""
import json, sys
from pathlib import Path
import torch
from rl_infra.learning.runtime.go2 import lifecycle
from rl_infra.cli.train import main
arm=sys.argv[1]
base=Path('/home/donquiheto/work/rl-infra/runs/issue05')
def evaluate(experiment, output, composition, observations, policy, digest, collect, reset, **kwargs):
    learner=composition.learner
    saved=torch.load(base/f'issue05-{arm}/checkpoint_20.pt',weights_only=False,map_location=experiment.config.machine.device)
    learner.restore(saved['learner'])
    learner.real_vector_steps=1000000
    learner.odometry._training_update=lambda: (0.,0.,0.)
    learner.act=lambda obs: (learner.actor(obs),torch.zeros(obs.shape[0],device=obs.device))
    backend=composition.backend
    original_reward=backend._reward
    def probe(state, clock, action, previous, **kw):
        from rl_infra.environment.task.termination import root_errors
        current, reference, _, failed, _=backend.terms(state,clock)
        h,t,_,_=root_errors(current,reference)
        reasons,errors,_=backend.shared_task.termination(current,reference,backend.named_state(state).base_contact_force_w)
        print('[DIAGNOSTIC-ticket05]', {k:v.tolist() for k,v in reasons.items()}, {k:v.tolist() for k,v in errors.items()}, 'height',h.tolist(),'tilt',t.tolist(),'failed',failed.tolist(),'pos',current.base_pos_w.tolist(),'ref',reference.base_pos_w.tolist(),flush=True)
        print('WARP_FINAL',backend.qpos[0].tolist(),backend.qvel[0].tolist(),'FORCE',backend.actuator_force[0].tolist(),flush=True)
        return original_reward(state,clock,action,previous,**kw)
    backend._reward=probe
    observations=reset()
    import mujoco, numpy as np
    d=mujoco.MjData(backend.cpu_model)
    d.qpos[:]=backend.qpos[0].cpu().numpy()
    d.qvel[:]=backend.qvel[0].cpu().numpy()
    target=backend.action_target(torch.zeros_like(backend.raw),backend.clock())
    d.ctrl[list(backend.mapping.actuator_ids)]=target[0].cpu().numpy()
    mujoco.mj_forward(backend.cpu_model,d)
    print('CPU_INITIAL',d.qpos.tolist(),d.qvel.tolist(),'TARGET',d.ctrl.tolist(),flush=True)
    for _ in range(int(backend.c.sim.control_substeps)):
        mujoco.mj_step(backend.cpu_model,d)
    print('CPU_FINAL',d.qpos.tolist(),d.qvel.tolist(),'FORCE',d.actuator_force.tolist(),flush=True)
    learner.act=lambda obs: (torch.zeros_like(backend.raw),torch.zeros(obs.shape[0],device=obs.device))
    probe(backend.capture(),backend.clock(),backend.raw,backend.previous)
    rows=[]
    with torch.no_grad():
        for step in range(4):
            observations,t=collect(observations,learner)
            metrics=learner._observe_odometry(t)
            odo=learner.odometry
            rows.append(dict(step=step,clock=t['clock'].cpu().tolist(),ended=t['ended'].cpu().tolist(),terminated=t['terminated'].cpu().tolist(),start_frames=composition.backend.start_frames.cpu().tolist(),error=(odo.integrator.displacement-odo.integrator.target(t['s1'][:,:2])).cpu().tolist(),action_rms=float(t['action'].square().mean().sqrt()),reward=t['reward'].cpu().tolist(),metrics=metrics,predicted_fraction=learner._input_schedule_metrics()['Odometry/branch_predicted_fraction']))
    (base/f'{arm}-diagnosis-fast.json').write_text(json.dumps(rows))
    print('REPRO', [(r['clock'], r['ended']) for r in rows], flush=True)
    assert not all(any(r['ended']) for r in rows[1::2]), 'all environments terminate within two control steps'
lifecycle.run_lifecycle=evaluate
raise SystemExit(main(['--project-root','.', '--run-name',f'issue05-{arm}-control-probe','experiment=supermimic_go2_warp54_mimic_odometry_smoke','algorithm.model.warmup_steps=8','algorithm.model.world_window=2','algorithm.odometry.truth_steps=16','algorithm.odometry.ramp_steps=32',f'algorithm.odometry.policy_gradient={str(arm=="on").lower()}']))
