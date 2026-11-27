"""Bounded independent frozen evaluation through the public Warp collector."""
import json, sys
from pathlib import Path
import torch
from rl_infra.learning.runtime.go2 import lifecycle
from rl_infra.cli.train import main
arm='off'
base=Path('/home/xiaoyang/work/rl-infra-ballet-long/runs/supermimic_go2_ballet_odometry/ballet-off-long-v4')
def evaluate(experiment, output, composition, observations, policy, digest, collect, reset, **kwargs):
    learner=composition.learner
    saved=torch.load(max(base.glob('checkpoint_*.pt'),key=lambda p:int(p.stem.split('_')[-1])),weights_only=False,map_location=experiment.config.machine.device)
    learner.restore(saved['learner'])
    learner.real_vector_steps=1000000
    learner.odometry._training_update=lambda: (0.,0.,0.)
    learner.act=lambda obs: (learner.actor(obs),torch.zeros(obs.shape[0],device=obs.device))
    composition.backend.adaptive_sampler=None
    composition.backend._sample_start_frames=lambda count: composition.backend.motion.locate(torch.zeros(count,device=composition.backend.device,dtype=torch.long))
    learner.actor.eval()
    observations=reset()
    rows=[]
    with torch.no_grad():
        for step in range(510):
            observations,t=collect(observations,learner)
            metrics=learner._observe_odometry(t)
            odo=learner.odometry
            rows.append(dict(step=step,clock=t['clock'].cpu().tolist(),ended=t['ended'].cpu().tolist(),terminated=t['terminated'].cpu().tolist(),start_frames=composition.backend.start_frames.cpu().tolist(),error=(odo.integrator.displacement-odo.integrator.target(t['s1'][:,:2])).cpu().tolist(),action_rms=float(t['action'].square().mean().sqrt()),reward=t['reward'].cpu().tolist(),metrics=metrics,predicted_fraction=learner._input_schedule_metrics()['Odometry/branch_predicted_fraction']))
    (base/f'{arm}-evaluation.json').write_text(json.dumps(rows))
lifecycle.run_lifecycle=evaluate
raise SystemExit(main(['--project-root','.', '--run-name','ballet-off-frozen-final','experiment=supermimic_go2_ballet_odometry']))
