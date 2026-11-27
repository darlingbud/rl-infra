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
raise SystemExit(main(['--project-root','.', '--run-name',f'issue05-{arm}-frozen-eval2','experiment=supermimic_go2_warp54_mimic_odometry_smoke','algorithm.model.warmup_steps=8','algorithm.model.world_window=2','algorithm.odometry.truth_steps=16','algorithm.odometry.ramp_steps=32',f'algorithm.odometry.policy_gradient={str(arm=="on").lower()}']))
