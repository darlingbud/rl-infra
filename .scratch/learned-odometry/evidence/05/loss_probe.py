"""Bounded 64-vector-step supervised loss instrumentation, fresh paired seed."""
import json,sys
from pathlib import Path
from rl_infra.learning.runtime.go2 import lifecycle
from rl_infra.cli.train import main
arm=sys.argv[1]; original=lifecycle.run_lifecycle
rows=[]
def instrument(*args,**kwargs):
 kwargs['callbacks']={'on_transition':lambda metrics:rows.append(metrics)}
 result=original(*args,**kwargs)
 Path(f'/home/donquiheto/work/rl-infra/runs/issue05/{arm}-loss-probe.json').write_text(json.dumps(rows))
 return result
lifecycle.run_lifecycle=instrument
raise SystemExit(main(['--project-root','.','--run-name',f'issue05-{arm}-loss-probe','experiment=supermimic_go2_warp54_mimic_odometry_smoke','train.iterations=4','train.steps_per_env=16','algorithm.model.warmup_steps=8','algorithm.model.world_window=2','algorithm.odometry.truth_steps=16','algorithm.odometry.ramp_steps=32',f'algorithm.odometry.policy_gradient={str(arm=="on").lower()}']))
