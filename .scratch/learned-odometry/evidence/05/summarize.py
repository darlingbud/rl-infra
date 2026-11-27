import json
from pathlib import Path
import numpy as np
base=Path('/home/donquiheto/work/rl-infra/runs/issue05')
results={}
for arm in ('off','on'):
 rows=json.loads((base/f'{arm}-evaluation.json').read_text()); episodes=[]; lengths=[0]*4; sums=[0.]*4
 for r in rows:
  for i,e in enumerate(r['error']):
   lengths[i]+=1; sums[i]+=sum(x*x for x in e)
   if r['ended'][i]:
    episodes.append(dict(length=lengths[i],terminated=r['terminated'][i],rmse=(sums[i]/(2*lengths[i]))**.5,endpoint=sum(x*x for x in e)**.5)); lengths[i]=0;sums[i]=0
 results[arm]=dict(transitions=len(rows)*4,ended=len(episodes),terminated=sum(e['terminated'] for e in episodes),length_quantiles=np.quantile([e['length'] for e in episodes],[0,.5,.95,1]).tolist(),endpoint_quantiles=np.quantile([e['endpoint'] for e in episodes],[.5,.95,1]).tolist(),pooled_xy_rmse=float(np.sqrt(np.mean(np.square([r['error'] for r in rows])))),episode_rmse_quantiles=np.quantile([e['rmse'] for e in episodes],[.5,.95,1]).tolist(),velocity_rmse=float(np.sqrt(np.mean([r['metrics']['Odometry/velocity_rmse']**2 for r in rows]))),action_rms_mean=float(np.mean([r['action_rms'] for r in rows])),all_predicted=all(r['predicted_fraction']==1 for r in rows),censored_lengths=lengths)
(base/'evaluation-summary.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))
