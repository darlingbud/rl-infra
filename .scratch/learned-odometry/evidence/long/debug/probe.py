from pathlib import Path
import os
mode=os.environ.get('PROBE_MODE','predicted')
s=Path('.scratch/learned-odometry/evidence/long-evaluate.py').read_text().replace('ballet-off-frozen-final','ballet-diagnose-'+mode+'-4').replace('range(510)','range(32)')
if mode=='truth': s=s.replace('learner.real_vector_steps=1000000','learner.real_vector_steps=0')
s=s.replace('observations=reset()', '''backend=composition.backend
    original=backend.shared_task.evaluate
    def evaluate_terms(*args,**kwargs):
        r=original(*args,**kwargs)
        if r.failed.any(): print('CAUSE', {k:v[0].item() for k,v in r.failure_reasons.items()}, {k:v[0].item() for k,v in r.errors.items()},'joint_max', (r.current.joint_pos-r.reference.joint_pos).abs().max().item())
        return r
    backend.shared_task.evaluate=evaluate_terms
    MODE_PLACEHOLDER
    observations=reset()'''.replace('MODE_PLACEHOLDER', 'learner.act=lambda obs: (torch.zeros((obs.shape[0],backend.n),device=obs.device),torch.zeros(obs.shape[0],device=obs.device))' if mode=='zero' else "backend.action_target=lambda action,clock: backend._references(backend.advance(clock))['joint_pos']; print('CONTROL',backend.c.action,'DT',backend.step_dt)" if mode=='reference' else 'pass'))
s=s.replace("(base/f'{arm}-evaluation.json').write_text(json.dumps(rows))", "print('RESULT',[(r['step'],r['terminated'][0]) for r in rows])")
exec(compile(s,'diagnostic-'+mode,'exec'))
