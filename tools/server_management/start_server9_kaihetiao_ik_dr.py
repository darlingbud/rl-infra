"""Prepare/start the explicitly selected server9 IK DR continuation using its frozen runtime."""
import argparse
import shlex
import subprocess

REMOTE = r'''
import json, os, subprocess, sys
from pathlib import Path
from omegaconf import OmegaConf
root=Path('/home/ubuntu/work/sim2real-v2-smoke/refactor')
runtime=root/'runtime_snapshots/kaihetiao_ik_20260911'
source=root/'runs/kaihetiao_ik/kaihetiao-ik-world-env10240-10000-20260911'
run='kaihetiao-ik-dr-grouped-from9999-env10240-10000-20260914'
directory=root/'runs/kaihetiao_ik_dr_grouped'/run
sys.path.insert(0,str(runtime/'src'))
from sim2real.config.runtime import compose_experiment
args=['experiment=kaihetiao_wbto_dr_grouped','name=kaihetiao_ik_dr_grouped',
      'motion.bundle=assets/motions/kaihetiao_ik',
      'randomization.capability.name=kaihetiao_ik_grouped',
      'train.checkpoint='+str(source/'model_9999.pt'),
      'machine.runs_dir='+str(root/'runs')]
exp=compose_experiment(runtime,args)
c=OmegaConf.to_container(exp.config,resolve=True)
saved=OmegaConf.to_container(OmegaConf.load(source/'resolved_config.yaml'),resolve=True)
for key in ['task','robot','motion','observation','action','reward','network','sim']:
    # Include schema defaults when comparing frozen configurations.
    from sim2real.config.schema import Experiment
    old=OmegaConf.to_container(OmegaConf.merge(OmegaConf.structured(Experiment),saved),resolve=True)
    if c[key] != old[key]:
        raise ValueError('DR configuration unexpectedly changes '+key)
assert c['train']['num_envs']==10240 and c['train']['iterations']==10000
assert c['train']['resume_mode']=='finetune' and not c['train']['finetune_load_optimizer']
assert c['algorithm']['learning_rate']==1e-5 and c['algorithm']['schedule']=='fixed'
print(json.dumps({'source':str(source/'model_9999.pt'),'run':str(directory),
                  'train':c['train'],'algorithm':c['algorithm'],'randomization':c['randomization']},indent=2),flush=True)
env=dict(os.environ,PYTHONPATH=str(runtime/'src'),PYTHONUNBUFFERED='1')
command=[sys.executable,'-m','sim2real.cli.train','--project-root',str(runtime),'--run-name',run,*args]
log=root/'log_archive'/('train_'+run+'.log')
if sys.argv[1]=='start':
    if directory.exists() or log.exists():raise FileExistsError('Run or log already exists; inspect before restarting')
    log.parent.mkdir(exist_ok=True)
    with log.open('x') as stream:
        process=subprocess.Popen(command,cwd=runtime,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps({'pid':process.pid,'log':str(log)}),flush=True)
else:
    subprocess.run([*command,'--preflight'],cwd=runtime,env=env,check=True)
'''

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['preflight','start'])
    args=parser.parse_args()
    command=shlex.join(['/home/ubuntu/miniconda3/envs/env_isaaclab/bin/python','-c',REMOTE,args.mode])
    subprocess.run(['ssh','vm-48-9',command],check=True)
