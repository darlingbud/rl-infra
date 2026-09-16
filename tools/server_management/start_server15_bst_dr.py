"""Checked stage-2 transition for the selected BST first-stage run."""
import argparse
import shlex
import subprocess

REMOTE = r'''
import os, sys, json, signal, time, subprocess
from pathlib import Path
from omegaconf import OmegaConf
root=Path('/home/ubuntu/work/sim2real-v2-smoke/refactor')
source=root/'runs/bst_cross_leg_wbto/bst-cross-leg-wbto-phase1-nodr-env10240-10000-20260914'
sys.path.insert(0,str(root/'src'))
from sim2real.config.runtime import compose_experiment
from sim2real.config.schema import Experiment
def latest():
    return max(source.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[1]))
def options(checkpoint):
    return ['experiment=kaihetiao_wbto_dr_grouped','name=bst_cross_leg_wbto_dr_grouped',
            'motion.bundle=assets/motions/bst_cross_leg_wbto',
            'randomization.capability.name=bst_cross_leg_wbto_grouped',
            'train.checkpoint='+str(checkpoint)]
checkpoint=latest()
exp=compose_experiment(root,options(checkpoint))
saved=OmegaConf.merge(OmegaConf.structured(Experiment),OmegaConf.load(source/'resolved_config.yaml'))
for key in ['task','robot','motion','observation','action','reward','network','sim']:
    if OmegaConf.to_container(exp.config[key],resolve=True)!=OmegaConf.to_container(saved[key],resolve=True):
        raise ValueError('Unexpected stage-2 change: '+key)
env=dict(os.environ,PYTHONPATH=str(root/'src'),PYTHONUNBUFFERED='1')
base=[sys.executable,'-B','-m','sim2real.cli.train','--project-root',str(root)]
check=subprocess.run([*base,'--preflight',*options(checkpoint)],cwd=root,env=env,capture_output=True,text=True)
if check.returncode:
    print(check.stdout);print(check.stderr);raise SystemExit(check.returncode)
print('Preflight passed; policy contract matches phase 1',flush=True)
if sys.argv[1]=='preflight':
    print(checkpoint);raise SystemExit(0)
# Validate exact command arguments before terminating the requested process.
pids=[]
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try:args=(proc/'cmdline').read_bytes().decode().split('\0')
    except (OSError,UnicodeError):continue
    if 'sim2real.cli.train' in args and source.name in args:pids.append(int(proc.name))
if len(pids)>1:raise RuntimeError('Multiple matching trainers')
if any((root/'runs/bst_cross_leg_wbto_dr_grouped').glob('bst-cross-leg-wbto-phase2-dr-from*-20260914')):
    raise FileExistsError('Stage-2 run already exists; inspect before retry')
for pid in pids:os.kill(pid,signal.SIGTERM)
deadline=time.monotonic()+45
while any(Path('/proc',str(pid)).exists() for pid in pids):
    if time.monotonic()>deadline:raise TimeoutError('Phase 1 did not exit; no phase 2 launched')
    time.sleep(.5)
checkpoint=latest()
import torch
data=torch.load(checkpoint,map_location='cpu',weights_only=True)
assert data['infos']['completed_iterations']==data['iter']+1
run='bst-cross-leg-wbto-phase2-dr-from'+checkpoint.stem.split('_')[1]+'-env10240-10000-20260914'
log=root/'log_archive'/('train_'+run+'.log')
log.parent.mkdir(exist_ok=True)
command=[*base,'--run-name',run,*options(checkpoint)]
with log.open('x') as stream:
    process=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(stopped=pids,checkpoint=str(checkpoint),pid=process.pid,run=run,log=str(log))),flush=True)
'''

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['preflight','start'])
    args=parser.parse_args()
    command=shlex.join(['/home/ubuntu/miniconda3/envs/env_isaaclab/bin/python','-c',REMOTE,args.mode])
    subprocess.run(['ssh','vm-48-15',command],check=True)
