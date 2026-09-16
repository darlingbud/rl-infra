"""Start the approved feet-only reward continuation in an isolated runtime."""
import shlex
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parents[2]
remote='/home/xiaoyang/work/sim2real/refactor'
runtime=remote+'/runtime_snapshots/zuoyou_feet_only_20260915'
prepare=r'''
import shutil,sys
from pathlib import Path
root=Path(sys.argv[1]); dst=Path(sys.argv[2])
dst.mkdir(parents=True,exist_ok=False)
shutil.copy2(root/'pyproject.toml',dst/'pyproject.toml')
for name in ('src','configs'):
    shutil.copytree(root/name,dst/name)
for name in ('assets','third_party','runs'):
    (dst/name).symlink_to(root/name,target_is_directory=True)
p=dst/'src/sim2real/backends/isaaclab/joint_env.py'
s=p.read_text()
old='    def _pre_physics_step(self, actions):\n'
new=old+'        self._reward_previous_base_linear = self.robot.data.root_link_lin_vel_w.clone()\n        self._reward_previous_base_angular = self.robot.data.root_link_ang_vel_w.clone()\n'
assert s.count(old)==1
s=s.replace(old,new)
old='                    foot_velocity=data.body_lin_vel_w[:,self.keybody_ids],\n'
new="""                    foot_velocity=data.body_link_lin_vel_w[:,self.keybody_ids],
                    reference_foot_velocity=ref['body_lin_vel_w'][frames][:,self.reference_keybody_ids],
                    base_linear_acceleration=(data.root_link_lin_vel_w-self._reward_previous_base_linear)/self.step_dt,
                    base_angular_acceleration=(data.root_link_ang_vel_w-self._reward_previous_base_angular)/self.step_dt,
"""
assert s.count(old)==1
p.write_text(s.replace(old,new))
'''
launch=r'''
import os,sys,json,subprocess
from pathlib import Path
from omegaconf import OmegaConf
root=Path(sys.argv[1]); runtime=Path(sys.argv[2]);sys.path.insert(0,str(runtime/'src'))
from sim2real.config.runtime import compose_experiment
from sim2real.config.schema import Experiment
source=root/'runs/zuoyou_kuabu_wbto_dr_privileged/zuoyou-kuabu-wbto-dr-privileged-env10240-10000-20260914'
checkpoint=max(source.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[1]))
run='zuoyou-kuabu-feet-only-from'+checkpoint.stem.split('_')[1]+'-env10240-10000-20260915'
args=['experiment=zuoyou_kuabu_feet_only','train.resume_mode=finetune',
      'train.checkpoint='+str(checkpoint),'train.finetune_load_optimizer=true',
      'train.finetune_load_curriculum=true','+train.finetune_keep_iteration=true',
      'train.iteration_mode=additional','machine.runs_dir='+str(root/'runs')]
c=compose_experiment(runtime,args).config
old=OmegaConf.merge(OmegaConf.structured(Experiment),OmegaConf.load(source/'resolved_config.yaml'))
old.task.base_position_error_m=0.30
old.task.base_orientation_error_rad=0.90
old.randomization.capability.passing.tracking_error_max=None
for key in ('task','robot','motion','observation','action','network','sim','randomization','algorithm'):
    assert OmegaConf.to_container(c[key],resolve=True)==OmegaConf.to_container(old[key],resolve=True),key
env=dict(os.environ,PYTHONPATH=str(runtime/'src'),PYTHONUNBUFFERED='1')
command=[sys.executable,'-u','-B','-m','sim2real.cli.train','--project-root',str(runtime),'--run-name',run,*args]
p=subprocess.run([*command,'--preflight'],cwd=runtime,env=env,capture_output=True,text=True)
if p.returncode:print(p.stdout,p.stderr);raise SystemExit(p.returncode)
log=root/'outputs/launch_logs'/(run+'.log')
if (root/'runs/zuoyou_kuabu_feet_only'/run).exists():raise FileExistsError(run)
with log.open('x') as stream:
    process=subprocess.Popen(command,cwd=runtime,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=process.pid,checkpoint=str(checkpoint),run=run,log=str(log))),flush=True)
'''
python='/home/xiaoyang/miniconda3/envs/env_isaaclab/bin/python'
if '--launch-only' not in sys.argv:
    subprocess.run(['ssh','server1',shlex.join([python,'-c',prepare,remote,runtime])],check=True)
for name in ('src/sim2real/mdp/stepping_legacy.py','src/sim2real/curricula/capability.py','configs/reward/feet_only.yaml','configs/experiment/zuoyou_kuabu_feet_only.yaml'):
    subprocess.run(['scp',str(root/name),'server1:'+runtime+'/'+name],check=True)
subprocess.run(['ssh','server1',shlex.join([python,'-c',launch,remote,runtime])],check=True)
