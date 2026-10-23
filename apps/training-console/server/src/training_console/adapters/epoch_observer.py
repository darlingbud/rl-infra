"""One watched environment, complete rollouts, no HTTP inside the GPU process."""
import json
import time
from uuid import uuid4
from ..preview.assets import ASSET


class EpochObserver:
    def __init__(self,env,config,work,assignment):
        self.env,self.work,self.assignment=env,work,assignment
        self.target=env.unwrapped
        self.dt=float(config.sim.dt*config.sim.decimation)
        self.steps=int(config.train.steps_per_env)
        self.frames=[];self.resets=[];self.episode=0;self.active=False;self.epoch=0;self.beginning=True
        self.next_sample=0.
        self.body_ids=[list(self.target.robot.body_names).index(name) for name in ASSET['link_names']]
        original=env.step
        def step(*args,**kwargs):
            if self.beginning:
                self.beginning=False
                try:watch=json.loads((work/'watch.json').read_text());self.active=watch['watching'] and watch['expires']>time.time() and time.monotonic()>=self.next_sample
                except (OSError,ValueError,KeyError):self.active=False
                if self.active:self.frames=[self.frame(0)]
            result=original(*args,**kwargs)
            if self.active:
                index=len(self.frames)
                if bool(result[2][0].item()):self.episode+=1;self.resets.append(index)
                self.frames.append(self.frame(index))
            return result
        env.step=step

    def frame(self,index):
        robot=self.target.robot
        positions=(robot.data.body_pos_w[0,self.body_ids]-self.target.scene.env_origins[0]).detach().cpu().tolist()
        quats=robot.data.body_quat_w[0,self.body_ids].detach().cpu().tolist()
        return {'t_s':index*self.dt,'episode_id':'episode-'+str(self.episode),'positions':positions,
                'quaternions':[[q[1],q[2],q[3],q[0]] for q in quats]}

    def finish(self,epoch):
        if self.active and len(self.frames)==self.steps+1:
            clip={'schema_version':'epoch_preview.v1','clip_id':str(uuid4()),'job_id':self.assignment['job_id'],
                  'attempt_id':self.assignment['attempt_id'],'epoch':int(epoch),'source':'training','env_id':0,
                  'robot_asset_id':ASSET['robot_asset_id'],'robot_asset_sha256':ASSET['sha256'],
                  'coordinate_system':'right_handed_z_up','link_names':ASSET['link_names'],'sample_dt_s':self.dt,
                  'rollout_steps':self.steps,'duration_s':self.steps*self.dt,'reset_frame_indices':self.resets,'frames':self.frames}
            temporary=self.work/'epoch.tmp';temporary.write_text(json.dumps(clip,allow_nan=False));temporary.replace(self.work/'epoch.json')
            self.next_sample=time.monotonic()+2
        self.frames=[];self.resets=[];self.active=False;self.beginning=True
