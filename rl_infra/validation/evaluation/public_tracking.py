"""CPU evaluation adapter; all clocks, errors and reductions use public kernels."""
import torch
from rl_infra.learning.reward.tracking import TrackingState
from rl_infra.learning.metrics.physical_tracking import errors, SEMANTICS
from rl_infra.learning.metrics.tracking import RolloutMetrics
from rl_infra.environment.motion.sampling import sample_motion_state


class CpuTransitionTracking:
    def __init__(self, arrays, base, feet, sample_dt):
        self.arrays={k:torch.as_tensor(v,dtype=torch.float64) for k,v in arrays.items()
                     if k in ('joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w','contact_state')}
        self.base,self.feet,self.sample_dt=base,feet,sample_dt
        self.metrics=RolloutMetrics()
        self.active=True
        self.valid_transitions=0

    def sample(self, times):
        return sample_motion_state(self.arrays,torch.as_tensor(times,dtype=torch.float64),self.sample_dt)

    @staticmethod
    def current(p,q,v,w,joints,vel,keypoints):
        tensor=lambda x:torch.as_tensor(x,dtype=torch.float64).unsqueeze(0)
        return TrackingState(tensor(p),tensor(q),tensor(w),tensor(v),tensor(joints),tensor(keypoints),None,tensor(vel))

    def record(self,current,snapshot,failed):
        b,f=self.base,self.feet
        reference=TrackingState(snapshot['body_pos_w'][:,b],snapshot['body_quat_w'][:,b],
            snapshot['body_ang_vel_w'][:,b],snapshot['body_lin_vel_w'][:,b],snapshot['joint_pos'],
            snapshot['body_pos_w'][:,f],None,snapshot['joint_vel'])
        values=errors(current,reference)
        row={'tracking_valid':self.active}
        for name,value in values.items():
            row[SEMANTICS+'/'+name]=float(value[0]) if self.active else None
            if self.active:self.metrics.add(name,value)
        self.valid_transitions+=int(self.active)
        self.active &= not failed
        return row

    def finish(self):
        return dict(tracking_semantics=SEMANTICS,tracking=self.metrics.drain(),
                    tracking_valid_transitions=self.valid_transitions,
                    tracking_scope='Executed transitions through first failure, including the terminal sample; later viewing samples are masked')
