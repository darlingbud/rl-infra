"""Single-frame policy/value and frame-local residual dynamics for Go2."""
import torch
from torch import nn
from rl_infra.learning.normalization.reference import RunningNorm
from rl_infra.learning.network.reference_tracking import mlp
from rl_infra.environment.task.reference_tracking.rotations import (quat_to_mat,mat_to_quat,
    so3_exp,so3_log,yaw_mat)
from rl_infra.learning.network.initialization import apply_init
from rl_infra.environment.robot.auxiliary import episode_measurement


class ScalarNet(nn.Module):
    def __init__(self,inp,hidden,out,c,kind):
        super().__init__()
        self.norm=RunningNorm(inp,eps=c.normalization.epsilon,max_count=c.normalization.max_count)
        self.net=mlp(inp,list(hidden),out,act={'elu':nn.ELU,'relu':nn.ReLU,'tanh':nn.Tanh}[c.network.activation])
        apply_init(self.net,c.network.init[kind+'_output'],c.network.init.hidden_bias)
    def forward(self,x):
        return self.net(self.norm(x))


class Dynamics(nn.Module):
    """Source-style local increments plus explicitly supervised absolute sensors.

    Root xy/yaw are excluded from input. Height, rotation x/z axes, body-frame
    velocities, policy-order q/dq and actual acceleration/torque/forces remain.
    This Go2 model is an adaptation, not a claim of original G1 weight parity.
    """
    def __init__(self,task,c):
        super().__init__(); self.task=task
        # quaternion (4) becomes orientation tangent (3) in output.
        self.in_norm=RunningNorm(task.state_dim+2*task.n+task.context_dim,
            eps=c.normalization.epsilon,max_count=c.normalization.max_count)
        self.out_norm=RunningNorm(task.state_dim-1,eps=c.normalization.world_output_epsilon,
            max_count=c.normalization.max_count)
        floor=c.normalization.world_output_floor
        blocks=('position','rotation','linear_velocity','angular_velocity','joint_position',
                'joint_velocity','joint_acceleration','computed_torque','contact_force','contact_force')
        sizes=(3,3,3,3,task.n,task.n,task.n,task.n,3,12)
        self.register_buffer('output_floor',torch.cat([torch.full((size,),floor[name]) for name,size in zip(blocks,sizes)]))
        self.net=mlp(self.in_norm.mean.numel(),list(c.network.world_hidden_dims),task.state_dim-1,
                     act=nn.SiLU,layer_norm=True)
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def inputs(self,s,a,ctx,clock):
        p,q,v,w,j,dj,acc,tau,bf,ff=self.task.unpack(s)
        # Read-time validity covers fresh capture and legacy replay alike. Do not
        # mask outputs/targets: s1 has already completed its physical step.
        acc,tau,bf,ff=(episode_measurement(value,clock[:,2]) for value in (acc,tau,bf,ff))
        R=quat_to_mat(q); inv=R.transpose(-1,-2)
        local=lambda x:(inv@x[...,None])[...,0]
        tilt=yaw_mat(R).transpose(-1,-2)@R
        # Force vectors are rotated too; no yaw leakage from auxiliary sensors.
        return torch.cat((p[:,2:3],tilt[:,:,0],tilt[:,:,2],local(v),local(w),j,dj,acc,tau,
                          local(bf),(inv[:,None]@ff.reshape(-1,4,3,1))[...,0].flatten(1),a,self.task.action_target(a,clock),ctx),-1)

    def targets(self,s,s1):
        p,q,v,w,j,dj,acc,tau,bf,ff=self.task.unpack(s)
        p1,q1,v1,w1,j1,dj1,acc1,tau1,bf1,ff1=self.task.unpack(s1)
        R=quat_to_mat(q); R1=quat_to_mat(q1); H=yaw_mat(R); inv=R.transpose(-1,-2)
        local=lambda x:(inv@x[...,None])[...,0]
        return torch.cat(((H.transpose(-1,-2)@(p1-p)[...,None])[...,0],so3_log(inv@R1),
            local(v1-v),local(w1-w),j1-j,dj1-dj,acc1,tau1,local(bf1),
            (inv[:,None]@ff1.reshape(-1,4,3,1))[...,0].flatten(1)),-1)

    def scale(self):
        return self.out_norm.std().clamp_min(self.output_floor)

    def error(self,predicted,target):
        # Physical manifold error plus sensor error in the target body frame.
        y=self.targets(target,predicted)
        *_,acc,tau,bf,ff=self.task.unpack(target)
        R=quat_to_mat(self.task.unpack(target)[1]).transpose(-1,-2)
        aux=torch.cat((acc,tau,(R@bf[...,None])[...,0],
                       (R[:,None]@ff.reshape(-1,4,3,1))[...,0].flatten(1)),-1)
        return torch.cat((y[:,:12+2*self.task.n],y[:,12+2*self.task.n:]-aux),-1)

    def step(self,s,a,ctx,clock):
        p,q,v,w,j,dj,acc,tau,bf,ff=self.task.unpack(s)
        delta=self.net(self.in_norm(self.inputs(s,a,ctx,clock)))*self.scale()+self.out_norm.mean
        dp,rot,dv,dw,djpos,djvel,dacc,dtau,dbf,dff=delta.split((3,3,3,3,self.task.n,
            self.task.n,self.task.n,self.task.n,3,12),-1)
        R=quat_to_mat(q); H=yaw_mat(R)
        world=lambda x:(R@x[...,None])[...,0]
        return torch.cat((p+(H@dp[...,None])[...,0],mat_to_quat(R@so3_exp(rot)),
            v+world(dv),w+world(dw),j+djpos,dj+djvel,dacc,dtau,world(dbf),
            (R[:,None]@dff.reshape(-1,4,3,1))[...,0].flatten(1)),-1)
