"""Single-frame policy/value and frame-local residual dynamics for Go2."""
import torch
from torch import nn
from rl_infra.learning.normalization.reference import RunningNorm
from rl_infra.model.network.reference_tracking import mlp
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


