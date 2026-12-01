"""Explicit PD actuator with an optional Go2 torque-speed clipping envelope.

Neither this actuator nor the current environment DR implements command delay
or a motor response time constant. Joint friction is a separate PhysX parameter.
"""
import torch
from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import configclass
from rl_infra.environment.robot.actuator import torque_limit


class Go2Actuator(IdealPDActuator):
    def __init__(self,cfg,*args,**kwargs):
        super().__init__(cfg,*args,**kwargs)
        self._joint_vel = torch.zeros_like(self.computed_effort)
        self._effort_y1 = self._parse_joint_parameter(cfg.y1,20.2)
        self._effort_y2 = self._parse_joint_parameter(cfg.y2,23.4)
        self.available_effort = torch.zeros_like(self.computed_effort)

    def compute(self,control_action,joint_pos,joint_vel):
        self._joint_vel.copy_(joint_vel)
        return super().compute(control_action,joint_pos,joint_vel)

    def _clip_effort(self,effort):
        limit = torque_limit(effort,self._joint_vel,self._effort_y1,self._effort_y2,self.cfg.x1,self.cfg.x2)
        # Save the exact envelope used at this physics step, including direction
        # and pre-integration velocity. Rewards must not recompute at a later dq.
        self.available_effort.copy_(limit)
        return effort.clamp(min=-limit,max=limit)


@configclass
class Go2ActuatorCfg(IdealPDActuatorCfg):
    class_type: type = Go2Actuator
    x1: float = 13.5
    x2: float = 30.
    y1: float = 20.2
    y2: float = 23.4
