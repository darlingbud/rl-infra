"""Unitree's directional torque-speed envelope, independent of simulator."""
import torch


def torque_limit(effort, velocity, y1, y2, x1, x2):
    peak = torch.where(effort*velocity > 0,y1,y2)
    ratio = ((x2-velocity.abs())/(x2-x1)).clamp(0.,1.)
    return peak*ratio
