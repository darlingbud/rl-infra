"""OhMyAMP task terms; regularization uses IsaacLab built-ins."""

from __future__ import annotations
import torch
from isaaclab.managers import SceneEntityCfg


def track_reference_yaw_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: TurnCommand = env.command_manager.get_term(command_name)
    error = command.reference_yaw - command.accumulated_yaw
    return torch.exp(-torch.square(error) / std**2)


def track_yaw_rate_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: TurnCommand = env.command_manager.get_term(command_name)
    error = command.reference_rate - command.yaw_rate
    return torch.exp(-torch.square(error) / std**2)


def reached_target(env: ManagerBasedRLEnv, command_name: str, std: float = 0.15) -> torch.Tensor:
    command: TurnCommand = env.command_manager.get_term(command_name)
    return torch.exp(-torch.square(command.yaw_error) / std**2)


def yaw_overshoot_l2(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: TurnCommand = env.command_manager.get_term(command_name)
    progress = command.accumulated_yaw * torch.sign(command.target_yaw)
    overshoot = torch.clamp(progress - command.target_yaw.abs(), min=0.0)
    return torch.square(overshoot)


def success_bonus(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: TurnCommand = env.command_manager.get_term(command_name)
    return command.success.float()


def still_after_completion(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg | None = None
) -> torch.Tensor:
    command: TurnCommand = env.command_manager.get_term(command_name)
    asset = env.scene[asset_cfg.name] if asset_cfg is not None else env.scene['robot']
    joint_vel = asset.data.joint_vel
    return torch.sum(torch.square(joint_vel), dim=-1) * command.completed.float()


def turn_command(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: TurnCommand = env.command_manager.get_term(command_name)
    return command.command


def turn_reference_yaw(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: TurnCommand = env.command_manager.get_term(command_name)
    return command.reference_yaw.unsqueeze(-1)


def turn_reference_rate(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: TurnCommand = env.command_manager.get_term(command_name)
    return command.reference_rate.unsqueeze(-1)


def turn_accumulated_yaw(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: TurnCommand = env.command_manager.get_term(command_name)
    return command.accumulated_yaw.unsqueeze(-1)


def turn_yaw_rate(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: TurnCommand = env.command_manager.get_term(command_name)
    return command.yaw_rate.unsqueeze(-1)


def turn_success(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command: TurnCommand = env.command_manager.get_term(command_name)
    return command.success
