"""Source-equivalent startup randomization and trunk-force bursts.

CoM and burst helpers adapted from unitree_rl_lab (Apache-2.0; see NOTICE.md)."""

from __future__ import annotations
import torch
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg, EventTermCfg, ManagerTermBase


def randomize_inertia_tensor(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    scale_range: tuple[float, float] = (0.6, 1.4),
) -> None:
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    body_ids, _ = asset.find_bodies(asset_cfg.body_names, preserve_order=True)
    inertias = asset.root_physx_view.get_inertias().clone()
    default_inertia = asset.data.default_inertia
    ids = env_ids.to(default_inertia.device)
    scale = torch.empty(len(ids), len(body_ids), 1, device=default_inertia.device).uniform_(
        scale_range[0], scale_range[1]
    )
    inertias[ids[:, None], body_ids] = default_inertia[ids[:, None], body_ids] * scale
    asset.root_physx_view.set_inertias(inertias, torch.arange(env.scene.num_envs))


def randomize_joint_properties(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    damping_range: tuple[float, float] = (0.0, 0.4),
    armature_range: tuple[float, float] = (0.0, 0.02),
    friction_range: tuple[float, float] = (0.0, 0.02),
) -> None:
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)
    joint_ids, _ = asset.find_joints(asset_cfg.joint_names, preserve_order=True)
    shape = (len(env_ids), len(joint_ids))

    def sample(bounds: tuple[float, float]) -> torch.Tensor:
        return torch.empty(shape, device=asset.device).uniform_(bounds[0], bounds[1])

    asset.write_joint_damping_to_sim(sample(damping_range), joint_ids=joint_ids, env_ids=env_ids)
    asset.write_joint_armature_to_sim(sample(armature_range), joint_ids=joint_ids, env_ids=env_ids)
    asset.write_joint_friction_coefficient_to_sim(
        sample(friction_range), joint_ids=joint_ids, env_ids=env_ids
    )


def randomize_rigid_body_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device='cpu')
    else:
        env_ids = env_ids.cpu()
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device='cpu')
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device='cpu')
    range_list = [com_range.get(key, (0.0, 0.0)) for key in ['x', 'y', 'z']]
    ranges = torch.tensor(range_list, device='cpu')
    rand_samples = math_utils.sample_uniform(
        ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device='cpu'
    ).unsqueeze(1)
    coms = asset.root_physx_view.get_coms().clone()
    coms[:, body_ids, :3] += rand_samples
    asset.root_physx_view.set_coms(coms, env_ids)


class apply_external_force_torque_burst(ManagerTermBase):

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.asset_cfg: SceneEntityCfg = cfg.params['asset_cfg']
        self.asset = env.scene[self.asset_cfg.name]
        self.force_range = cfg.params['force_range']
        self.torque_range = cfg.params.get('torque_range', (0.0, 0.0))
        self.duration = cfg.params['duration']
        self.burst_interval_range_s = cfg.params['burst_interval_range_s']
        self.tick = cfg.params.get('tick', 0.1)
        num_envs = env.scene.num_envs
        device = self.asset.device
        num_bodies = len(self.asset_cfg.body_ids)
        self._forces = torch.zeros(num_envs, num_bodies, 3, device=device)
        self._torques = torch.zeros(num_envs, num_bodies, 3, device=device)
        self._time_to_next_burst = self._sample_interval(num_envs)
        self._burst_remaining = torch.zeros(num_envs, device=device)

    def _sample_interval(self, num: int) -> torch.Tensor:
        return math_utils.sample_uniform(
            self.burst_interval_range_s[0],
            self.burst_interval_range_s[1],
            (num,),
            device=self.asset.device,
        )

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        force_range: tuple[float, float],
        torque_range: tuple[float, float],
        duration: float,
        burst_interval_range_s: tuple[float, float],
        tick: float = 0.1,
    ):
        if env_ids is None:
            env_ids = torch.arange(env.scene.num_envs, device=self.asset.device)
        self._time_to_next_burst[env_ids] -= self.tick
        self._burst_remaining[env_ids] -= self.tick
        start = (self._time_to_next_burst[env_ids] <= 0.0) & (self._burst_remaining[env_ids] <= 0.0)
        if start.any():
            ids = env_ids[start]
            num = len(ids)
            magnitude = math_utils.sample_uniform(
                *self.force_range, (num, 1), device=self.asset.device
            )
            direction = torch.randn(num, 3, device=self.asset.device)
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-06)
            self._forces[ids] = magnitude.unsqueeze(-1) * direction.unsqueeze(1)
            self._torques[ids] = 0.0
            self._burst_remaining[ids] = self.duration
            self._time_to_next_burst[ids] = self._sample_interval(num)
        end = self._burst_remaining[env_ids] <= 0.0
        if end.any():
            ids = env_ids[end]
            self._forces[ids] = 0.0
            self._torques[ids] = 0.0
        self.asset.permanent_wrench_composer.set_forces_and_torques(
            forces=self._forces[env_ids],
            torques=self._torques[env_ids],
            body_ids=self.asset_cfg.body_ids,
            env_ids=env_ids,
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        num = self.asset.num_instances if isinstance(env_ids, slice) else len(env_ids)
        self._forces[env_ids] = 0.0
        self._torques[env_ids] = 0.0
        self._burst_remaining[env_ids] = 0.0
        self._time_to_next_burst[env_ids] = self._sample_interval(num)
