"""Build the source-equivalent ManagerBased environment from grouped YAML settings."""

from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import torch
import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as common
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg
from omegaconf import OmegaConf

from rl_infra.environment.robot.robot_asset import contained, resolve_asset
from rl_infra.learning.amp.multi_turn import DiscObsHistory, MotionLibrary, compute_disc_obs
from .actuator import UnitreeActuatorCfg
from .commands import TurnCommandCfg
from . import mdp, events


@configclass
class MultiTurnEnvCfg(ManagerBasedRLEnvCfg):
    amp: object = None


def _parameters(value):
    if isinstance(value, dict):
        if 'entity' in value:
            return SceneEntityCfg(
                value['entity'], **{k: v for k, v in value.items() if k != 'entity'}
            )
        return {k: _parameters(v) for k, v in value.items()}
    return value


def _term(kind, spec):
    spec = dict(spec)
    name = spec.pop('func')
    function = next(
        (getattr(module, name) for module in (mdp, events, common) if hasattr(module, name)), None
    )
    if function is None:
        raise ValueError(f'Unknown multi-turn MDP term: {name}')
    if 'noise' in spec:
        spec['noise'] = AdditiveUniformNoiseCfg(**spec['noise'])
    return kind(func=function, **_parameters(spec))


def environment_config(config, paths, cache):
    """No native experiment configuration or global task registry is changed."""
    c = OmegaConf.to_container(config, resolve=True)
    robot, settings = c['robot'], c['sim']
    asset_path = Path(paths['sim.robot.models.isaaclab.asset_manifest'])
    asset = resolve_asset(asset_path)
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=False)
    tree = ET.parse(contained(asset_path.parent, asset['entrypoint']))
    prefix = f"package://{asset['package_name']}/"
    for mesh in tree.getroot().iter('mesh'):
        mesh.set(
            'filename', str(contained(asset_path.parent, mesh.get('filename').removeprefix(prefix)))
        )
    adapted = cache / 'sim.robot.urdf'
    tree.write(adapted, encoding='utf-8', xml_declaration=True)
    material = sim.RigidBodyMaterialCfg(**settings['material'])
    scene = InteractiveSceneCfg(
        num_envs=c['train']['num_envs'], env_spacing=settings['env_spacing']
    )
    scene.terrain = TerrainImporterCfg(
        prim_path='/World/ground',
        terrain_type='plane',
        collision_group=-1,
        physics_material=material,
        debug_vis=False,
    )
    scene.robot = ArticulationCfg(
        prim_path='{ENV_REGEX_NS}/Robot',
        soft_joint_pos_limit_factor=robot['soft_joint_pos_limit_factor'],
        spawn=sim.UrdfFileCfg(
            asset_path=str(adapted),
            usd_dir=str(cache / 'usd'),
            **robot['spawn'],
            rigid_props=sim.RigidBodyPropertiesCfg(**robot['rigid']),
            articulation_props=sim.ArticulationRootPropertiesCfg(**robot['articulation']),
            joint_drive=sim.UrdfConverterCfg.JointDriveCfg(
                gains=sim.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(**robot['initial_state']),
        actuators={'GO2HV': UnitreeActuatorCfg(**robot['actuator'])},
    )
    scene.contact_forces = ContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/.*',
        update_period=settings['dt'],
        **settings['contact_sensor'],
    )
    scene.light = AssetBaseCfg(
        prim_path='/World/light',
        spawn=sim.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    scene.sky_light = AssetBaseCfg(
        prim_path='/World/skyLight',
        spawn=sim.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )
    groups = {}
    for name, spec in c['observation'].items():
        group = ObservationGroupCfg(
            enable_corruption=spec['enable_corruption'], concatenate_terms=True
        )
        for key, term in spec['terms'].items():
            setattr(group, key, _term(ObservationTermCfg, term))
        groups[name] = group
    with np.load(Path(paths['motion.bundle']) / 'motion.npz', allow_pickle=False) as data:
        joint_names, feet = data['joint_names'].tolist(), data['foot_names'].tolist()
    return MultiTurnEnvCfg(
        seed=c['train']['seed'],
        scene=scene,
        decimation=settings['decimation'],
        episode_length_s=c['task']['episode_length_s'],
        sim=sim.SimulationCfg(
            dt=settings['dt'],
            render_interval=settings['decimation'],
            device=c['machine']['device'],
            physics_material=material,
            physx=sim.PhysxCfg(gpu_max_rigid_patch_count=settings['gpu_max_rigid_patch_count']),
        ),
        observations=SimpleNamespace(**groups),
        actions=SimpleNamespace(
            **{k: common.JointPositionActionCfg(**v) for k, v in c['task']['actions'].items()}
        ),
        commands=SimpleNamespace(turn=TurnCommandCfg(**c['task']['command'])),
        rewards=SimpleNamespace(**{k: _term(RewardTermCfg, v) for k, v in c['reward'].items()}),
        terminations=SimpleNamespace(
            **{k: _term(TerminationTermCfg, v) for k, v in c['task']['terminations'].items()}
        ),
        events=SimpleNamespace(
            **{k: _term(EventTermCfg, v) for k, v in c['randomization'].items()}
        ),
        curriculum=None,
        amp=SimpleNamespace(
            **c['amp'],
            motion_path=str(Path(paths['motion.bundle']) / 'motion.npz'),
            motion_sampling_weights=c['motion']['sampling_weights'],
            joint_names=joint_names,
            foot_names=feet,
        ),
    )


class AMPManagerBasedRLEnv(ManagerBasedRLEnv):
    cfg: MultiTurnEnvCfg

    def __init__(self, cfg: MultiTurnEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.motion_lib = MotionLibrary(
            cfg.amp.motion_path, cfg.amp.motion_sampling_weights, device=self.device
        )
        self.max_action_delay = int(cfg.amp.action_delay_steps)
        self._action_hist = torch.zeros(
            self.num_envs,
            self.max_action_delay + 1,
            self.action_manager.total_action_dim,
            device=self.device,
        )
        self._action_delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._resample_action_delay(torch.arange(self.num_envs, device=self.device))
        self.num_disc_obs_steps = int(cfg.amp.num_disc_obs_steps)
        self.disc_hist = DiscObsHistory(self.num_envs, self.num_disc_obs_steps, self.device)
        self._key_body_ids = self.scene['robot'].find_bodies(
            cfg.amp.foot_names, preserve_order=True
        )[0]
        self._joint_ids = self.scene['robot'].find_joints(cfg.amp.joint_names, preserve_order=True)[
            0
        ]
        self.disc_hist.buffer[:] = self.motion_lib.neutral_raw

    def _raw_robot_state(self) -> torch.Tensor:
        robot = self.scene['robot']
        root_pos = robot.data.root_pos_w - self.scene.env_origins
        root_quat = robot.data.root_quat_w
        joint_pos = robot.data.joint_pos[:, self._joint_ids]
        joint_vel = robot.data.joint_vel[:, self._joint_ids]
        feet_pos = (
            robot.data.body_pos_w[:, self._key_body_ids] - self.scene.env_origins[:, None, :]
        ).reshape(self.num_envs, 12)
        lin_vel = robot.data.root_link_lin_vel_w
        ang_vel = robot.data.root_link_ang_vel_w
        return torch.cat(
            [root_pos, root_quat, joint_pos, joint_vel, feet_pos, lin_vel, ang_vel], dim=-1
        )

    def amp_disc_obs(self) -> torch.Tensor:
        return compute_disc_obs(self.disc_hist.get())

    def amp_demo_disc_obs(self, count: int) -> torch.Tensor:
        raw = self.motion_lib.sample_raw_windows(count, self.num_disc_obs_steps)
        return compute_disc_obs(raw)

    def _resample_action_delay(self, env_ids) -> None:
        if self.max_action_delay <= 0 or len(env_ids) == 0:
            return
        self._action_delay[env_ids] = torch.randint(
            0, self.max_action_delay + 1, (len(env_ids),), device=self.device
        )

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self.disc_hist.fill_from_demo(
            env_ids, self.motion_lib.reset_raw(len(env_ids), self.num_disc_obs_steps)
        )
        self._resample_action_delay(env_ids)
        self._action_hist[env_ids] = 0.0

    def step(self, action):
        if self.max_action_delay > 0:
            self._action_hist = torch.roll(self._action_hist, shifts=-1, dims=1)
            self._action_hist[:, -1] = action
            delay_idx = self.max_action_delay - self._action_delay
            action = self._action_hist[torch.arange(self.num_envs, device=self.device), delay_idx]
        obs, rewards, terminated, truncated, extras = super().step(action)
        self.disc_hist.push(self._raw_robot_state())
        extras['disc_obs'] = self.amp_disc_obs()
        return (obs, rewards, terminated, truncated, extras)
