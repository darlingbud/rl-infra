"""Strict shared-task schema; tunable defaults belong to Hydra YAML recipes."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from omegaconf import MISSING

from rl_infra.config.reference_reset import ReferenceInitialization, ReferenceRandomization

from rl_infra.config.schema import Collection, Machine, Termination, TrackingMetrics, Reward as MimicReward


@dataclass
class Robot:
    interface_id: Optional[str] = None
    keybody_names: List[str] = field(default_factory=list)
    standing_joint_pos: Optional[List[float]] = None
    stiffness: Any = None
    damping: Any = None
    effort_limit: Any = None
    keypoint_semantics: str = 'tracked_link_origins_v1'
    keypoint_positions: Dict[str,List[float]] = field(default_factory=dict)
    soft_joint_limit_factor: float = 0.9
    name: str = MISSING
    joint_names: List[str] = field(default_factory=list)
    tracked_bodies: List[str] = field(default_factory=list)


@dataclass
class ReferenceSimRobot:
    urdf: Optional[str] = None
    mjcf_manifest: Optional[str] = None
    armature: Optional[List[float]] = None
    frictionloss: Optional[List[float]] = None


@dataclass
class Simulation:
    robot: ReferenceSimRobot = field(default_factory=ReferenceSimRobot)
    engine: str = 'mujoco'
    executor: str = 'warp'
    backend: str = MISSING
    physics_dt: float = MISSING
    control_substeps: int = MISSING
    control_dt: float = MISSING
    self_collisions: bool = MISSING
    cone: Optional[str] = None
    integrator: Optional[str] = None
    solver_iterations: Optional[int] = None
    solver_ls_iterations: Optional[int] = None
    multiccd: Optional[bool] = None
    nativeccd: Optional[bool] = None
    impratio: Optional[float] = None


@dataclass
class Motion:
    format: str = MISSING
    manifest: Optional[str] = None
    fps: float = MISSING
    quaternion_order: str = MISSING
    normalize_initial_xy: bool = MISSING
    normalize_initial_yaw: bool = MISSING


@dataclass
class Task:
    kind: str = MISSING
    max_episode_steps: int = MISSING
    height_error_m: Optional[float] = MISSING
    tilt_error: Optional[float] = MISSING


@dataclass
class Observation:
    noise_distribution: str = 'uniform'
    noise_half_width: Dict[str,float] = field(default_factory=dict)
    goal_joint_velocity_scale: float = 0.1
    kind: str = MISSING
    history_length: int = MISSING
    future_frames: int = MISSING
    reference_orientation: bool = MISSING
    noise: bool = MISSING
    history_initialization: str = MISSING


@dataclass
class Action:
    scale: Any = None
    clip: Optional[float] = None
    squash: str = 'none'
    clip_target_to_limits: bool = False
    kind: str = MISSING
    previous_action: str = MISSING


@dataclass
class Reward:
    kind: str = MISSING
    body_pos_std: float = MISSING
    body_ori_std: float = MISSING
    body_linvel_std: float = MISSING
    body_angvel_std: float = MISSING
    root_pos_std: float = MISSING
    root_ori_std: float = MISSING
    action_rate_weight: float = MISSING
    joint_limit_weight: float = MISSING
    soft_limit_factor: float = MISSING
    mimic: Optional[MimicReward] = None


@dataclass
class Network:
    kind: str = MISSING
    encoder_hidden: List[int] = field(default_factory=list)
    decoder_hidden: List[int] = field(default_factory=list)
    critic_hidden: List[int] = field(default_factory=list)
    world_hidden: List[int] = field(default_factory=list)
    latent_dim: int = MISSING


@dataclass
class Normalization:
    kind: str = MISSING
    epsilon: float = MISSING
    world_output_epsilon: float = MISSING
    max_count: float = MISSING
    actor_source: str = MISSING
    critic_source: str = MISSING
    update_boundary: str = MISSING


@dataclass
class WorldModel:
    rollout_window: int = MISSING
    batches_per_update: int = MISSING
    batch_size: int = MISSING


@dataclass
class Replay:
    capacity_vector_steps: int = MISSING


@dataclass
class Imagination:
    horizon: int = MISSING
    batch_size: int = MISSING
    use_critic: bool = MISSING
    height_temperature: float = MISSING
    tilt_temperature: float = MISSING


@dataclass
class Schedule:
    updates_per_vector_step: str = MISSING
    warmup_vector_steps: int = MISSING
    world_only_updates: int = MISSING


@dataclass
class SupervisedOdometry:
    enabled: bool = False
    history_length: int = 8
    hidden_dims: List[int] = field(default_factory=lambda: [128, 128])
    learning_rate: float = 0.001
    velocity_loss_weight: float = 1.0
    displacement_loss_weight: float = 1.0
    sequence_length: int = 16


@dataclass
class PPO:
    rollout_steps: int = MISSING
    epochs: int = MISSING
    minibatches: int = MISSING
    clip: float = MISSING
    entropy_coefficient: float = MISSING


@dataclass
class Algorithm:
    name: str = MISSING
    learning_rate: float = MISSING
    gamma: float = MISSING
    lam: float = MISSING
    exploration_std: float = MISSING
    bound_bootstrap: bool = False
    critic_epochs: Optional[int] = None
    critic_minibatches: Optional[int] = None
    lr_decay_updates: Optional[int] = None
    world_model: Optional[WorldModel] = None
    replay: Optional[Replay] = None
    imagination: Optional[Imagination] = None
    schedule: Optional[Schedule] = None
    odometry: SupervisedOdometry = field(default_factory=SupervisedOdometry)
    ppo: Optional[PPO] = None


@dataclass
class Budget:
    wall_time_s: float = MISSING
    real_vector_steps: int = MISSING
    algorithm_updates: int = MISSING


@dataclass
class Train:
    num_envs: int = MISSING
    seed: int = MISSING
    budget: Budget = field(default_factory=Budget)
    checkpoint: Optional[str] = None
    resume_mode: str = MISSING
    checkpoint_interval_s: float = MISSING
    checkpoint_keep_last: int = 3


@dataclass
class Execution:
    precision: str = MISSING
    compile: bool = MISSING
    capture_graph: bool = MISSING
    release_phase_cache: bool = MISSING
    policy_microbatch: int = MISSING


@dataclass
class Evaluation:
    kind: str = MISSING
    enabled: bool = MISSING
    interval_s: float = MISSING


@dataclass
class TrackingExperiment:
    schema_version: str = MISSING
    runtime: str = MISSING
    name: str = MISSING
    robot: Robot = field(default_factory=Robot)
    sim: Simulation = field(default_factory=Simulation)
    motion: Motion = field(default_factory=Motion)
    task: Task = field(default_factory=Task)
    termination: Termination = field(default_factory=Termination)
    tracking: TrackingMetrics = field(default_factory=TrackingMetrics)
    observation: Observation = field(default_factory=Observation)
    initialization: ReferenceInitialization = field(default_factory=ReferenceInitialization)
    randomization: ReferenceRandomization = field(default_factory=ReferenceRandomization)
    action: Action = field(default_factory=Action)
    # compose_experiment installs the strict reward schema selected by kind.
    reward: Any = MISSING
    network: Network = field(default_factory=Network)
    normalization: Normalization = field(default_factory=Normalization)
    algorithm: Algorithm = field(default_factory=Algorithm)
    train: Train = field(default_factory=Train)
    execution: Execution = field(default_factory=Execution)
    evaluation: Evaluation = field(default_factory=Evaluation)
    machine: Machine = field(default_factory=Machine)
    collection: Collection = field(default_factory=Collection)
