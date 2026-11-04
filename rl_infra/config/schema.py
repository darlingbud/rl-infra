"""Typed configuration contracts. Parameter values live in YAML only."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from omegaconf import MISSING


@dataclass
class Task:
    provider: str = 'reference_tracking'
    command: Dict[str, Any] = field(default_factory=dict)
    success: Dict[str, Any] = field(default_factory=dict)
    anchor_distance_m: Optional[float] = None
    foot_error_frame: str = 'base'
    foot_metric_frame: str = 'base'
    terminate_at_motion_end: bool = False
    base_roll_pitch_rad: Optional[float] = MISSING
    base_speed_m_s: Optional[float] = MISSING
    name: str = MISSING
    episode_length_s: float = MISSING
    base_contact_force_n: Optional[float] = MISSING
    base_position_error_m: Optional[float] = MISSING
    base_height_error_m: Optional[float] = MISSING
    base_horizontal_error_m: Optional[float] = MISSING
    base_orientation_error_rad: Optional[float] = MISSING
    base_orientation_abort_rad: Optional[float] = MISSING
    foot_position_error_m: Optional[float] = MISSING
    foot_names: List[str] = MISSING


@dataclass
class MujocoModel:
    joint_friction: Any = 0.0
    viscous_friction: Any = 0.0
    asset_manifest: Optional[str] = MISSING
    timestep: float = MISSING


@dataclass
class IsaacLabModel:
    joint_friction_coeff: Any = 0.0
    replace_cylinders_with_capsules: bool = False
    mimic_rigid_properties: bool = False
    asset_manifest: Optional[str] = MISSING
    fix_base: bool = MISSING
    merge_fixed_joints: bool = MISSING
    self_collisions: bool = MISSING


@dataclass
class RobotModels:
    mujoco: MujocoModel = field(default_factory=MujocoModel)
    isaaclab: IsaacLabModel = field(default_factory=IsaacLabModel)


@dataclass
class Robot:
    tracked_bodies: List[str] = field(default_factory=list)
    keypoint_semantics: str = 'standard_foot_link_origin_v1'
    keypoint_positions: Dict[str,List[float]] = field(default_factory=dict)
    joint_names: List[str] = field(default_factory=list)
    standing_joint_pos: List[float] = field(default_factory=list)
    armature: Any = None  # None preserves model value; scalar or joint-type mapping.
    effort_limit: Any = None  # None uses asset effort; explicit values override it.
    actuator_kind: str = 'ideal_pd'
    soft_joint_limit_factor: float = 1.0
    joint_friction: Any = 0.0  # 库仑力矩 N·m（real2sim 回填）；仅用于 MuJoCo frictionloss。
    viscous_friction: Any = 0.0  # 黏性力矩 N·m·s/rad；仅用于 MuJoCo damping。
    # PhysX/IsaacLab 侧的关节摩擦**系数**（无量纲）。PhysX 模型：可用摩擦冲量 =
    # mu * |关节传递力| * dt，所以它与 N·m 的 joint_friction 不同纲，需独立标定。
    joint_friction_coeff: Any = 0.0
    torque_speed: Dict[str, float] = field(default_factory=dict)
    name: str = MISSING
    interface_id: str = MISSING
    asset_manifest: Optional[str] = MISSING
    stiffness: Any = MISSING
    damping: Any = MISSING
    keybody_names: List[str] = MISSING
    models: RobotModels = field(default_factory=RobotModels)
    reference_position_tolerance_m: float = MISSING
    reference_orientation_tolerance_rad: float = MISSING


@dataclass
class AssistiveWrench:
    enabled: bool = False
    eta: float = 0.8
    beta_max: float = 0.6
    kp_linear: float = 0.0
    kd_linear: float = 10.0
    kp_angular: float = 200.0
    kd_angular: float = 10.0


@dataclass
class RSI:
    start_mode: str = 'adaptive'
    bin_length: int = 5
    initial_failure: float = 0.0
    alpha: float = 0.005
    base_temperature: float = 1.0
    uniform_floor_weight: float = 0.15


@dataclass
class Initialization:
    """Episode-state source; reference curricula and AMP motion-state resets share this interface."""
    kind: str = 'reference_state'
    start_mode: str = 'adaptive'
    bin_length: int = 5
    initial_failure: float = 0.0
    alpha: float = 0.005
    base_temperature: float = 1.0
    uniform_floor_weight: float = 0.15
    normalize_world_xy: bool = False
    normalize_world_yaw: bool = False


@dataclass
class Motion:
    bundle: Optional[str] = MISSING
    # 追加的轨迹目录（多条轨迹训练）。加载顺序为 [bundle] + bundles：所有轨迹必须共用同一
    # 套关节/刚体与 fps（见 motions/library.py），RSI 的采样范围是所有轨迹的联合帧空间。
    bundles: List[str] = field(default_factory=list)
    # 多条轨迹的接续方式：
    #   none       每条 episode 只播一条轨迹（默认，一次性轨迹播完即结束 episode）
    #   sequential 播完接着播下一条（按 motion.clips 顺序循环）
    #   random     播完由自适应采样器再抽一条（轨迹与帧都用 RSI 的选择）
    # 接续时把新轨迹的**起点位姿刚性对齐到机器人当前 base 位姿**（对齐 xy 与朝向、不动高度），
    # 机器人不被瞬移 —— 见 motions/transform.py。
    chain: str = 'none'
    required_profile: str = MISSING
    loop_mode: str = 'manifest'
    loop_stationary_s: float = 0.0
    extend_mode: str = 'none'
    extend_duration_s: float = 0.0
    # `cycle` only: harmonics kept in the periodic resynthesis, and whether one cycle may keep its
    # travel (a walking clip keeps walking) instead of being reduced to a loop in place.
    extend_harmonics: int = 12
    extend_keep_travel: bool = True


@dataclass
class Observation:
    actor_terms: List[str] = MISSING
    critic_terms: List[str] = MISSING
    history_length: int = MISSING
    history_offsets: List[int] = field(default_factory=lambda: [0])
    reference_time_offset_steps: int = 1
    reference_horizon_s: Optional[float] = None
    future_reference_terms: List[str] = field(default_factory=list)
    future_reference_steps: int = 0
    future_reference_offsets: Optional[List[int]] = None
    future_reference_boundary: str = 'loop'
    actor_history_terms: Optional[List[str]] = None
    critic_history_terms: Optional[List[str]] = None
    history_order: str = MISSING
    reset_fill: str = MISSING
    normalization: str = MISSING
    history_layout: str = 'frame_major'


@dataclass
class Action:
    execution_clip: Optional[float] = None  # legacy read alias in public recipes
    standing_pose_source: str = 'motion_first_frame'
    previous_action: str = 'raw'
    kind: str = MISSING
    scale: Any = MISSING  # Scalar or hip_joint/thigh_joint/calf_joint mapping (rad).
    squash: str = MISSING
    clip: Optional[float] = MISSING
    # Clamp reference-residual targets to the configured soft joint limits.
    clip_target_to_limits: bool = True


@dataclass
class RewardTerm:
    weight: float = MISSING
    tracking: bool = False
    parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ZestSettings:
    kappa: float = MISSING
    keybody_names: List[str] = MISSING
    torque_source: str = MISSING
    keybody_frame: str = 'base'
    input_semantics: str = 'backend_native'
    transition_height_error_m: float = 0.25
    transition_tilt_error: float = 0.8


@dataclass
class Reward:
    kind: str = MISSING
    scale_by_dt: bool = MISSING
    terms: Dict[str, RewardTerm] = MISSING
    zest: Optional[ZestSettings] = None


@dataclass
class DRDynamics:
    static_friction: List[float] = MISSING
    dynamic_friction: List[float] = MISSING
    restitution: List[float] = MISSING
    mass_scale: List[float] = MISSING


@dataclass
class BaseCoM:
    x: List[float] = MISSING
    y: List[float] = MISSING
    z: List[float] = MISSING


@dataclass
class DRActuator:
    stiffness_scale: List[float] = MISSING
    damping_scale: List[float] = MISSING


@dataclass
class BaseImpulse:
    kind: str = MISSING
    direction: str = MISSING
    operation: str = MISSING
    interval_s: List[float] = MISSING
    vxy_m_s: float = MISSING


@dataclass
class FootForceRandomization:
    enabled: bool = MISSING
    magnitude_n: List[float] = MISSING
    duration_s: float = MISSING
    interval_s: List[float] = MISSING


@dataclass
class ObservationNoise:
    enabled: bool = MISSING
    distribution: str = MISSING
    actor_only: bool = MISSING
    std: Dict[str, float] = MISSING


@dataclass
class BaseTorqueRandomization:
    enabled: bool = False
    magnitude_nm: List[float] = field(default_factory=lambda: [0.0, 0.0])
    duration_s: float = 0.2
    interval_s: List[float] = field(default_factory=lambda: [2.0, 5.0])


@dataclass
class Randomization:
    enabled: bool = MISSING
    dynamics: DRDynamics = field(default_factory=DRDynamics)
    base_com_offset: BaseCoM = field(default_factory=BaseCoM)
    actuator: DRActuator = field(default_factory=DRActuator)
    external_disturbance: BaseImpulse = field(default_factory=BaseImpulse)
    foot_force: FootForceRandomization = field(default_factory=FootForceRandomization)
    base_torque: BaseTorqueRandomization = field(default_factory=BaseTorqueRandomization)
    observation_noise: ObservationNoise = field(default_factory=ObservationNoise)


@dataclass
class OutputInit:
    """输出层初始化。default 不动权重；uniform 取 ±scale；orthogonal 取 gain=scale。"""
    scheme: str = 'default'
    # scheme=default 时忽略；uniform 为半宽，orthogonal 为 gain。
    scale: Optional[float] = None
    # None 表示保持框架默认 bias，给数值则覆盖输出层 bias。
    bias: Optional[float] = None


@dataclass
class NetworkInit:
    """隐藏层权重保持框架默认（kaiming），这里只按需覆盖 bias。"""
    # None 表示保持框架默认 bias。
    hidden_bias: Optional[float] = None
    actor_output: OutputInit = field(default_factory=OutputInit)
    critic_output: OutputInit = field(default_factory=OutputInit)


@dataclass
class AmpNormalizer:
    """判别输入的运行统计归一化（MimicKit `Normalizer`）。"""
    clip: float = 10.0
    min_std: float = 1e-4
    # MimicKit 的更新上限样本数：1e8 意味着每轮都更新。
    samples: int = 100000000


@dataclass
class AmpOptimizer:
    """判别器优化器（MimicKit `disc_optimizer`；SGD 固定 momentum=0.9）。"""
    type: str = 'SGD'
    learning_rate: float = 2.5e-4
    momentum: float = 0.9
    weight_decay: float = 1e-4


@dataclass
class Amp:
    """AMP learned-reward model selected by ``algorithm.name=amp_ppo``.

    There is deliberately no enabled flag: selecting the AMP trainer is the
    single source of truth. Task semantics remain independent of this model.
    """
    # 网络：fc_2layers_1024units（layer_sizes = [1024, 512]），激活默认 ReLU。
    hidden_dims: List[int] = field(default_factory=lambda: [1024, 512])
    activation: str = 'relu'
    # 判别输入：过去 num_obs_steps 帧（含当前帧）。根据 duration_time 和控制周期
    # 自动选择最小整数跳帧间隔，确保历史覆盖时间不少于 duration_time。
    num_obs_steps: int = 10
    duration_time: float = 0.3
    global_obs: bool = True
    root_height_obs: bool = True
    dof_vel_obs: bool = True
    # 训练：batch = batch_size × num_envs，步数 = ceil(样本/batch) × epochs。
    epochs: int = 2
    batch_size: float = 2.0
    replay_samples: int = 1000
    buffer_size: int = 200000
    # 损失与奖励。
    logit_reg: float = 0.01
    grad_penalty: float = 5.0
    reward_scale: float = 2.0
    reward_weight: float = 1.0
    task_reward_weight: float = 0.0
    normalizer: AmpNormalizer = field(default_factory=AmpNormalizer)
    optimizer: AmpOptimizer = field(default_factory=AmpOptimizer)
    discriminator_hidden_bias: Optional[float] = None
    discriminator_output: OutputInit = field(default_factory=OutputInit)


@dataclass
class Network:
    kind: str = MISSING
    actor_hidden_dims: List[int] = MISSING
    critic_hidden_dims: List[int] = MISSING
    activation: str = MISSING
    init_noise_std: float = MISSING
    min_noise_std: float = MISSING
    max_noise_std: float = MISSING
    # 动作标准差模式：fixed / constant / variable（也可写 0 / 1 / 2）。
    # 默认 variable，与历史上"每个动作一个可学习 log_std"的行为一致。
    noise_std_mode: str = "variable"
    init: NetworkInit = field(default_factory=NetworkInit)


@dataclass
class Algorithm:
    name: str = MISSING
    runner: str = 'on_policy'
    learning_rate: float = MISSING
    gamma: float = MISSING
    lam: float = MISSING
    clip_param: float = MISSING
    entropy_coef: float = MISSING
    num_learning_epochs: int = MISSING
    num_mini_batches: int = MISSING
    max_grad_norm: float = MISSING
    value_loss_coef: float = MISSING
    use_clipped_value_loss: bool = MISSING
    schedule: str = MISSING
    desired_kl: float = MISSING


@dataclass
class SimRobot:
    models: RobotModels = field(default_factory=RobotModels)


@dataclass
class Sim:
    robot: SimRobot = field(default_factory=SimRobot)
    engine: str = 'isaaclab'
    executor: str = 'physx'
    material_combine_mode: str = 'average'
    gpu_max_rigid_patch_count: int = 163840
    backend: str = MISSING
    dt: float = MISSING
    decimation: int = MISSING
    env_spacing: float = MISSING
    ground_size: float = MISSING
    friction: float = MISSING
    solver_position_iterations: int = MISSING
    solver_velocity_iterations: int = MISSING


@dataclass
class Train:
    keep_last_checkpoints: int = 5
    finetune_reset_critic: bool = False
    randomize_initial_episode_length: bool = False
    finetune_keep_iteration: bool = False
    finetune_load_optimizer: bool = False
    finetune_override_learning_rate: bool = False
    num_envs: int = MISSING
    steps_per_env: int = MISSING
    iterations: int = MISSING
    iteration_mode: str = MISSING
    save_interval: int = MISSING
    seed: int = MISSING
    resume_mode: str = MISSING
    checkpoint: Optional[str] = MISSING


@dataclass
class Evaluation:
    foot_amplitude_axes: List[str] = field(default_factory=lambda: ['z'])
    backend: str = MISSING
    num_envs: int = MISSING
    duration_s: float = MISSING


@dataclass
class Deployment:
    backend: str = MISSING
    mode: str = MISSING
    control_dt: float = MISSING


@dataclass
class Machine:
    device: str = MISSING
    runs_dir: str = MISSING
    imports_dir: str = MISSING
    releases_dir: str = MISSING
    rsl_rl_dir: str = MISSING


@dataclass
class Collection:
    memory_recording: dict[str, Any] = field(default_factory=dict)
    enabled: bool = False
    schema_version: str = '1.0'
    robot_interface_id: str = 'go2-12dof-v1'
    backend: str = 'isaaclab'
    duration_s: float = 60.0
    output_dir: str = 'outputs/collection'
    policy_every_steps: int = 1
    feedback_sampling: str = 'native'
    missing_value: str = 'nan'
    capture_pre_action: bool = True
    capture_post_physics_before_reset: bool = True
    signal_groups: List[str] = field(default_factory=list)
    metadata: List[str] = field(default_factory=list)


@dataclass
class LogOutput:
    enabled: bool = True
    # 记录哪些指标组；组 = 指标键的第一段前缀（Disc / Tracking / Sampling…），'all' 表示不过滤。
    # 任务件档位（configs/infrastructure/logging/mimic.yaml、amp.yaml）在这里按任务分家。
    groups: List[str] = field(default_factory=lambda: ['all'])


@dataclass
class ConsoleOutput(LogOutput):
    # 控制台逐项打印的精选键（按给定顺序）；留空则只打印 PPO 一行。
    metrics: List[str] = field(default_factory=list)


@dataclass
class Logging:
    tensorboard: LogOutput = field(default_factory=LogOutput)
    jsonl: LogOutput = field(default_factory=LogOutput)
    console: ConsoleOutput = field(default_factory=ConsoleOutput)


@dataclass
class TrackingMetrics:
    semantics: str = 'physical_tracking_v1'
    training_aggregation: str = 'transition_mean'
    evaluation_aggregation: str = 'clip_mean'
    terminal_transition: str = 'valid'
    failed_tail: str = 'masked'
    units: str = 'mm_deg_rad_s'


@dataclass
class Termination:
    kind: str = 'backend_native'
    height_error_m: float = 0.15
    tilt_error: float = 0.8


@dataclass
class Experiment:
    schema_version: str = MISSING
    name: str = MISSING
    logging: Logging = field(default_factory=Logging)
    task: Task = field(default_factory=Task)
    termination: Termination = field(default_factory=Termination)
    tracking: TrackingMetrics = field(default_factory=TrackingMetrics)
    robot: Robot = field(default_factory=Robot)
    motion: Motion = field(default_factory=Motion)
    rsi: RSI = field(default_factory=RSI)
    initialization: Initialization = field(default_factory=Initialization)
    assistive_wrench: AssistiveWrench = field(default_factory=AssistiveWrench)
    observation: Observation = field(default_factory=Observation)
    action: Action = field(default_factory=Action)
    reward: Reward = field(default_factory=Reward)
    randomization: Randomization = field(default_factory=Randomization)
    network: Network = field(default_factory=Network)
    amp: Amp = field(default_factory=Amp)
    algorithm: Algorithm = field(default_factory=Algorithm)
    sim: Sim = field(default_factory=Sim)
    train: Train = field(default_factory=Train)
    evaluation: Evaluation = field(default_factory=Evaluation)
    deployment: Deployment = field(default_factory=Deployment)
    machine: Machine = field(default_factory=Machine)
    collection: Collection = field(default_factory=Collection)
