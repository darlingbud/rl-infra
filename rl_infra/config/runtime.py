"""Compose, validate and snapshot project configuration without launching backends."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from rl_infra.config.schema import Experiment

if not OmegaConf.has_resolver('termination_fraction'):
    OmegaConf.register_new_resolver('termination_fraction',lambda threshold,ratio: float(threshold)*float(ratio))


class ConfigurationError(ValueError):
    pass


def check(ok, path, message):
    if not ok:
        raise ConfigurationError(f'{path}: {message}')


def motion_clips(paths):
    """实际要加载的轨迹目录：顺序为 [motion.bundle] + motion.bundles。

    单条轨迹时就只有一个元素，与改动前的行为完全一致。
    """
    clips = []
    if paths.get('motion.bundle'):
        clips.append(paths['motion.bundle'])
    clips.extend(paths.get('motion.bundles') or [])
    return clips


def project_path(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def locate_project(root=None) -> Path:
    if root is not None:
        candidates = [Path(root).expanduser().resolve()]
    else:
        candidates = [Path.cwd(), Path(__file__).resolve().parents[2]]
    for candidate in candidates:
        if (candidate / 'configs/config.yaml').is_file() and (candidate / 'pyproject.toml').is_file():
            return candidate.resolve()
    raise ConfigurationError('project_root: provide --project-root pointing to the refactor project')


def validate(c: DictConfig) -> None:
    """Validate only the current contract, before importing simulation backends."""
    from rl_infra.config.rsi import validate_rsi
    from rl_infra.learning.observation.spec import validate_observation
    from rl_infra.config.reward import validate_config as validate_reward
    from rl_infra.config.randomization import validate_randomization
    from rl_infra.config.collection import validate_collection

    from rl_infra.config.capabilities import validate_sim_route, validate_tracking_protocol
    validate_sim_route(c)
    validate_tracking_protocol(c)
    registered = None
    if c.get('runtime') == 'go2_shared':
        from rl_infra.learning.runtime.composition import registered_training_names
        registered = registered_training_names()
        check(c.task.provider in registered['tasks'], 'task.provider',
              f'no registered task for {c.task.provider!r}')
        check(c.algorithm.name in registered['learning_routes'], 'algorithm.name',
              f'no registered learning route for {c.algorithm.name!r}; AMP-style rewards are '
              'a separate extension and AMP training is not implemented')
        check(c.sim.backend in registered['backends'], 'sim.backend',
              f'no registered backend for {c.sim.backend!r}; no backend fallback is available')
    check(c.termination.kind in ('backend_native','height_tilt_v1'),'termination.kind','unsupported failure protocol')
    check(c.schema_version in ('1.0','2.0'), 'schema_version', 'unsupported version')
    if c.reward.zest is not None and c.reward.zest.input_semantics == 'control_transition_v1':
        check(c.robot.effort_limit is not None,'robot.effort_limit','public transitions require explicit static rated effort')
        check(c.action.clip == 20.,'action.clip','control_transition_v1 requires execution clip 20')
        check(c.action.previous_action == 'executed','action.previous_action','control_transition_v1 requires executed residual history')
        check(c.termination.kind == 'height_tilt_v1',
              'termination', 'control_transition_v1 requires public termination')
    from rl_infra.config.capabilities import validate_standard_go2_keypoints
    validate_standard_go2_keypoints(c.robot)
    from rl_infra.environment.robot.definitions import GO2_JOINT_NAMES
    check(c.robot.interface_id=='go2-12dof-v1','robot.interface_id','Go2 requires the standard robot interface')
    check(len(c.robot.standing_joint_pos)==12 and all(math.isfinite(v) for v in c.robot.standing_joint_pos),'robot.standing_joint_pos','requires 12 finite standard-order standing positions')
    check(list(c.robot.joint_names) == list(GO2_JOINT_NAMES),'robot.joint_names','expected Go2 standard FL/FR/RL/RR hip/thigh/calf order')
    check(c.task.provider != 'commanded_yaw_turn' or c.termination.kind=='backend_native','termination','commanded-yaw requires its dedicated task guards')
    is_amp = c.algorithm.name == 'amp_ppo'
    check((c.algorithm.runner == 'amp_on_policy') == is_amp, 'algorithm.runner',
          'amp_ppo requires amp_on_policy; other algorithms require on_policy')
    check(not is_amp or c.task.provider == 'commanded_yaw_turn', 'task.provider',
          'amp_yaw_turn requires the commanded_yaw_turn task provider')
    check(not is_amp or c.action.kind == 'default_pose_residual', 'action.kind',
          'amp_yaw_turn must not use a reference trajectory as its action baseline')
    check(not is_amp or c.amp.task_reward_weight > 0, 'amp.task_reward_weight',
          'a commanded AMP task requires nonzero task reward weight')
    check(not is_amp or not c.amp.global_obs, 'amp.global_obs',
          'yaw-turn AMP discriminator observations must be heading-local')
    check(bool(c.name.strip()) and '/' not in c.name and '\\\\' not in c.name,
          'name', 'expected experiment name, not path')

    def positive(path, integer=False):
        value = OmegaConf.select(c,path)
        check(not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value) and value > 0
              and (not integer or type(value) is int),path,'expected positive finite '+('integer' if integer else 'number'))

    for path in ('sim.decimation','train.num_envs','train.steps_per_env','train.iterations','train.save_interval','train.keep_last_checkpoints',
                 'algorithm.num_learning_epochs','algorithm.num_mini_batches','evaluation.num_envs',
                 'sim.solver_position_iterations','sim.solver_velocity_iterations','sim.gpu_max_rigid_patch_count'):
        positive(path,True)
    for path in ('sim.dt','sim.env_spacing','sim.ground_size','sim.friction',
                 'sim.robot.models.mujoco.timestep','robot.reference_position_tolerance_m','robot.reference_orientation_tolerance_rad',
                 'task.episode_length_s','task.base_contact_force_n','task.foot_position_error_m',
                 'task.base_roll_pitch_rad','task.base_speed_m_s','task.base_position_error_m',
                 'task.base_height_error_m','task.base_horizontal_error_m',
                 'task.base_orientation_error_rad','task.base_orientation_abort_rad',
                 'algorithm.learning_rate','algorithm.max_grad_norm','algorithm.clip_param',
                 'algorithm.value_loss_coef','algorithm.desired_kl','network.init_noise_std','network.min_noise_std',
                 'network.max_noise_std','evaluation.duration_s','deployment.control_dt'):
        if path.startswith('task.') and path != 'task.episode_length_s' and c.termination.kind == 'height_tilt_v1':
            check(OmegaConf.select(c,path) is None,path,'native termination guards must be null for height_tilt_v1; use termination parameters')
        else:
            positive(path)
    if c.sim.backend == 'mujoco_warp':
        positive('sim.physics_dt')
        positive('sim.control_substeps', True)
        check(type(c.sim.solver_iterations) is int and c.sim.solver_iterations > 0,
              'sim.solver_iterations', 'positive integer required')
        check(type(c.sim.solver_ls_iterations) is int and c.sim.solver_ls_iterations > 0,
              'sim.solver_ls_iterations', 'positive integer required')
        check(math.isclose(c.sim.physics_dt*c.sim.control_substeps,
                           c.sim.dt*c.sim.decimation, rel_tol=0, abs_tol=1e-9),
              'sim.control_substeps', 'physics_dt × control_substeps must equal the configured control period')
    from rl_infra.learning.action.scale import resolve_scale
    from rl_infra.model.network.noise import resolve_noise_std_mode
    from rl_infra.environment.robot.gains import resolve_gain
    for path in ('robot.stiffness','robot.damping','robot.effort_limit','sim.robot.armature'):
        value=OmegaConf.select(c,path)
        if value is None and path in ('robot.effort_limit','sim.robot.armature'):
            continue
        try:
            resolve_gain(value,c.robot.joint_names,allow_zero=path in ('robot.damping','sim.robot.armature'))
        except ValueError as exc:
            check(False,path,str(exc))
    try:
        resolve_scale(c.action.scale, c.robot.joint_names)
    except ValueError as exc:
        check(False, 'action.scale', str(exc))
    if c.get('runtime') == 'go2_shared':
        task_providers = registered['tasks']
        learning_routes = registered['learning_routes']
        backends = registered['backends']
    else:
        task_providers = ('reference_tracking','commanded_yaw_turn')
        learning_routes = ('mimic_ppo','amp_ppo')
        backends = ('isaaclab',)
    for path,allowed in {
        'task.name':('motion_tracking','yaw_turn'), 'task.provider':task_providers,
        'robot.name':('go2',), 'motion.required_profile':('training',),
        'motion.loop_mode':('repeat','manifest'), 'task.foot_error_frame':('base',), 'task.foot_metric_frame':('base',),
        'action.previous_action':('raw','executed'),
        'action.kind':('reference_residual','default_pose_residual'), 'action.squash':('tanh','none'),
        'network.kind':('actor_critic_mlp',), 'network.activation':('elu','relu','tanh'),
        'algorithm.name':learning_routes, 'algorithm.runner':('on_policy','amp_on_policy'),
        'algorithm.schedule':('adaptive','fixed'),
        'sim.backend':backends,
        'train.iteration_mode':('total','additional'), 'train.resume_mode':('none','full','weights_only','finetune'),
        'evaluation.backend':('isaaclab','mujoco'), 'deployment.backend':('unitree',),
        'deployment.mode':('readonly','shadow','execute'), 'robot.actuator_kind':('unitree_go2','ideal_pd'),
        'initialization.kind':('reference_state','motion_state'),
        'sim.material_combine_mode':('average','min','max','multiply'),
    }.items():
        check(OmegaConf.select(c,path) in allowed,path,'unsupported value')
    check((c.initialization.kind == 'motion_state') == is_amp, 'initialization.kind',
          'amp_ppo requires motion_state; mimic_ppo requires reference_state')
    check(type(c.initialization.normalize_world_xy) is bool
          and type(c.initialization.normalize_world_yaw) is bool,
          'initialization.normalize_world', 'expected booleans')
    check(not c.sim.robot.models.isaaclab.fix_base and c.sim.robot.models.isaaclab.merge_fixed_joints,
          'sim.robot.models.isaaclab','requires floating base and fixed-joint merging; URDF dont_collapse preserves feet')
    reward_keybodies = list(c.reward.zest.keybody_names) if c.reward.zest is not None else list(c.task.foot_names)
    check(list(c.robot.keybody_names) == list(c.task.foot_names) == reward_keybodies,
          'task.foot_names','robot, reward, termination and critic must share keybody ordering')
    check(len(c.robot.keybody_names)==4 and len(set(c.robot.keybody_names))==4,
          'robot.keybody_names','Go2 requires four unique feet')
    check(0 < c.robot.soft_joint_limit_factor <= 1,'robot.soft_joint_limit_factor','must be in (0,1]')
    for path in ('sim.robot.models.mujoco.joint_friction','sim.robot.models.mujoco.viscous_friction',
                 'sim.robot.models.isaaclab.joint_friction_coeff'):
        try:
            resolve_gain(OmegaConf.select(c,path),c.robot.joint_names,allow_zero=True)
        except ValueError as exc:
            check(False,path,str(exc))
    if c.robot.actuator_kind == 'unitree_go2':
        curve=c.robot.torque_speed
        check(set(curve)=={'x1','x2','y1','y2'} and all(math.isfinite(v) and v > 0 for v in curve.values())
              and curve.x2>curve.x1,'robot.torque_speed','invalid torque-speed envelope')
    check(c.network.min_noise_std <= c.network.init_noise_std <= c.network.max_noise_std,
          'network.init_noise_std','outside configured bounds')
    mode_ok = True
    try:
        resolve_noise_std_mode(c.network.noise_std_mode)
    except ValueError:
        mode_ok = False
    check(mode_ok, 'network.noise_std_mode','expected fixed / constant / variable (or 0 / 1 / 2)')
    for name in ('actor_hidden_dims','critic_hidden_dims'):
        values=c.network[name]
        check(bool(values) and all(type(v) is int and v>0 for v in values),'network.'+name,'positive integer widths required')
    from rl_infra.model.network.initialization import resolve_hidden_bias, resolve_output_init
    for path, spec in (('network.init.actor_output', c.network.init.actor_output),
                       ('network.init.critic_output', c.network.init.critic_output),
                       ('amp.discriminator_output', c.amp.discriminator_output)):
        try:
            resolve_output_init(spec)
        except ValueError as exc:
            check(False, path, str(exc))
    for path, value in (('network.init.hidden_bias', c.network.init.hidden_bias),
                        ('amp.discriminator_hidden_bias', c.amp.discriminator_hidden_bias)):
        try:
            resolve_hidden_bias(value, path)
        except ValueError as exc:
            check(False, path, str(exc))
    widths = c.amp.hidden_dims
    check(bool(widths) and all(type(v) is int and v > 0 for v in widths),
          'amp.hidden_dims','positive integer widths required')
    check(c.amp.activation in ('relu','elu','tanh'), 'amp.activation','unsupported value')
    check(c.amp.optimizer.type in ('SGD','Adam'), 'amp.optimizer.type','unsupported value')
    for path in ('amp.num_obs_steps','amp.epochs','amp.replay_samples','amp.buffer_size',
                 'amp.normalizer.samples'):
        positive(path,True)
    for path in ('amp.batch_size','amp.reward_scale','amp.normalizer.clip','amp.normalizer.min_std',
                 'amp.optimizer.learning_rate'):
        positive(path)
    check(isinstance(c.amp.duration_time,(int,float)) and not isinstance(c.amp.duration_time,bool)
          and math.isfinite(c.amp.duration_time) and c.amp.duration_time >= 0,
          'amp.duration_time','expected nonnegative finite number')
    if c.amp.num_obs_steps == 1:
        check(c.amp.duration_time == 0, 'amp.duration_time',
              'must be zero when amp.num_obs_steps is one')
    for path in ('amp.logit_reg','amp.grad_penalty','amp.reward_weight','amp.task_reward_weight',
                 'amp.optimizer.momentum','amp.optimizer.weight_decay'):
        value = OmegaConf.select(c,path)
        check(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value >= 0,
              path,'nonnegative finite number required')
    for name in ('gamma','lam'):
        check(math.isfinite(c.algorithm[name]) and 0<c.algorithm[name]<=1,'algorithm.'+name,'must be in (0,1]')
    check(math.isfinite(c.algorithm.entropy_coef) and c.algorithm.entropy_coef>=0,'algorithm.entropy_coef','must be nonnegative')
    if c.action.clip is not None:
        positive('action.clip')
    check(math.isfinite(c.motion.loop_stationary_s) and c.motion.loop_stationary_s>=0,'motion.loop_stationary_s','must be nonnegative')
    check(c.motion.extend_mode in ('none','pingpong','cycle'),'motion.extend_mode',
          'expected none, pingpong or cycle')
    check(isinstance(c.motion.extend_harmonics,int) and not isinstance(c.motion.extend_harmonics,bool)
          and 1<=c.motion.extend_harmonics<=64,'motion.extend_harmonics','must be an integer in 1..64')
    check(math.isfinite(c.motion.extend_duration_s) and c.motion.extend_duration_s>=0,'motion.extend_duration_s','must be nonnegative')
    # 多条轨迹：目录之间不能重复（重复会加载出两条同身份轨迹，采样范围被静默放大）。
    extras = [str(entry) for entry in (c.motion.bundles or [])]
    check(all(entry.strip() for entry in extras),'motion.bundles','entries must be non-empty paths')
    repeated = sorted({entry for entry in extras if extras.count(entry) > 1})
    check(not repeated,'motion.bundles','duplicate trajectory directories: '+', '.join(repeated))
    check(c.motion.bundle is None or str(c.motion.bundle) not in extras,
          'motion.bundles','duplicate trajectory directories: '+str(c.motion.bundle))
    # 多条轨迹接续：一次性轨迹播完后把下一条对齐到机器人当前位姿接着播（见 motions/transform.py）。
    check(c.motion.chain in ('none','sequential','random'),'motion.chain',
          'expected none, sequential or random')
    if c.motion.chain != 'none':
        # 接续只在"轨迹会播完"时才有意义：闭合轨迹会环绕，永远到不了末尾。
        check(c.motion.loop_mode=='manifest','motion.loop_mode',
              'chaining needs per-clip loop semantics: set motion.loop_mode=manifest so one-shot clips end instead of wrapping')
        check(not c.task.terminate_at_motion_end,'task.terminate_at_motion_end',
              'chaining continues onto the next clip at the clip end; end the episode on failure or the episode clock')
        # 接续会给每条 env 一个自己的参考坐标系（位姿对齐），判别器输入的世界系因此不再统一，
        # 专家数据却仍在原始坐标系 —— 先不支持同时开启，避免判别器靠"帧偏移"分辨策略/专家。
        check(c.algorithm.name != 'amp_ppo','motion.chain',
              'chained references are per-environment frames; disable amp or use motion.chain=none')
    if c.motion.extend_mode != 'none':
        check(c.motion.loop_stationary_s==0,'motion.loop_stationary_s','generation owns the cycle layout; append no stationary hold')
        if c.motion.extend_mode=='cycle' and c.motion.extend_keep_travel:
            # A travelling extension advances every cycle, so it cannot wrap onto itself: the
            # generator declares a one-shot clip and the episode ends on the motion clock, the
            # same contract as an unextended one-shot recording.
            check(c.motion.loop_mode in ('manifest','none'),'motion.loop_mode',
                  'a travelling cycle extension is a one-shot clip: set motion.loop_mode=manifest '
                  '(the generated clip declares none), or motion.extend_keep_travel=false for a '
                  'closed loop in place')
        else:
            check(c.motion.loop_mode in ('manifest','repeat'),'motion.loop_mode','generation requires a repeatable loop mode')
            check(not c.task.terminate_at_motion_end,'task.terminate_at_motion_end','generated cycles are closed; end the episode on the episode clock')
    dt=c.sim.dt*c.sim.decimation
    check(math.isclose(dt,c.deployment.control_dt,rel_tol=1e-9),'deployment.control_dt','must equal control dt')
    # 日志按"组"选择记录哪些指标；组 = 指标键的第一段前缀（Disc / Tracking / Sampling…），
    # 'all' 表示不过滤。组名写错会导致整组指标消失，所以在这里拦下。
    from rl_infra.infrastructure.logging import groups as metric_groups
    known_groups = set(metric_groups.GROUPS) | {metric_groups.ALL}
    for output in ('tensorboard','jsonl','console'):
        groups = list(c.logging[output].groups)
        check(bool(groups) and all(isinstance(name,str) and name in known_groups for name in groups),
              'logging.'+output+'.groups','expected nonempty group names from metric_groups.GROUPS or all')
    for key in c.logging.console.metrics:
        check(isinstance(key,str) and key.strip()!='' and metric_groups.group_of(key) in known_groups,
              'logging.console.metrics','unknown metric group in '+str(key))
    check((c.train.checkpoint is None)==(c.train.resume_mode=='none'),'train.checkpoint','required only when resuming')
    finetune_flags = ('finetune_reset_critic','finetune_keep_iteration','finetune_load_optimizer',
                      'finetune_override_learning_rate')
    if c.train.resume_mode != 'finetune':
        check(not any(c.train[name] for name in finetune_flags),'train.finetune',
              'finetune options require resume_mode=finetune')
    check(not (c.train.finetune_reset_critic and c.train.finetune_load_optimizer),
          'train.finetune_reset_critic','resetting critic requires a fresh optimizer')
    check(not c.train.finetune_override_learning_rate or c.train.finetune_load_optimizer,
          'train.finetune_override_learning_rate','requires finetune_load_optimizer=true')
    samples=c.train.num_envs*c.train.steps_per_env
    check(samples>=c.algorithm.num_mini_batches and samples%c.algorithm.num_mini_batches==0,
          'algorithm.num_mini_batches','must evenly partition rollout samples')
    for path,validator,value in [('initialization',validate_rsi,c.initialization),('observation',validate_observation,c.observation),
                                 ('reward',validate_reward,c.reward)]:
        try:
            validator(value)
        except ValueError as exc:
            raise ConfigurationError(f'{path}: {exc}') from exc
    try:
        validate_randomization(c.randomization,c.observation.actor_terms)
    except ValueError as exc:
        raise ConfigurationError(f'randomization: {exc}') from exc
    if c.observation.future_reference_boundary=='episode_clamp':
        check(c.motion.loop_mode=='repeat' and not c.task.terminate_at_motion_end,
              'observation.future_reference_boundary','episode preview requires repeat motion and no clip-end termination')
        check(c.observation.reference_horizon_s==c.task.episode_length_s,
              'observation.reference_horizon_s','must match episode horizon')
    validate_collection(c)
    from rl_infra.config.wrench import validate_wrench
    try:
        validate_wrench(c.assistive_wrench,c.initialization)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc


@dataclass
class ComposedExperiment:
    config: DictConfig
    root: Path
    overrides: list[str]
    source_hashes: dict[str, str]

    def paths(self):
        paths = {}
        for key in ('sim.robot.models.isaaclab.asset_manifest', 'sim.robot.models.mujoco.asset_manifest',
                    'sim.robot.mjcf_manifest', 'motion.bundle', 'train.checkpoint',
                    'machine.runs_dir', 'machine.imports_dir', 'machine.releases_dir', 'machine.rsl_rl_dir'):
            value = OmegaConf.select(self.config, key)
            check(value is None or bool(value.strip()), key, 'empty path is not allowed')
            paths[key] = None if value is None else str(project_path(self.root, value))
        paths['motion.bundles'] = [str(project_path(self.root, str(entry)))
                                   for entry in (OmegaConf.select(self.config, 'motion.bundles') or [])]
        # 派生项：实际要加载的轨迹目录（顺序 = [motion.bundle] + motion.bundles）。
        paths['motion.clips'] = motion_clips(paths)
        return paths

    def resources(self, strict=False):
        paths = self.paths()
        issues = []
        value = paths['sim.robot.models.isaaclab.asset_manifest']
        if value is None:
            issues.append('sim.robot.models.isaaclab.asset_manifest: not selected')
        elif not Path(value).is_file():
            issues.append(f'sim.robot.models.isaaclab.asset_manifest: missing {value}')
        clips = paths['motion.clips']
        if not clips:
            issues.append('motion.bundle: not selected')
        issues.extend(f'motion.bundles: missing {clip}' for clip in clips if not Path(clip).is_dir())
        checkpoint = paths['train.checkpoint']
        if checkpoint is not None and not Path(checkpoint).is_file():
            issues.append(f'train.checkpoint: missing {checkpoint}')
        if not issues:
            from rl_infra.environment.robot.robot_asset import check_motion_asset
            from rl_infra.environment.motion.validation import inspect_motion
            from rl_infra.environment.motion.requirements import check_training_rate
            from rl_infra.environment.robot.robot_asset import resolve_asset
            from rl_infra.environment.motion.requirements import check_reward_reference
            from rl_infra.environment.robot.kinematics import reference_fk_report
            from rl_infra.environment.robot.robot_asset import contained
            asset = resolve_asset(Path(paths['sim.robot.models.isaaclab.asset_manifest']))
            for clip in clips:
                try:
                    motion = inspect_motion(clip)
                    check_training_rate(motion)
                    check(motion.manifest['profile'] == 'training', 'motion.required_profile', 'training package required')
                    check_motion_asset(motion, Path(paths['sim.robot.models.isaaclab.asset_manifest']))
                    if self.config.task.provider == 'reference_tracking':
                        check_reward_reference(self.config.reward, motion, asset)
                    reference_fk_report(motion, contained(Path(paths['sim.robot.models.isaaclab.asset_manifest']).parent,asset['entrypoint']),
                                        self.config.robot.reference_position_tolerance_m,
                                        self.config.robot.reference_orientation_tolerance_rad)
                    check(motion.manifest['robot_interface_id'] == self.config.robot.interface_id,
                          'robot.interface_id', 'motion interface mismatch')
                except ValueError as exc:
                    issues.append(str(exc))
        if strict and issues:
            raise ConfigurationError('; '.join(issues))
        return {'issues': issues, 'training_ready': False,
                'note': 'Training entrypoint exists; full kinematic validation and GPU rollout verification remain pending.'}

    def snapshot(self, directory):
        # Refuse overwriting any snapshot; never use cwd for resource resolution.
        destination = project_path(self.root, str(directory))
        payload = OmegaConf.to_yaml(self.config, resolve=True)
        metadata = {'schema_version': '1.0', 'project_root': str(self.root), 'overrides': self.overrides,
                    'resolved_paths': self.paths(), 'resources': self.resources(),
                    'config_sha256': hashlib.sha256(payload.encode()).hexdigest(),
                    'config_sources': self.source_hashes, 'versions': {}}
        for name in ('rl_infra', 'hydra-core', 'omegaconf', 'numpy'):
            try:
                metadata['versions'][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                metadata['versions'][name] = 'not-installed'
        def git(*args):
            result = subprocess.run(['git', '-C', str(self.root), *args], capture_output=True, text=True)
            return result.stdout.strip() if result.returncode == 0 else None
        metadata['git'] = {'commit': git('rev-parse', 'HEAD'), 'status': git('status', '--short', '--', '.')}
        destination.mkdir(parents=True, exist_ok=False)
        (destination / 'resolved_config.yaml').write_text(payload, encoding='utf-8')
        (destination / 'config_manifest.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
        return destination


def compose_experiment(root=None, overrides=None) -> ComposedExperiment:
    root = locate_project(root)
    overrides = list(overrides or [])
    try:
        # These typed controls accept scalar/map/vector forms. Hydra's ordinary
        # merge cannot replace a DictConfig with a ListConfig; apply only this
        # fixed, schema-checked set after group composition, preserving map merges.
        from hydra.core.override_parser.overrides_parser import OverridesParser
        parser=OverridesParser.create()
        flex_keys={'action.scale','robot.stiffness','robot.damping','robot.effort_limit','robot.standing_joint_pos'}
        ordinary,flex=[],[]
        for item in overrides:
            parsed=parser.parse_override(item)
            if parsed.key_or_group in flex_keys and parsed.package is None and not parsed.is_delete():
                flex.append(parsed)
            else:
                ordinary.append(item)
        with initialize_config_dir(version_base='1.3', config_dir=str(root / 'configs')):
            raw = compose(config_name='config', overrides=ordinary)
            if raw.get('runtime') == 'ohmyamp' and flex:
                raw=compose(config_name='config',overrides=overrides)
                flex=[]
        for item in flex:
            value=item.value()
            current=OmegaConf.select(raw,item.key_or_group)
            OmegaConf.update(raw,item.key_or_group,value,
                             merge=isinstance(value,dict) and OmegaConf.is_dict(current),force_add=True)
        if OmegaConf.select(raw,'sim.purpose') == 'evaluation':
            raise ConfigurationError('sim=mujoco/cpu is an evaluation-only profile for sim2sim --sim-profile; batched CPU training is not implemented')
        from rl_infra.config.capabilities import validate_composed_route
        validate_composed_route(raw)
        schema, validator, composed_type = Experiment, validate, ComposedExperiment
        if raw.get('runtime') == 'go2_shared':
            from rl_infra.config.go2_shared import Go2Experiment, validate as validate_go2
            schema, validator = Go2Experiment, validate_go2
        if raw.get('runtime') == 'tracking_shared':
            from rl_infra.config.tracking.schema import TrackingExperiment
            from rl_infra.config.tracking.validate import validate as validate_tracking
            from rl_infra.config.tracking.resolve import TrackingComposedExperiment
            schema, validator, composed_type = TrackingExperiment, validate_tracking, TrackingComposedExperiment
        if raw.get('runtime') == 'ohmyamp':
            from rl_infra.config.multi_turn import MultiTurnExperiment, MultiTurnComposedExperiment, validate as validate_multi_turn
            schema, validator, composed_type = MultiTurnExperiment, validate_multi_turn, MultiTurnComposedExperiment
        structured = OmegaConf.structured(schema)
        if raw.get('runtime') == 'tracking_shared':
            # Go2 and PPO use exactly the same strict reward dataclass. The G1
            # source reward remains a distinct, explicitly selected contract.
            from rl_infra.config.schema import Reward as CommonReward
            from rl_infra.config.tracking.schema import Reward as ReferenceReward
            structured.reward = OmegaConf.structured(CommonReward if raw.reward.kind == 'zest' else ReferenceReward)
        config = OmegaConf.merge(structured, raw)
        OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
        OmegaConf.resolve(config)
        validator(config)
        if config.get('runtime') == 'go2_shared':
            from rl_infra.learning.runtime.composition import preflight_training
            preflight_training(config)
        OmegaConf.set_readonly(config, True)
        hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in sorted((root / 'configs').rglob('*.yaml'))}
        result = composed_type(config, root, overrides, hashes)
        result.paths()
        return result
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError(f'configuration: {exc}') from exc
