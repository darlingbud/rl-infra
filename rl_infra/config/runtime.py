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
    from rl_infra.policy.observation_spec import validate_observation
    from rl_infra.config.reward import validate_config as validate_reward
    from rl_infra.config.randomization import validate_randomization
    from rl_infra.config.collection import validate_collection

    check(c.schema_version == '1.0', 'schema_version', 'unsupported version')
    # AMP 开关与任务名必须一致：启用 AMP 意味着判别奖励取代任务奖励，任务面用 amp 档位。
    check(not c.amp.enabled or c.task.name == 'amp', 'amp.enabled',
          'AMP requires task.name=amp (see configs/environment/task/amp.yaml)')
    check(c.task.name != 'amp' or c.amp.enabled, 'task.name',
          'task.name=amp requires amp.enabled=true')
    check(bool(c.name.strip()) and '/' not in c.name and '\\\\' not in c.name,
          'name', 'expected experiment name, not path')

    def positive(path, integer=False):
        value = OmegaConf.select(c,path)
        check(not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value) and value > 0
              and (not integer or type(value) is int),path,'expected positive finite '+('integer' if integer else 'number'))

    for path in ('sim.decimation','train.num_envs','train.steps_per_env','train.iterations','train.save_interval',
                 'algorithm.num_learning_epochs','algorithm.num_mini_batches','evaluation.num_envs',
                 'sim.solver_position_iterations','sim.solver_velocity_iterations','sim.gpu_max_rigid_patch_count'):
        positive(path,True)
    for path in ('sim.dt','sim.env_spacing','sim.ground_size','sim.friction',
                 'robot.models.mujoco.timestep','robot.reference_position_tolerance_m','robot.reference_orientation_tolerance_rad',
                 'task.episode_length_s','task.base_contact_force_n','task.foot_position_error_m',
                 'task.base_roll_pitch_rad','task.base_speed_m_s','task.base_position_error_m',
                 'task.base_height_error_m','task.base_horizontal_error_m',
                 'task.base_orientation_error_rad','task.base_orientation_abort_rad',
                 'algorithm.learning_rate','algorithm.max_grad_norm','algorithm.clip_param',
                 'algorithm.value_loss_coef','algorithm.desired_kl','network.init_noise_std','network.min_noise_std',
                 'network.max_noise_std','evaluation.duration_s','deployment.control_dt'):
        positive(path)
    from rl_infra.policy.action_scale import resolve_scale
    from rl_infra.policy.action_std import resolve_noise_std_mode
    from rl_infra.policy.gains import resolve_gain
    for name in ('stiffness','damping','effort_limit','armature'):
        if name in ('effort_limit','armature') and c.robot[name] is None:
            continue
        try:
            resolve_gain(c.robot[name], [], allow_zero=name=='armature')
        except ValueError as exc:
            check(False, 'robot.'+name, str(exc))
    try:
        resolve_scale(c.action.scale, [])
    except ValueError as exc:
        check(False, 'action.scale', str(exc))
    for path,allowed in {
        'task.name':('joint_tracking','amp'), 'robot.name':('go2',), 'motion.required_profile':('training',),
        'motion.loop_mode':('repeat','manifest'), 'task.foot_error_frame':('base',), 'task.foot_metric_frame':('base',),
        'action.kind':('reference_residual',), 'action.squash':('tanh','none'),
        'network.kind':('actor_critic_mlp',), 'network.activation':('elu','relu','tanh'),
        'algorithm.name':('ppo',), 'algorithm.schedule':('adaptive','fixed'), 'sim.backend':('isaaclab',),
        'train.iteration_mode':('total','additional'), 'train.resume_mode':('none','full','weights_only','finetune'),
        'evaluation.backend':('isaaclab','mujoco'), 'deployment.backend':('unitree',),
        'deployment.mode':('readonly','shadow','execute'), 'robot.actuator_kind':('unitree_go2','ideal_pd'),
        'sim.material_combine_mode':('average','min','max','multiply'),
    }.items():
        check(OmegaConf.select(c,path) in allowed,path,'unsupported value')
    check(not c.robot.models.isaaclab.fix_base and c.robot.models.isaaclab.merge_fixed_joints,
          'robot.models.isaaclab','requires floating base and fixed-joint merging; URDF dont_collapse preserves feet')
    check(list(c.robot.keybody_names) == list(c.task.foot_names) == list(c.reward.zest.keybody_names),
          'task.foot_names','robot, reward, termination and critic must share keybody ordering')
    check(len(c.robot.keybody_names)==4 and len(set(c.robot.keybody_names))==4,
          'robot.keybody_names','Go2 requires four unique feet')
    check(0 < c.robot.soft_joint_limit_factor <= 1,'robot.soft_joint_limit_factor','must be in (0,1]')
    for name in ('joint_friction','viscous_friction','joint_friction_coeff'):
        try:
            resolve_gain(c.robot[name], [], allow_zero=True)
        except ValueError as exc:
            check(False, 'robot.'+name, str(exc))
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
    from rl_infra.policy.initialization import resolve_hidden_bias, resolve_output_init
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
        check(not c.amp.enabled,'motion.chain',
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
    for path,validator,value in [('rsi',validate_rsi,c.rsi),('observation',validate_observation,c.observation),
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
        validate_wrench(c.assistive_wrench,c.rsi)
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
        for key in ('robot.asset_manifest', 'robot.models.mujoco.asset_manifest',
                    'robot.models.isaaclab.asset_manifest', 'motion.bundle', 'train.checkpoint',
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
        value = paths['robot.asset_manifest']
        if value is None:
            issues.append('robot.asset_manifest: not selected')
        elif not Path(value).is_file():
            issues.append(f'robot.asset_manifest: missing {value}')
        clips = paths['motion.clips']
        if not clips:
            issues.append('motion.bundle: not selected')
        issues.extend(f'motion.bundles: missing {clip}' for clip in clips if not Path(clip).is_dir())
        checkpoint = paths['train.checkpoint']
        if checkpoint is not None and not Path(checkpoint).is_file():
            issues.append(f'train.checkpoint: missing {checkpoint}')
        if not issues:
            from rl_infra.artifacts.robot_asset import check_motion_asset
            from rl_infra.motions.validation import inspect_motion
            from rl_infra.motions.requirements import check_training_rate
            from rl_infra.artifacts.robot_asset import resolve_asset
            from rl_infra.motions.requirements import check_reward_reference
            from rl_infra.artifacts.kinematics import reference_fk_report
            from rl_infra.artifacts.robot_asset import contained
            asset = resolve_asset(Path(paths['robot.asset_manifest']))
            for clip in clips:
                try:
                    motion = inspect_motion(clip)
                    check_training_rate(motion)
                    check(motion.manifest['profile'] == 'training', 'motion.required_profile', 'training package required')
                    check_motion_asset(motion, Path(paths['robot.asset_manifest']))
                    check_reward_reference(self.config.reward, motion, asset)
                    reference_fk_report(motion, contained(Path(paths['robot.asset_manifest']).parent,asset['entrypoint']),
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
        with initialize_config_dir(version_base='1.3', config_dir=str(root / 'configs')):
            raw = compose(config_name='config', overrides=overrides)
        config = OmegaConf.merge(OmegaConf.structured(Experiment), raw)
        OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
        OmegaConf.resolve(config)
        validate(config)
        OmegaConf.set_readonly(config, True)
        hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in sorted((root / 'configs').rglob('*.yaml'))}
        result = ComposedExperiment(config, root, overrides, hashes)
        result.paths()
        return result
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError(f'configuration: {exc}') from exc
