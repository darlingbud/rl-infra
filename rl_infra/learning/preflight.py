"""Resource and contract checks for the minimal joint-reference training task."""
import hashlib
import json
import math
from pathlib import Path

from omegaconf import OmegaConf
from rl_infra.environment.robot.robot_asset import resolve_asset, check_motion_asset, sha256, contained
from rl_infra.environment.motion.validation import inspect_motion, require
from rl_infra.policy.contract import interface


def check_resume_files(config, checkpoint_path):
    """Cheap resume failures before FK/SimulationApp; do not deserialize tensors twice."""
    if config.train.resume_mode == 'none':
        return
    path = Path(checkpoint_path)
    require(path.is_file(),'train.checkpoint',f'checkpoint file not found: {path}')
    require(path.stat().st_size > 0,'train.checkpoint','checkpoint file is empty')
    if config.get('runtime') == 'go2_shared':
        for config_path in (path.parent/'resolved_config.yaml',
                            path.parent.parent/'resolved_config.yaml'):
            if not config_path.is_file():
                continue
            saved = OmegaConf.load(config_path)
            if (OmegaConf.select(saved, 'runtime') == 'tracking_shared'
                    and OmegaConf.select(saved, 'robot.name') == 'go2_12dof_reference'):
                raise ValueError(
                    'Legacy Go2 tracking_shared checkpoints use the incompatible two-input '
                    'history/goal policy and cannot be resumed by go2_shared. Start a new '
                    'go2_shared run with the desired observation terms and temporal windows.'
                )
        runtime_contract = path.parent/'runtime_contract.json'
        if runtime_contract.is_file():
            saved_runtime = json.loads(runtime_contract.read_text())
            from rl_infra.learning.runtime.composition import training_capability_identity
            from rl_infra.learning.runtime.go2.checkpoint_contract import (
                TASK_SEMANTICS_VERSION,
            )
            if saved_runtime.get('task_semantics_version') != TASK_SEMANTICS_VERSION:
                raise ValueError(
                    'Go2 checkpoint has no compatible task-semantics version; '
                    'legacy checkpoints require a new run (no implicit migration).'
                )
            if saved_runtime.get('capability_identity') != training_capability_identity(config):
                raise ValueError(
                    'Go2 checkpoint task/backend capability identity mismatch'
                )
    if config.train.resume_mode == 'finetune':
        from rl_infra.policy.contract import validate_interface
        saved_path = path.parent/'policy_interface.json'
        require(saved_path.is_file(),'train.checkpoint',f'missing finetune interface: {saved_path}')
        saved = json.loads(saved_path.read_text())
        require(isinstance(saved,dict) and isinstance(saved.get('joint_names'),list),
                'train.checkpoint','invalid finetune policy interface')
        compatible = config
        if config.train.finetune_reset_critic:
            from rl_infra.config.schema import Experiment
            config_path = path.parent/'resolved_config.yaml'
            require(config_path.is_file(),'train.checkpoint',f'missing finetune configuration: {config_path}')
            old = OmegaConf.merge(OmegaConf.structured(Experiment),OmegaConf.load(config_path))
            compatible = OmegaConf.create(OmegaConf.to_container(config,resolve=True))
            compatible.observation.critic_terms = old.observation.critic_terms
            compatible.observation.critic_history_terms = old.observation.critic_history_terms
        # Current joint order and actual topology are checked during restore.
        validate_interface(compatible,saved,saved['joint_names'])


def preflight(experiment):
    c, paths = experiment.config, experiment.paths()
    check_resume_files(c, paths['train.checkpoint'])
    clips = paths.get('motion.clips') or []
    require(bool(clips),'motion.bundle','select an explicit trajectory asset directory')
    from rl_infra.environment.motion.requirements import check_training_rate
    from rl_infra.environment.motion.requirements import check_reward_reference
    # 先逐条过 50 Hz 门槛（不依赖模型/物理），再建库做跨轨迹一致性校验。
    inspections = [(Path(clip).name, inspect_motion(clip)) for clip in clips]
    for _, inspection in inspections:
        check_training_rate(inspection)
    # 多条轨迹：库负责"每条各自解析循环 + 校验共用同一套关节/刚体/fps"，并按轨迹给出
    # 身份与哈希。单条轨迹时库的下游接口与旧的单个 motion 一致（arrays/manifest/hashes）。
    from rl_infra.environment.motion.library import MotionLibrary
    motion = MotionLibrary.from_motions(inspections, c.motion)
    from rl_infra.environment.motion.generate import from_config as generation_config
    from rl_infra.environment.motion.generate import generate as generate_trajectory
    generation = generation_config(c.motion)
    from rl_infra.environment.motion.loop import runtime_reference_arrays
    from rl_infra.environment.robot.kinematics import reference_fk_report
    from rl_infra.environment.robot.robot_asset import contained
    asset_path = Path(paths['sim.robot.models.isaaclab.asset_manifest'])
    asset = resolve_asset(asset_path)
    fk_reports, loops = {}, {}
    for identity, clip in zip(motion.identities, motion.clips):
        # 检查对象与运行时一致：库里的参考数组来自 effective_loop 的 generation 规格，
        # 这里按同一规格生成一份用于校验的 inspection。
        checked = generate_trajectory(clip.motion, **generation) if generation else clip.motion
        loop = clip.loop
        check_motion_asset(checked, asset_path)
        m = checked.manifest
        require(m['profile'] == 'training','motion.required_profile','training package required')
        require(m['robot_interface_id'] == c.robot.interface_id,'robot.interface_id','motion interface mismatch')
        require(m['environment']['kind'] == 'flat', 'environment', 'minimal backend supports flat ground only')
        if c.task.provider == 'reference_tracking':
            check_reward_reference(c.reward, checked, asset)
        # Exercise the backend's own slice so a loop the runner cannot consume fails here
        # rather than after the simulator has been loaded.
        require(len(runtime_reference_arrays(checked,loop)['timestamps']) == loop['end_frame_exclusive'],
                'loop', 'runtime reference length differs from the frame bound')
        if loop['mode'] == 'repeat':
            expected_motion_end = len(checked.arrays['timestamps'])-int(loop.get('source_endpoint_included',False))
            require(loop['start_frame'] == 0 and loop.get('motion_end_frame_exclusive',loop['end_frame_exclusive']) == expected_motion_end,
                    'loop', 'minimal backend supports whole-clip loops, optionally excluding one duplicate endpoint')
            require(loop['cycle_translation_w'] == [0,0,0] and loop['cycle_yaw_rad'] == 0,
                    'loop', 'translated/turning loops are not implemented')
        fk_reports[identity] = reference_fk_report(checked, contained(asset_path.parent,asset['entrypoint']),
                             c.robot.reference_position_tolerance_m,c.robot.reference_orientation_tolerance_rad)
        loops[identity] = loop
    single = motion.identities[0] if len(motion.clips) == 1 else None
    first = motion.clips[0].motion.manifest
    policy = interface(c, motion.arrays['joint_names'].tolist())
    policy['asset_manifest_sha256'] = sha256(asset_path)
    policy['source_asset_manifest_sha256'] = first['asset']['manifest_sha256']
    # 单条轨迹保持旧形状（同一份报告/同一份循环规格），多条轨迹改为按轨迹身份分组。
    policy['reference_fk_check'] = fk_reports[single] if single else fk_reports
    policy['motion_hashes'] = motion.hashes
    policy['reference_loop'] = loops[single] if single else loops
    return motion, asset, policy, contract_digest(c,policy)


def contract_digest(c, policy):
    sections = ['termination','task','robot','action','observation','reward','network','algorithm','sim','motion',
                'randomization','initialization','assistive_wrench']
    if c.get('runtime') == 'go2_shared':
        sections.append('normalization')
    if c.algorithm.name == 'amp_ppo':
        # AMP 影响奖励语义（任务奖励与判别奖励混合），只在选择该算法时纳入契约：
        # mimic 的契约因此保持逐位不变。
        sections.append('amp')
    contract = {'policy': policy, 'configuration': {k: OmegaConf.to_container(c[k], resolve=True)
                for k in sections}}
    # Artifact identity is determined by hashes; file location is machine-specific.
    sim_robot=contract['configuration']['sim'].get('robot',{})
    for model in sim_robot.get('models',{}).values():
        model.pop('asset_manifest',None)
    contract['configuration']['motion'].pop('bundle')
    # 轨迹目录同样是机器相关的路径：身份由 policy.motion_hashes（逐轨迹文件哈希 + 轨迹集合）
    # 决定，因此这里把 bundle/bundles 都剔除 —— 单条轨迹的契约因此与改动前逐位一致。
    contract['configuration']['motion'].pop('bundles', None)
    if contract['configuration']['motion'].get('chain') == 'none':
        # 默认行为与改动前一致，因此默认值不写入契约：既有检查点的契约保持逐位相同。
        # 非默认（接续）会改变参考语义，必须留在契约里。
        contract['configuration']['motion'].pop('chain', None)
    # 网络初始化只决定新建策略的 t=0 权重；恢复（full / weights_only / finetune）会用检查点
    # 覆盖权重，因此不参与契约——否则新增这些配置项会让已有检查点失去 full 恢复能力。
    contract['configuration']['network'].pop('init')
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return digest
