"""Resource and contract checks for the minimal joint-reference training task."""
import hashlib
import json
import math
from pathlib import Path

from omegaconf import OmegaConf
from rl_infra.artifacts.robot_asset import resolve_asset, check_motion_asset, sha256, contained
from rl_infra.motions.validation import inspect_motion, require
from rl_infra.policy.tensor import interface


def check_resume_files(config, checkpoint_path):
    """Cheap resume failures before FK/SimulationApp; do not deserialize tensors twice."""
    if config.train.resume_mode == 'none':
        return
    path = Path(checkpoint_path)
    require(path.is_file(),'train.checkpoint',f'checkpoint file not found: {path}')
    require(path.stat().st_size > 0,'train.checkpoint','checkpoint file is empty')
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
    require(paths['motion.bundle'] is not None,'motion.bundle','select an explicit trajectory asset directory')
    motion = inspect_motion(paths['motion.bundle'])
    from rl_infra.motions.generate import from_config as generation_config
    from rl_infra.motions.generate import generate as generate_trajectory
    generation = generation_config(c.motion)
    if generation is not None:
        motion = generate_trajectory(motion, **generation)
    from rl_infra.motions.requirements import check_training_rate
    check_training_rate(motion)
    asset_path = Path(paths['robot.asset_manifest'])
    asset = resolve_asset(asset_path)
    check_motion_asset(motion, asset_path)
    m = motion.manifest
    require(m['profile'] == 'training','motion.required_profile','training package required')
    require(m['robot_interface_id'] == c.robot.interface_id,'robot.interface_id','motion interface mismatch')
    from rl_infra.motions.requirements import check_reward_reference
    check_reward_reference(c.reward,motion,asset)
    require(m['environment']['kind'] == 'flat', 'environment', 'minimal backend supports flat ground only')
    # Backend expands the ground footprint to cover the configured environment count.
    from rl_infra.motions.loop import effective_loop, runtime_reference_arrays
    loop = effective_loop(motion, c.motion.loop_mode,c.motion.loop_stationary_s)
    # Exercise the backend's own slice so a loop the runner cannot consume fails here
    # rather than after the simulator has been loaded.
    require(len(runtime_reference_arrays(motion,loop)['timestamps']) == loop['end_frame_exclusive'],
            'loop', 'runtime reference length differs from the frame bound')
    if loop['mode'] == 'repeat':
        expected_motion_end = len(motion.arrays['timestamps'])-int(loop.get('source_endpoint_included',False))
        require(loop['start_frame'] == 0 and loop.get('motion_end_frame_exclusive',loop['end_frame_exclusive']) == expected_motion_end,
                'loop', 'minimal backend supports whole-clip loops, optionally excluding one duplicate endpoint')
        require(loop['cycle_translation_w'] == [0,0,0] and loop['cycle_yaw_rad'] == 0,
                'loop', 'translated/turning loops are not implemented')
    policy = interface(c, motion.arrays['joint_names'].tolist())
    policy['asset_manifest_sha256'] = sha256(asset_path)
    policy['source_asset_manifest_sha256'] = m['asset']['manifest_sha256']
    from rl_infra.artifacts.kinematics import reference_fk_report
    policy['reference_fk_check'] = reference_fk_report(motion, contained(asset_path.parent,asset['entrypoint']),
                                 c.robot.reference_position_tolerance_m,c.robot.reference_orientation_tolerance_rad)
    policy['motion_hashes'] = motion.hashes
    policy['reference_loop'] = loop
    return motion, asset, policy, contract_digest(c,policy)


def contract_digest(c, policy):
    sections = ['task','robot','action','observation','reward','network','algorithm','sim','motion',
                'randomization','rsi','assistive_wrench']
    if c.amp.enabled:
        # AMP 影响奖励语义（判别奖励取代任务奖励），只在启用时纳入契约：
        # mimic 的契约因此保持逐位不变。
        sections.append('amp')
    contract = {'policy': policy, 'configuration': {k: OmegaConf.to_container(c[k], resolve=True)
                for k in sections}}
    # Artifact identity is determined by hashes; file location is machine-specific.
    contract['configuration']['robot'].pop('asset_manifest')
    for model in contract['configuration']['robot']['models'].values():
        model.pop('asset_manifest')
    contract['configuration']['motion'].pop('bundle')
    # 网络初始化只决定新建策略的 t=0 权重；恢复（full / weights_only / finetune）会用检查点
    # 覆盖权重，因此不参与契约——否则新增这些配置项会让已有检查点失去 full 恢复能力。
    contract['configuration']['network'].pop('init')
    # TODO(AMP)：AMP 落地后需要把 'amp'（判别器）加入上面这组 sections，它影响训练语义。
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return digest
