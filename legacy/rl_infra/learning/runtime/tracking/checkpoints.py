"""Learning-state recovery, explicitly restarting physical episodes."""
import hashlib
import json
from pathlib import Path
import random


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()


def make_contract(experiment, runtime):
    from omegaconf import OmegaConf
    from rl_infra.config.tracking.resolve import shared_configuration
    from rl_infra.environment.motion.reference_hdf5 import read_manifest
    import xml.etree.ElementTree as ET
    c,paths = experiment.config,experiment.paths()
    urdf = None if paths['sim.robot.urdf'] is None else Path(paths['sim.robot.urdf'])
    if c.motion.format == 'board_npz':
        from rl_infra.environment.motion.reference_board import read_board_manifest
        _, files = read_board_manifest(paths['motion.manifest'], joint_names=c.robot.joint_names, minimum_frames=2)
        assets = set(files)
        if paths['sim.robot.mjcf_manifest'] is not None:
            from rl_infra.backends.mujoco.model import inspect_model
            asset_path = Path(paths['sim.robot.mjcf_manifest'])
            asset = inspect_model(asset_path)
            assets.update([asset_path, *((asset_path.parent/name).resolve() for name in asset['files'])])
        else:
            assets.add(urdf)
    else:
        manifest = read_manifest(paths['motion.manifest'],joint_names=c.robot.joint_names,minimum_frames=2)
        assets = {urdf,Path(paths['motion.manifest']),*manifest.shards}
        assets.update((urdf.parent/m.get('filename')).resolve() for m in ET.parse(urdf).findall('.//mesh'))
    code = {}
    for group in ('config/tracking','environment/task/reference_tracking','learning/runtime/tracking',
                  'learning/algorithm/supermimic','learning/algorithm/reference_ppo','model/network',
                  'model/network/actor','model/network/critic','model/network/world_model'):
        for path in sorted((experiment.root/'rl_infra'/group).glob('*.py')):
            code[str(path.relative_to(experiment.root))] = file_digest(path)
    for name in ('environment/motion/reference_hdf5.py','environment/motion/reference_board.py',
                 'backends/mujoco/model.py','environment/robot/robot_asset.py','environment/motion/validation.py','backends/mujoco_warp/tracking.py',
                 'learning/normalization/reference.py',
                 'learning/action/reference_tracking.py','learning/observation/reference_tracking.py',
                 'learning/reward/reference_tracking.py','learning/reward/reference_mimic.py',
                 'learning/reward/tracking.py','learning/reward/control_transition.py','config/reward.py','environment/robot/quaternion.py',
                 'policy/reference_tracking.py','environment/task/termination.py',
                 'environment/motion/sampling.py','environment/motion/contract.py',
                 'learning/action/residual.py','learning/metrics/physical_tracking.py',
                 'backends/mujoco/joint_mapping.py','environment/task/reference_reset.py',
                 'config/reference_reset.py','config/capabilities.py','environment/robot/control.py','learning/action/scale.py'):
        path = experiment.root/'rl_infra'/name
        code[str(path.relative_to(experiment.root))] = file_digest(path)
    return {'state_semantics':'trajectory_v1', 'tracking_semantics':'physical_tracking_v1',
        'resolved_configuration':OmegaConf.to_container(c,resolve=True),
        'shared_configuration':shared_configuration(c),
        'algorithm':OmegaConf.to_container(c.algorithm,resolve=True),'num_envs':c.train.num_envs,
        'seed':c.train.seed,'runtime':runtime,'precision':c.execution.precision,
        'compile':c.execution.compile,'capture_graph':c.execution.capture_graph,
        'input_sha256':{str(p):file_digest(p) for p in sorted(assets)},'source_sha256':code}


def restore(bundle, contract, learner, env, schedule, *, mode):
    """Trusted checkpoint only. Full recovery resets physical state/history.

    Exact simulator continuation is deliberately not claimed. Validation checks
    recipe, inputs, versions and sources before applying any learning state.
    """
    import numpy as np
    import torch
    if bundle.get('format') != 'tracking_learning_state_v1':
        raise ValueError('Unsupported tracking checkpoint format')
    if mode not in ('weights_only','episode_boundary'):
        raise ValueError('Unsupported tracking recovery mode')
    saved = bundle.get('contract')
    if not isinstance(saved,dict): raise ValueError('Checkpoint lacks an identity contract')
    keys = ('shared_configuration','input_sha256') if mode == 'weights_only' else [key for key in contract if key != 'resolved_configuration']
    changed = [key for key in keys if saved.get(key) != contract[key]]
    if changed: raise ValueError(f'Checkpoint contract changed: {changed}')
    # Prevalidate state keys, sizes and numeric values before model mutation.
    has_odometry = getattr(learner, 'odometry', None) is not None
    if has_odometry and 'odometry_estimator' not in bundle:
        raise ValueError('Checkpoint lacks supervised-odometry state required by the enabled configuration')
    if has_odometry and schedule is not None and 'opt_odometry' not in bundle:
        raise ValueError('Checkpoint lacks supervised-odometry optimizer state')
    models = {'pi':learner.pi}
    if mode != 'weights_only':
        models['critic'] = learner.critic
        if schedule is not None: models['wm'] = learner.wm
    if has_odometry: models['odometry_estimator'] = learner.odometry.estimator
    names = list(models)
    for name in names:
        target,source = models[name].state_dict(),bundle[name]
        if target.keys() != source.keys(): raise ValueError(f'{name}: incompatible state keys')
        for key,value in source.items():
            if target[key].shape != value.shape or target[key].dtype != value.dtype or not torch.isfinite(value).all():
                raise ValueError(f'{name}.{key}: incompatible/nonfinite state')
    if mode == 'weights_only':
        for name in names: models[name].load_state_dict(bundle[name],strict=True)
        return None
    if schedule is not None:
        schedule.load_state_dict(bundle['schedule'])
        learner.buffer.load_state_dict(bundle['replay'])
    for name in ('bin_G','bin_w_avg'):
        source,target = bundle['curriculum'][name],getattr(env,name)
        if source.shape != target.shape or not torch.isfinite(source).all():
            raise ValueError(f'Invalid curriculum {name}')
    for name in names: models[name].load_state_dict(bundle[name],strict=True)
    if schedule is not None:
        for name in ('opt_wm','opt_pi','opt_v'): getattr(learner,name).load_state_dict(bundle[name])
        if has_odometry:
            learner.odometry.optimizer.load_state_dict(bundle['opt_odometry'])
        learner.buffer.mark_episode_boundary()
    else:
        learner.optimizer.load_state_dict(bundle['optimizer'])
        learner.learning_rate = bundle['learning_rate']
        with torch.no_grad(): learner.log_std.copy_(bundle['log_std'])
    for name in ('bin_G','bin_w_avg'): getattr(env,name).copy_(bundle['curriculum'][name])
    torch.random.set_rng_state(bundle['torch_rng'].cpu())
    torch.cuda.set_rng_state(bundle['cuda_rng'].cpu(),env.device)
    random.setstate(bundle['python_rng'])
    np.random.set_state(bundle['numpy_rng'])
    env.reset(torch.arange(env.N,device=env.device))
    return bundle['clock'].copy()


def prune_intermediate_checkpoints(directory, keep_last):
    """Only prune numbered snapshots, after the new snapshot is safely published."""
    import re
    if type(keep_last) is not int or keep_last < 1:
        raise ValueError('keep_last must be a positive integer')
    snapshots = []
    for path in Path(directory).iterdir():
        match = re.fullmatch(r'step_(\d+)\.pt', path.name)
        if match and path.is_file() and not path.is_symlink():
            snapshots.append((int(match[1]), path))
    for _, path in sorted(snapshots, reverse=True)[keep_last:]:
        path.unlink()
