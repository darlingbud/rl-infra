"""CPU conversion subprocess, run in a configured existing conversion environment."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--format', required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root))
    from omegaconf import OmegaConf
    from rl_infra.config.experiment import compose_experiment
    from rl_infra.environment.motion.validation import inspect_motion, require
    from rl_infra.environment.robot.robot_asset import check_motion_asset
    from rl_infra.environment.motion.prepare_npz import prepare_npz
    experiment = compose_experiment(args.root, ['experiment=ppo_go2_shared'])
    asset = args.root / experiment.config.sim.robot.models.isaaclab.asset_manifest
    bundle = args.work / 'bundle'
    if args.format == 'keyframe_studio_npz_v1':
        import numpy as np
        with np.load(args.work / 'source.npz', allow_pickle=False) as raw:
            contacts_mode = 'preserve' if 'contacts' in raw.files else 'unknown'
        prepare_npz(args.work / 'source.npz', asset, bundle, adapter='keyframe-studio', fps=50,
                    motion_id='gateway-input', revision=args.work.name, loop='none', contacts_mode=contacts_mode)
    motion = inspect_motion(bundle)
    require(motion.manifest['profile'] == 'training', 'profile', 'Training profile required')
    require(motion.manifest['loop']['mode'] == 'none', 'loop.mode', 'Only one-shot inputs are accepted')
    require(abs(float(motion.arrays['fps']) - 50) < 1e-8, 'fps', 'Expected 50 Hz')
    check_motion_asset(motion, asset)
    duration = len(motion.arrays['timestamps']) / 50
    config = compose_experiment(args.root, ['experiment=ppo_go2_shared', 'motion.bundle=' + str(bundle),
                                          'motion.loop_mode=manifest', 'task.terminate_at_motion_end=true',
                                          'task.episode_length_s=' + str(duration)]).config
    if (config.action.kind != 'reference_residual' or config.action.clip is not None
            or config.observation.normalization != 'running' or list(config.observation.history_offsets) != [0]
            or list(config.observation.actor_history_terms) or list(config.observation.future_reference_offsets)
            or config.motion.chain != 'none'):
        raise ValueError('Default template is outside the supported stateless action-package contract')
    resolved = OmegaConf.to_container(config, resolve=True)
    bundle_hash = hashlib.sha256((bundle / 'motion_manifest.json').read_bytes() + (bundle / 'motion.npz').read_bytes()).hexdigest()
    # Hash a portable reference, not the gateway's temporary absolute path.
    resolved['motion']['bundle'] = 'sha256:' + bundle_hash
    canonical = json.dumps(resolved, sort_keys=True, separators=(',', ':'), allow_nan=False)
    payload = {'template_version': '1', 'template_id': 'mimic_action_delivery_v1',
               'config_hash': hashlib.sha256(canonical.encode()).hexdigest(), 'resolved_config': resolved,
               'bundle_sha256': bundle_hash, 'motion_duration_s': (len(motion.arrays['timestamps'])-1)/50,
               'summary': {'robot': 'go2', 'num_envs': config.train.num_envs, 'iterations': config.train.iterations,
                           'seed': config.train.seed, 'playback_mode': 'once', 'validation_backend': 'mujoco_native'},
               'notices': ['单次轨迹，末尾重置；等待在线且 GPU 空闲的执行节点']}
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=args.root, capture_output=True, text=True, check=True)
    payload['code_revision'] = revision.stdout.strip()
    payload['source_config_hashes'] = experiment.source_hashes
    payload['robot_asset_sha256'] = hashlib.sha256(asset.read_bytes()).hexdigest()
    (args.work / 'preview.json').write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
