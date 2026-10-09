"""Validate an exported actor and reconstruct its saved environment configuration."""
import json
from pathlib import Path

from omegaconf import OmegaConf

from rl_infra.artifacts.robot_asset import contained
from rl_infra.config.runtime import ComposedExperiment, locate_project, validate
from rl_infra.config.schema import Experiment
from rl_infra.learning.preflight import preflight
from rl_infra.policy.export import sha256
from rl_infra.policy.tensor import validate_interface


def prepare_playback(model, project_root, num_envs=1, device='cuda:0', motion_name=None, start_mode='first', collection=False):
    root = locate_project(project_root)
    model = Path(model).expanduser().resolve()
    folder = model if model.is_dir() else model.parent
    if model.is_file() and model.name != 'policy.pt':
        raise ValueError('Pass an exported model directory or its policy.pt, not a training checkpoint')
    manifest = json.loads((folder/'export_manifest.json').read_text())
    if manifest.get('format') != 'torchscript':
        raise ValueError('Expected a TorchScript export')
    required = {'policy.pt','resolved_config.yaml','policy_interface.json'}
    if not required <= manifest['files'].keys():
        raise ValueError('Incomplete export manifest')
    for name, digest in manifest['files'].items():
        if sha256(contained(folder,name)) != digest:
            raise ValueError(f'Export hash mismatch: {name}')
    saved = json.loads((folder/'policy_interface.json').read_text())
    c = OmegaConf.merge(OmegaConf.structured(Experiment), OmegaConf.load(folder/'resolved_config.yaml'))
    c.train.num_envs = num_envs
    c.train.resume_mode, c.train.checkpoint = 'none', None
    c.machine.device = device
    # Playback snapshots/caches/results belong beside SDK and real outputs,
    # never in the training runs directory or a saved remote absolute path.
    c.machine.runs_dir = str(root/'outputs'/'isaaclab')
    c.rsi.start_mode = start_mode
    # Preserve the trained episode horizon: sparse future reference samples
    # clamp to that boundary. CLI duration controls how many episodes we show.
    # The master switch also disables pulses and observation noise; keep their
    # configured ranges intact rather than constructing a different contract.
    c.randomization.enabled = False
    c.randomization.capability.enabled = False
    c.assistive_wrench.enabled = False
    if collection:
        # Overlay only the shared nominal profile, never a current experiment.
        profile = OmegaConf.load(root/'configs/validation/collection/go2_nominal.yaml')
        c = OmegaConf.merge(c, profile)
    if motion_name is not None:
        if not motion_name or motion_name.startswith('.') or '/' in motion_name or '\\' in motion_name:
            raise ValueError('--motion must be a directory name under assets/motions')
        c.motion.bundle = f'assets/motions/{motion_name}'
    OmegaConf.resolve(c)
    validate(c)
    OmegaConf.set_readonly(c,True)
    experiment = ComposedExperiment(c,root, ['playback: saved config; noise off; '+start_mode+' frame start'], {})
    motion, asset, actual, _ = preflight(experiment)
    validate_interface(c,saved,motion.arrays['joint_names'].tolist())
    if actual['asset_manifest_sha256'] != saved['asset_manifest_sha256']:
        raise ValueError('Playback training asset differs from the exported policy asset')
    if motion_name is None and actual['motion_hashes'] != saved['motion_hashes']:
        raise ValueError('Default motion changed since training; select --motion explicitly for a new reference')
    return experiment, motion, asset, folder/'policy.pt', manifest
