"""CPU-only deterministic actor export, including frozen training normalization."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil

from omegaconf import OmegaConf
import torch

from rl_infra.learning.algorithm.rsl import load_rsl, runner_config
from rl_infra.policy.contract import validate_interface


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_export_contract(config_path, interface_path):
    """Load the current strict run snapshot and verify its exported interface."""
    from rl_infra.config.schema import Experiment
    from rl_infra.config.experiment import validate
    config=OmegaConf.merge(OmegaConf.structured(Experiment),OmegaConf.load(config_path))
    validate(config)
    metadata=json.loads(Path(interface_path).read_text())
    validate_interface(config,metadata,metadata['joint_names'])
    return config,metadata


def build_policy(config, metadata, project_root):
    load_rsl(Path(project_root)/'third_party/rsl_rl')
    from rsl_rl.modules import ActorCritic
    validate_interface(config, metadata, metadata['joint_names'])
    observations = {group: torch.zeros(1, metadata['observations'][role]['dimension'])
                    for group, role in [('policy','actor'), ('critic','critic')]}
    settings = runner_config(config)['policy']
    settings.pop('class_name')
    with contextlib.redirect_stdout(io.StringIO()):
        policy = ActorCritic(observations, {'policy':['policy'], 'critic':['critic']},
                             len(metadata['joint_names']), **settings)
    return policy.cpu().eval()


def export_checkpoint(checkpoint, output, project_root):
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Export directory already exists: {output}')
    for candidate in (checkpoint.parent/'resolved_config.yaml',checkpoint.parent.parent/'resolved_config.yaml'):
        if candidate.is_file() and OmegaConf.select(OmegaConf.load(candidate),'runtime') == 'tracking_shared':
            saved = OmegaConf.load(candidate)
            if OmegaConf.select(saved, 'robot.name') == 'go2_12dof_reference':
                raise ValueError(
                    'Legacy Go2 tracking_shared checkpoints use an incompatible two-input '
                    'history/goal policy; they cannot be exported through the go2_shared '
                    'single-input exporter. Start a new go2_shared run with an explicit '
                    'observation configuration.'
                )
            raise ValueError(
                'The isolated G1 tracking_shared source policy uses a two-input history/goal '
                'interface and is not supported by the Go2 single-input exporter.'
            )
    config_path, interface_path = checkpoint.parent/'resolved_config.yaml', checkpoint.parent/'policy_interface.json'
    # Schema defaults only (e.g. zero future frames), never current experiment YAML.
    config, metadata = load_export_contract(config_path, interface_path)
    checkpoint_hash = sha256(checkpoint)
    # Only tensor/basic Python data are needed; do not unpickle arbitrary classes.
    data = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if sha256(checkpoint) != checkpoint_hash:
        raise ValueError('Checkpoint changed while reading; retry after save completes')
    info = data.get('infos') or {}
    if info.get('completed_iterations') != data['iter']+1 or not info.get('contract_sha256'):
        raise ValueError('Missing/inconsistent new-project checkpoint metadata')
    policy = build_policy(config, metadata, project_root)
    policy.load_state_dict(data['model_state_dict'], strict=True)
    if not all(bool(torch.isfinite(value).all()) for value in policy.state_dict().values()):
        raise ValueError('Non-finite checkpoint parameters/normalization')
    inference = torch.nn.Sequential(policy.actor_obs_normalizer, policy.actor).eval()
    scripted = torch.jit.script(inference)
    width = metadata['observations']['actor']['dimension']
    # Check raw actor output parity at several batch sizes, before and after serialization.
    generator = torch.Generator().manual_seed(42)
    samples = [torch.zeros(1,width)] + [torch.randn(n,width,generator=generator) for n in (1,7,32)]
    max_error = 0.0
    buffer = io.BytesIO()
    torch.jit.save(scripted, buffer)
    reloaded = torch.jit.load(io.BytesIO(buffer.getvalue()),map_location='cpu').eval()
    with torch.inference_mode():
        for obs in samples:
            expected = policy.act_inference({'policy':obs})
            actual = reloaded(obs)
            if not bool(torch.isfinite(actual).all()):
                raise ValueError('Non-finite exported inference')
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            max_error = max(max_error, float((actual-expected).abs().max()))
    output.mkdir(parents=True, exist_ok=False)
    (output/'policy.pt').write_bytes(buffer.getvalue())
    shutil.copy2(checkpoint, output/checkpoint.name)
    if sha256(output/checkpoint.name) != checkpoint_hash:
        raise ValueError('Checkpoint changed during export copy; export is incomplete')
    # Export a self-consistent current contract while keeping source hashes in
    # the manifest.  The downloaded run snapshot itself remains untouched.
    OmegaConf.save(config, output/config_path.name)
    (output/interface_path.name).write_text(json.dumps(metadata,indent=2)+'\n')
    manifest = {'schema_version':'1.0', 'format':'torchscript', 'purpose':'offline_validation',
                'checkpoint':checkpoint.name, 'checkpoint_sha256':checkpoint_hash,
                'completed_iterations':info['completed_iterations'], 'contract_sha256':info['contract_sha256'],
                'input':{'name':'observation_history', 'shape':['batch',width], 'dtype':'float32',
                         'normalization':'included; do not normalize again', 'history':'assembled externally per policy_interface.json'},
                'output':{'name':'raw_action_mean', 'shape':['batch',len(metadata['joint_names'])],
                          'stochastic':False, 'action_postprocessing':'external; see policy_interface.json'},
                'parity_max_abs_error':max_error, 'files':{},
                'source_resolved_config_sha256':sha256(config_path),
                'source_policy_interface_sha256':sha256(interface_path)}
    manifest['files'] = {p.name:sha256(p) for p in output.iterdir() if p.is_file()}
    (output/'export_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
