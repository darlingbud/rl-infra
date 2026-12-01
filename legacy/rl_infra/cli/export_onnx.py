"""Convert a validated TorchScript export to ONNX without changing its directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    from rl_infra.environment.robot.robot_asset import contained
    manifest = json.loads((source/'export_manifest.json').read_text())
    if manifest['format'] != 'torchscript':
        raise ValueError('Expected a TorchScript export directory')
    for name, sha in manifest['files'].items():
        if digest(contained(source,name)) != sha:
            raise ValueError(f'Export hash mismatch: {name}')
    if args.output.exists():
        existing = json.loads((args.output/'export_manifest.json').read_text())
        if existing.get('source_manifest_sha256') != digest(source/'export_manifest.json'):
            raise ValueError('Existing ONNX export belongs to a different source; choose another output')
        for name, sha in existing['files'].items():
            if digest(contained(args.output,name)) != sha:
                raise ValueError(f'Existing ONNX hash mismatch: {name}')
        print(f'Already exported: {args.output}')
        return
    import torch
    import numpy as np
    import onnx
    import tempfile
    policy = torch.jit.load(str(source/'policy.pt'),map_location='cpu').eval()
    width = manifest['input']['shape'][1]
    with tempfile.TemporaryDirectory(prefix='sim2real-onnx-') as tmp:
        path = Path(tmp)/'policy.onnx'
        torch.onnx.export(policy,torch.zeros(1,width),str(path),opset_version=17,
            input_names=['observation_history'],output_names=['raw_action_mean'],
            dynamic_axes={'observation_history':{0:'batch'},'raw_action_mean':{0:'batch'}},dynamo=False)
        onnx.checker.check_model(onnx.load(str(path)))
        # Store deterministic TorchScript fixtures for ONNX Runtime verification
        # in m2kdr, where the actual sim2sim inference executes.
        rng = np.random.default_rng(42)
        obs = rng.normal(size=(32,width)).astype(np.float32); obs[0] = 0
        policy = torch.jit.load(str(source/'policy.pt'),map_location='cpu').eval()
        with torch.no_grad():
            actions = policy(torch.from_numpy(obs)).numpy()
        args.output.mkdir(parents=True,exist_ok=False)
        shutil.copy2(path,args.output/'policy.onnx')
        np.savez(args.output/'parity_samples.npz',observations=obs,actions=actions)
        for name in ('resolved_config.yaml','policy_interface.json'):
            shutil.copy2(source/name,args.output/name)
        result = dict(manifest)
        result.update(format='onnx',source_manifest_sha256=digest(source/'export_manifest.json'),
                      parity_max_abs_error=None,parity_status='verify with ONNX Runtime at playback startup')
        result['files'] = {p.name:digest(p) for p in args.output.iterdir() if p.is_file()}
        (args.output/'export_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'ONNX export: {args.output}')


if __name__ == '__main__':
    main()
