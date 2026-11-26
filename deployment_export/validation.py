"""Delegate package qualification to the runtime's authoritative contract/verifier."""
import json
from pathlib import Path
import subprocess
import tempfile
import shutil


def validate_package(package, contract_dir, verifier):
    package = Path(package).resolve()
    contract_dir = Path(contract_dir).resolve()
    contract = json.loads((contract_dir/'contract.json').read_text())
    if contract['contract_id'] != 'go2.action-package' or contract['version'] != '1.0.0':
        raise ValueError('Expected runtime action-package contract 1.0.0')
    motion = json.loads((package/'motion.json').read_text())
    identity = motion['identity']
    task_type = json.loads((package/'runtime.json').read_text())['policy_type']
    task = contract['supported_task_types'][task_type]
    target = contract['target_runtime']
    # The native loader requires ROOT/ID/VERSION. Staging also checks exact bytes
    # independently of the caller's chosen output directory layout.
    with tempfile.TemporaryDirectory(prefix='action-package-check-') as directory:
        destination = Path(directory)/identity['action_id']/identity['action_version']
        shutil.copytree(package, destination)
        command = [str(Path(verifier).resolve()), directory, identity['action_id'], identity['action_version'],
                   '--contract-dir='+str(contract_dir), '--target-runtime='+target['id'],
                   '--contract-version='+contract['version']]
        command += ['--capability='+value for value in task['required_capabilities']]
        for parameter in motion['parameters']:
            option = '--int=' if parameter['type'] == 'integer' else '--param='
            command.append(option+parameter['name']+'='+str(parameter['default']))
        result = subprocess.run(command, text=True, capture_output=True, timeout=120)
    try:
        report = json.loads(result.stdout)
    except ValueError as error:
        raise ValueError('Runtime verifier did not return JSON: '+result.stderr) from error
    if result.returncode or report.get('status') != 'passed':
        raise ValueError('Runtime contract validation failed: '+json.dumps(report, ensure_ascii=False))
    return report
