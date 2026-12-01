"""Resource and experiment identity checks, independent of the physics SDK."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from omegaconf import OmegaConf

from rl_infra.config.experiment import ComposedExperiment, ConfigurationError, check, project_path
from .validate import resolved_contract, minimum_motion_frames


SHARED_GROUPS = ('robot', 'sim', 'motion', 'task', 'tracking', 'termination', 'initialization', 'randomization', 'observation', 'action', 'reward', 'network', 'normalization')


def shared_configuration(c):
    return {key: OmegaConf.to_container(c[key], resolve=True) for key in SHARED_GROUPS}


def shared_digest(c):
    payload = json.dumps(shared_configuration(c), sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def compare_shared(left, right):
    """Return exact changed shared fields; never silently filter task differences."""
    differences = []
    def visit(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(a.keys() | b.keys()):
                visit(a.get(key), b.get(key), f'{path}.{key}' if path else key)
        elif a != b:
            differences.append({'field': path, 'left': a, 'right': b})
    visit(shared_configuration(left), shared_configuration(right), '')
    return differences


class TrackingComposedExperiment(ComposedExperiment):
    def paths(self):
        keys = ('sim.robot.urdf', 'sim.robot.mjcf_manifest', 'motion.manifest', 'train.checkpoint', 'machine.runs_dir',
                'machine.imports_dir', 'machine.releases_dir', 'machine.rsl_rl_dir')
        result = {}
        for key in keys:
            value = OmegaConf.select(self.config, key)
            check(value is None or bool(value.strip()), key, 'empty path is not allowed')
            result[key] = None if value is None else str(project_path(self.root, value))
        return result

    def resources(self, strict=False):
        c, paths, issues = self.config, self.paths(), []
        model_key = 'sim.robot.mjcf_manifest' if c.sim.robot.mjcf_manifest is not None else 'sim.robot.urdf'
        for key in (model_key, 'motion.manifest'):
            if paths[key] is None:
                issues.append(key+': not selected')
            elif not Path(paths[key]).is_file():
                issues.append(key+': missing '+paths[key])
        if not issues:
            try:
                if c.sim.robot.mjcf_manifest is not None:
                    from rl_infra.backends.mujoco.model import inspect_model
                    asset = inspect_model(paths['sim.robot.mjcf_manifest'])
                    check(asset['robot_interface_id'] == 'go2-12dof-v1', 'sim.robot.mjcf_manifest', 'wrong robot interface')
                    check(list(asset['joint_names']) == list(c.robot.joint_names), 'robot.joint_names', 'MJCF interface order mismatch')
                    check([asset['base_body_name']] + [x['name'] for x in asset['contacts']] == list(c.robot.tracked_bodies),
                          'robot.tracked_bodies', 'MJCF contact-frame mapping mismatch')
                else:
                    robot = ET.parse(paths['sim.robot.urdf']).getroot()
                    joint_list = [j.get('name') for j in robot.findall('joint') if j.get('type') != 'fixed']
                    check(len(joint_list) == len(set(joint_list)), 'robot.joint_names', 'URDF duplicate joint names')
                    links = [b.get('name') for b in robot.findall('link')]
                    check(len(links) == len(set(links)), 'robot.tracked_bodies', 'URDF duplicate link names')
                    joints = set(joint_list)
                    check(set(c.robot.joint_names) == joints, 'robot.joint_names', 'URDF joint set mismatch')
                    check(set(c.robot.tracked_bodies) <= {b.get('name') for b in robot.findall('link')}, 'robot.tracked_bodies', 'URDF missing tracked links')
                    for mesh in (robot.findall('.//mesh') if c.robot.name == 'g1_29dof_reference' else []):
                        name = mesh.get('filename')
                        check(bool(name) and (Path(paths['sim.robot.urdf']).parent/name).is_file(), 'robot.mesh', f'missing mesh {name}')
                if c.motion.format == 'board_npz':
                    from rl_infra.environment.motion.reference_board import read_board_manifest
                    read_board_manifest(paths['motion.manifest'], joint_names=c.robot.joint_names, minimum_frames=minimum_motion_frames(c))
                else:
                    from rl_infra.environment.motion.reference_hdf5 import read_manifest
                    read_manifest(paths['motion.manifest'], joint_names=c.robot.joint_names,
                                  minimum_frames=minimum_motion_frames(c))
            except (ValueError, OSError, KeyError, TypeError, AttributeError, ET.ParseError) as exc:
                issues.append(str(exc))
        if strict and issues:
            raise ConfigurationError('; '.join(issues))
        return {'issues': issues, 'training_ready': False, 'resolved_contract': resolved_contract(c),
                'shared_configuration_sha256': shared_digest(c),
                'note': 'Resource metadata only: training validates reference arrays, pinned runtime and CUDA separately. '
                        'Physical verification is run-specific; preflight does not certify training quality.'}
