"""Load the configured shared MJCF; no viewer, policy rollout or legacy assets."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from sim2real.artifacts.robot_asset import contained, sha256
from sim2real.motions.validation import require


def inspect_model(path):
    path = Path(path)
    manifest = json.loads(path.read_text())
    require(manifest['format'] == 'mjcf', 'mujoco.format', 'expected mjcf')
    files = manifest['files']
    for relative, digest in files.items():
        expected = digest['sha256'] if isinstance(digest, dict) else digest
        require(sha256(contained(path.parent, relative)) == expected, 'mujoco.hash', relative)
    # Check dependency closure before invoking the simulator loader.
    visited = set()
    def visit(relative):
        require(relative in files, 'mujoco.dependencies', f'untracked XML: {relative}')
        if relative in visited:
            return
        visited.add(relative)
        xml = contained(path.parent, relative)
        root = ET.parse(xml).getroot()
        compiler = root.find('compiler')
        for node in root.iter():
            if 'file' not in node.attrib:
                continue
            directory = ''
            if compiler is not None and node.tag in ('mesh', 'texture'):
                directory = compiler.get('meshdir' if node.tag == 'mesh' else 'texturedir', '')
            dependency = contained(path.parent, str(Path(relative).parent / directory / node.get('file')))
            name = dependency.relative_to(path.parent.resolve()).as_posix()
            require(name in files, 'mujoco.dependencies', f'untracked dependency: {name}')
            if node.tag == 'include':
                visit(name)
    visit(manifest['entrypoint'])
    return manifest


def load_model(path, timestep):
    import mujoco
    import numpy as np

    manifest = inspect_model(path)
    require(np.isfinite(timestep) and timestep > 0, 'mujoco.timestep', 'expected positive timestep')
    model = mujoco.MjModel.from_xml_path(str(contained(Path(path).parent, manifest['entrypoint'])))
    model.opt.timestep = timestep
    names = manifest['joint_names']
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    require(all(i >= 0 for i in ids), 'mujoco.joints', 'missing named joint')
    require(len(set(ids)) == 12 and model.nv == 18 and model.nq == 19,
            'mujoco.interface', 'expected floating-base Go2 with 12 joints')
    require(all(model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE for i in ids), 'mujoco.joints', 'expected hinge joints')
    if manifest['robot_interface_id'] == 'go2-12dof-v1':
        from sim2real.artifacts.kinematics import check_go2_joint, quaternion_matrix
        for name, joint_id in zip(names, ids):
            require(np.allclose(model.jnt_pos[joint_id],0,atol=1e-7,rtol=0)
                    and abs(model.qpos0[model.jnt_qposadr[joint_id]]) < 1e-7,
                    'robot.interface', f'{name}: joint anchor/reference offset mismatch')
            body = model.jnt_bodyid[joint_id]
            check_go2_joint(name, mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,model.body_parentid[body]),
                           mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,body),
                           model.jnt_axis[joint_id],quaternion_matrix(model.body_quat[body]))
    actuator_ids = []
    for joint_id in ids:
        matches = [i for i in range(model.nu)
                   if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
                   and model.actuator_trnid[i, 0] == joint_id]
        require(len(matches) == 1, 'mujoco.actuators', 'expected one actuator per joint')
        actuator_ids.append(matches[0])
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, manifest['base_body_name'])
    require(base >= 0, 'mujoco.base', 'missing base')
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, p['body_name']) for p in manifest['contacts']]
    require(all(i >= 0 for i in body_ids), 'mujoco.keybodies', 'missing contact parent body')
    # Foot frames are contact offsets on calf bodies; orientation follows the calf.
    mapping = {'joint_names': names, 'joint_ids': ids, 'actuator_ids': actuator_ids,
               'qpos_indices': model.jnt_qposadr[ids].tolist(), 'qvel_indices': model.jnt_dofadr[ids].tolist(),
               'base_body_id': base, 'keybody_names': [p['name'] for p in manifest['contacts']],
               'keybody_parent_ids': body_ids,
               'keybody_local_positions': [p['local_position_m'] for p in manifest['contacts']]}
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    require(np.isfinite(data.qpos).all(), 'mujoco.state', 'non-finite initial state')
    return model, data, mapping


def load_configured(experiment):
    path = experiment.paths()['robot.models.mujoco.asset_manifest']
    require(path is not None, 'robot.models.mujoco.asset_manifest', 'not selected')
    manifest = inspect_model(path)
    require(manifest['robot_interface_id'] == experiment.config.robot.interface_id,
            'mujoco.interface', 'robot configuration mismatch')
    return load_model(path, experiment.config.robot.models.mujoco.timestep)
