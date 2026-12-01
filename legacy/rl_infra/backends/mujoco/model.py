"""Load the configured shared MJCF; no viewer, policy rollout or legacy assets."""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from rl_infra.environment.robot.robot_asset import contained, sha256
from rl_infra.environment.motion.validation import require


GHOST_PREFIX = 'ghost_'
GHOST_RGBA = [0.25, 0.60, 1.00, 0.35]

# MuJoCo 接触求解能接受的最大积分步长。训练 dt 是 Isaac Lab 的物理步长（0.004 s），不是 MuJoCo
# 的步长：地面 solref 时间常数 0.02 s 下，4 ms 只有 5 个采样点，接触冲量欠采样会让脚底打滑
# 并把误差随舞蹈时长放大到失稳（实测同一策略在 dance1_22_13 上 8.2 s 摔倒）。配置请求更细的
# 步长仍然生效；这里只阻止用更粗的步长跑接触。
MUJOCO_MAX_PHYSICS_TIMESTEP = 0.002


def resolve_physics_timestep(requested):
    """取配置步长与 MuJoCo 接触上限中较小者，返回值即实际使用的积分步长。"""
    value = float(requested)
    require(math.isfinite(value) and value > 0, 'mujoco.timestep', 'expected positive finite timestep')
    return min(value, MUJOCO_MAX_PHYSICS_TIMESTEP)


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


def _display_only(spec):
    """Strip actuators and keyframes: the copy must not add motors (the policy robot's
    interface is one actuator per joint) and must not disturb the keyframe layout."""
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for key in list(spec.keys):
        spec.delete(key)
    return spec


def _robot_only_source(entrypoint, base_body_name):
    """XML text of one file with every worldbody child that is not the robot removed.

    Single-file models keep the robot, the floor and the lights in one worldbody. An attached
    plane would land in the world body and stay colliding (only `ghost_*` bodies are disabled),
    so the display copy is rebuilt from a pruned source instead.
    """
    root = ET.parse(entrypoint).getroot()
    worldbody = root.find('worldbody')
    require(worldbody is not None, 'mujoco.ghost', f'{entrypoint} has no worldbody')
    for child in list(worldbody):
        if child.tag == 'body' and child.get('name') == base_body_name:
            continue
        worldbody.remove(child)
    return ET.tostring(root, encoding='unicode')


def _reference_ghost_spec(entrypoint, base_body_name):
    """Source spec for the display-only copy of the robot carried by a scene or model file."""
    import mujoco
    root = ET.parse(entrypoint).getroot()
    for node in root.iter('include'):
        candidate = contained(Path(entrypoint).parent, node.get('file'))
        if ET.parse(candidate).getroot().find(f".//body[@name='{base_body_name}']") is None:
            continue
        return _display_only(mujoco.MjSpec.from_file(str(candidate)))
    if root.find(f"./worldbody/body[@name='{base_body_name}']") is not None:
        # One-file model: no include to lift, so prune a copy of this file (its geometry is
        # primitive-only, so no relative mesh path has to be resolved).
        return _display_only(mujoco.MjSpec.from_string(_robot_only_source(entrypoint, base_body_name)))
    require(False, 'mujoco.ghost',
            f'scene {entrypoint} does not include a robot with base body {base_body_name!r}')


def load_model(path, timestep, reference_ghost=False, *, keypoint_positions=None):
    import mujoco
    import numpy as np

    manifest = inspect_model(path)
    timestep = resolve_physics_timestep(timestep)
    entry = contained(Path(path).parent, manifest['entrypoint'])
    if reference_ghost:
        spec = mujoco.MjSpec.from_file(str(entry))
        # Attach at the world origin: the ghost keeps its own free joint, so it is posed in the
        # same world coordinates as the policy robot and needs no frame bookkeeping.
        anchor = spec.worldbody.add_site(name=GHOST_PREFIX + 'anchor')
        spec.attach(_reference_ghost_spec(entry, manifest['base_body_name']),
                    prefix=GHOST_PREFIX, site=anchor)
        model = spec.compile()
    else:
        model = mujoco.MjModel.from_xml_path(str(entry))
    model.opt.timestep = timestep
    names = manifest['joint_names']
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    require(all(i >= 0 for i in ids), 'mujoco.joints', 'missing named joint')
    expected = (36, 38) if reference_ghost else (18, 19)
    require(len(set(ids)) == 12 and model.nv == expected[0] and model.nq == expected[1],
            'mujoco.interface', 'expected floating-base Go2 with 12 joints'
            + (' plus a non-colliding reference ghost' if reference_ghost else ''))
    require(all(model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE for i in ids), 'mujoco.joints', 'expected hinge joints')
    if manifest['robot_interface_id'] == 'go2-12dof-v1':
        from rl_infra.environment.robot.kinematics import check_go2_joint, quaternion_matrix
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
    if keypoint_positions is not None:
        require(set(keypoint_positions)==set(mapping['keybody_names']), 'mujoco.keypoints','keypoint set mismatch')
        points=[keypoint_positions[name] for name in mapping['keybody_names']]
        require(np.asarray(points).shape==(len(body_ids),3) and np.isfinite(points).all(),
                'mujoco.keypoints','expected finite local three-vectors')
        mapping['keybody_local_positions']=[list(p) for p in points]
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    require(np.isfinite(data.qpos).all(), 'mujoco.state', 'non-finite initial state')
    if reference_ghost:
        mapping['ghost'] = _build_reference_ghost(model, names, manifest['base_body_name'])
    return model, data, mapping


def _build_reference_ghost(model, names, base_body_name):
    """Addresses of the display-only reference copy: no contacts, flat transparent colour."""
    import mujoco
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, GHOST_PREFIX + base_body_name)
    require(body >= 0, 'mujoco.ghost', 'reference ghost body missing')
    joint = int(model.body_jntadr[body])
    require(joint >= 0 and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE,
            'mujoco.ghost', 'reference ghost needs a free base joint')
    bodies = {i for i in range(model.nbody)
              if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith(GHOST_PREFIX)}
    geoms = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in bodies]
    require(bool(geoms), 'mujoco.ghost', 'reference ghost carries no geometry')
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, GHOST_PREFIX + n) for n in names]
    require(all(i >= 0 for i in joint_ids), 'mujoco.ghost', 'reference ghost joints missing')
    # Display only: it must not touch the policy robot, the floor or the contact solve.
    model.geom_contype[geoms] = 0
    model.geom_conaffinity[geoms] = 0
    model.geom_matid[geoms] = -1
    model.geom_rgba[geoms] = GHOST_RGBA
    return {'qpos_base': int(model.jnt_qposadr[joint]), 'qvel_base': int(model.jnt_dofadr[joint]),
            'joint_names': list(names),
            'qpos_indices': [int(model.jnt_qposadr[i]) for i in joint_ids],
            'qvel_indices': [int(model.jnt_dofadr[i]) for i in joint_ids]}


def apply_reference_ghost(model, data, ghost, joint_positions, base_position, base_quaternion, *, joint_names):
    """Pose the ghost at the reference for this instant; it is never simulated.

    The ghost has no actuators and no contacts, so this only overwrites its state and
    refreshes the kinematics used for rendering. Both robots are then drawn in one scene at
    the same simulation time, which is what makes the comparison time-aligned.
    """
    import mujoco
    import numpy as np
    names = list(joint_names)
    require(len(names) == len(set(names)) and set(names) == set(ghost['joint_names']),
            'mujoco.ghost', 'reference joint names must match the ghost joints exactly')
    positions = np.asarray(joint_positions, dtype=np.float64)
    require(positions.shape == (len(names),) and np.isfinite(positions).all(),
            'mujoco.ghost', 'invalid reference joint positions')
    columns = {name: i for i, name in enumerate(names)}
    quat = np.asarray(base_quaternion, dtype=np.float64)
    require(np.isfinite(quat).all() and np.linalg.norm(quat) > 1e-12,
            'mujoco.ghost', 'invalid base quaternion')
    quat = quat / np.linalg.norm(quat)
    start = ghost['qpos_base']
    data.qpos[start:start + 3] = np.asarray(base_position, dtype=np.float64)
    data.qpos[start + 3:start + 7] = quat
    data.qpos[ghost['qpos_indices']] = positions[[columns[name] for name in ghost['joint_names']]]
    data.qvel[ghost['qvel_base']:ghost['qvel_base'] + 6] = 0.0
    data.qvel[ghost['qvel_indices']] = 0.0
    mujoco.mj_forward(model, data)


def load_configured(experiment):
    path = experiment.paths()['sim.robot.models.mujoco.asset_manifest']
    require(path is not None, 'sim.robot.models.mujoco.asset_manifest', 'not selected')
    manifest = inspect_model(path)
    require(manifest['robot_interface_id'] == experiment.config.robot.interface_id,
            'mujoco.interface', 'robot configuration mismatch')
    return load_model(path, experiment.config.sim.robot.models.mujoco.timestep)
