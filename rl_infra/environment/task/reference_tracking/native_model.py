"""Native Go2 MJCF, with explicit MuJoCo control and contact configuration.

Keep source inertials, kinematics, visual assets, collision geometry and contact
parameters. Add massless contact frames for differentiable FK and replace torque
motors with the configured position PD drives used by the Warp collector.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco

from rl_infra.backends.mujoco.model import inspect_model
from rl_infra.environment.robot.robot_asset import contained


def build_native_model(manifest_path, output, *, robot, sim):
    manifest_path, output = Path(manifest_path), Path(output)
    asset = inspect_model(manifest_path)
    entry = contained(manifest_path.parent, asset['entrypoint'])
    spec = mujoco.MjSpec.from_file(str(entry))
    # Flatten includes without losing their native visual assets. The checked
    # Go2 package stores all mesh dependencies beside the selected scene.
    spec.meshdir = str((entry.parent / spec.meshdir).resolve())
    if spec.texturedir:
        spec.texturedir = str((entry.parent / spec.texturedir).resolve())
    for contact in asset['contacts']:
        if spec.body(contact['name']) is not None:
            raise ValueError('Duplicate native contact frame: '+contact['name'])
        parent = spec.body(contact['body_name'])
        if parent is None:
            raise ValueError('Missing native contact body: '+contact['body_name'])
        point=robot.keypoint_positions[contact['name']]
        parent.add_body(name=contact['name'], pos=point)
    root = ET.fromstring(spec.to_xml())
    option = root.find('option')
    if option is None:
        option = ET.SubElement(root, 'option')
    option.attrib.update(timestep=str(sim.physics_dt), integrator=sim.integrator,
                         impratio=str(sim.impratio),
                         cone=sim.cone, iterations=str(sim.solver_iterations),
                         ls_iterations=str(sim.solver_ls_iterations))
    flag = option.find('flag')
    if flag is None:
        flag = ET.SubElement(option, 'flag')
    flag.set('multiccd', 'enable' if sim.multiccd else 'disable')
    flag.set('nativeccd', 'enable' if sim.nativeccd else 'disable')
    for tag in ('actuator','keyframe'):
        node = root.find(tag)
        if node is not None:
            root.remove(node)
    actuators = ET.SubElement(root, 'actuator')
    from rl_infra.environment.robot.control import effective_reference_profile
    cfg = effective_reference_profile(robot)
    for i, name in enumerate(robot.joint_names):
        joint = root.find(f'.//joint[@name="{name}"]')
        if joint is None:
            raise ValueError('Missing native joint: '+name)
        joint.attrib.update(armature=str(sim.robot.armature[i]), damping='0', frictionloss=str(sim.robot.frictionloss[i]))
        ET.SubElement(actuators, 'general', name=name+'_drive', joint=name,
            gaintype='fixed', gainprm=str(cfg['kp'][i]), biastype='affine',
            biasprm=f"0 {-cfg['kp'][i]} {-cfg['kd'][i]}", ctrllimited='false',
            forcelimited='true', forcerange=f"{-cfg['effort'][i]} {cfg['effort'][i]}")
    # Native visual geoms remain noncolliding. For the explicitly disabled
    # self-collision variant only, preserve robot-vs-floor contact masks.
    if getattr(sim, "randomize_materials", False):
        # Higher priority makes MuJoCo use the robot shape's mapped sliding
        # coefficient rather than combining it with the world-floor default.
        from rl_infra.learning.dr.material import (
            MUJOCO_DEFAULT_SLIDING_FRICTION,
            MUJOCO_RANDOMIZED_ROBOT_PRIORITY,
            MUJOCO_WORLD_PRIORITY,
        )
        for geom in root.findall(".//body//geom"):
            if geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0":
                geom.set("priority", str(MUJOCO_RANDOMIZED_ROBOT_PRIORITY))
        floor = root.find('.//worldbody/geom[@name="floor"]')
        if floor is not None:
            floor.set("priority", str(MUJOCO_WORLD_PRIORITY))
            floor.set(
                "friction",
                f"{MUJOCO_DEFAULT_SLIDING_FRICTION} 0.005 0.0001",
            )
    if not sim.self_collisions:
        for geom in root.findall('.//body//geom'):
            if geom.get('contype','1') == '0' and geom.get('conaffinity','1') == '0':
                continue
            geom.attrib.update(contype='1', conaffinity='0')
        floor = root.find('.//worldbody/geom[@name="floor"]')
        if floor is not None:
            floor.attrib.update(contype='0', conaffinity='1')
    ET.indent(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(ET.tostring(root, encoding='unicode'))
    model = mujoco.MjModel.from_xml_path(str(output))
    if (model.nq, model.nv, model.nu) != (19,18,12):
        raise ValueError('Unexpected native Go2 dimensions')
    from rl_infra.backends.mujoco.joint_mapping import JointMapping
    JointMapping.from_model(model, robot.joint_names)
    return model
