# Copyright (c) 2024-2026 Horizon Robotics. Apache-2.0.
# Adapted from HoloMotion f52dd81; see third_party/notices/supermimic/LICENSE.HoloMotion.

"""Build a reference robot MuJoCo model without changing the source robot asset."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

from .robot import G1_JOINT_NAMES, _kd, _kp, motor_of


def build_model(urdf, output, *, self_collisions, physics_dt, robot_name="g1_29dof_reference", actuation=None, armature=None, frictionloss=None):
    if robot_name != 'g1_29dof_reference':
        raise ValueError('Go2 MuJoCo training requires build_native_model and its MJCF configuration')
    if not math.isfinite(physics_dt) or physics_dt <= 0:
        raise ValueError('physics_dt must be positive and finite')
    from .robot import reference_robot
    profile = reference_robot(robot_name)
    if actuation is not None:
        profile.update({key:list(values) for key,values in actuation.items()})
    if armature is not None:
        profile['armature']=list(armature)
    if frictionloss is not None:
        profile['friction']=list(frictionloss)
    names = profile['joint_names']
    urdf, output = Path(urdf).resolve(), Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    robot = ET.parse(urdf).getroot()
    extension = robot.find("mujoco")
    if extension is not None:
        robot.remove(extension)
    extension = ET.SubElement(robot, "mujoco")
    ET.SubElement(
        extension,
        "compiler",
        balanceinertia="true",
        discardvisual="false",
        fusestatic="false",
        strippath="false",
    )
    for mesh in robot.findall(".//mesh"):
        name = mesh.get("filename")
        if not name or not (urdf.parent / name).is_file():
            raise ValueError(f'G1 asset has a missing mesh: {name!r} relative to {urdf.parent}')
        mesh.set("filename", str((urdf.parent / name).resolve()))
    compiled = mujoco.MjModel.from_xml_string(
        ET.tostring(robot, encoding="unicode")
    )
    intermediate = output.with_suffix(".compiled.xml")
    mujoco.mj_saveLastXML(str(intermediate), compiled)
    root = ET.parse(intermediate).getroot()
    pelvis = root.find(f'.//body[@name="{profile["root_body"]}"]')
    if pelvis is None:
        raise ValueError("URDF conversion did not retain the root link")
    ET.SubElement(pelvis, "freejoint", name="floating_base_joint")
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(
        timestep=str(physics_dt),
        integrator="implicitfast",
        cone="pyramidal",
        iterations="10",
        ls_iterations="10",
    )
    actuator = root.find("actuator")
    if actuator is not None:
        root.remove(actuator)
    actuator = ET.SubElement(root, "actuator")
    for i, name in enumerate(names):
        effort, armature = profile['effort'][i], profile['armature'][i]
        kp, kd = profile['kp'][i], profile['kd'][i]
        joint = root.find(f'.//joint[@name="{name}"]')
        if joint is None:
            raise ValueError(f"URDF conversion lost joint {name}")
        joint.attrib.update(
            armature=str(armature), damping="0", frictionloss=str(profile["friction"][i])
        )
        ET.SubElement(
            actuator,
            "general",
            name=name + "_drive",
            joint=name,
            gainprm=str(kp),
            biastype="affine",
            biasprm=f"0 {-kp} {-kd}",
            forcelimited="true",
            forcerange=f"{-effort} {effort}",
        )
    world = root.find("worldbody")
    # Explicit masks separate disabling the penalty from disabling collisions.
    for geom in root.findall(".//body//geom"):
        if (
            geom.get("contype", "1") == "0"
            and geom.get("conaffinity", "1") == "0"
        ):
            continue
        geom.attrib.update(friction="0.8 0.005 0.0001")
        if not self_collisions:
            geom.attrib.update(contype="1", conaffinity="0")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="0 0 0.1",
        friction="0.3 0.005 0.0001",
        contype="0" if not self_collisions else "1",
        conaffinity="1",
    )
    ET.indent(root)
    output.write_text(ET.tostring(root, encoding="unicode"))
    model = mujoco.MjModel.from_xml_path(str(output))
    if (model.nq, model.nv, model.nu) != (7+len(names), 6+len(names), len(names)):
        raise ValueError(
            f"Unexpected reference model dimensions: {model.nq}/{model.nv}/{model.nu}"
        )
    from rl_infra.backends.mujoco.joint_mapping import JointMapping
    JointMapping.from_model(model, names)
    return model
