"""Read-only checks of the exact local Unitree MuJoCo launch assets."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from sim2real.collection.recorder import sha256


def audit(simulator):
    import mujoco
    from omegaconf import OmegaConf
    simulator = Path(simulator).resolve()
    project = simulator.parent.parent
    config_path = project/'config.yaml'
    config = OmegaConf.load(config_path)
    if config.use_joystick or config.enable_elastic_band:
        raise ValueError('Nominal collection requires simulator joystick and elastic band disabled')
    scene = Path(config.robot_scene)
    if not scene.is_absolute():
        scene = project.parent/'unitree_robots/go2'/scene
    scene = scene.resolve()
    model = mujoco.MjModel.from_xml_path(str(scene))
    if not np.allclose(model.opt.gravity, [0., 0., -9.81]):
        raise ValueError('Simulator scene does not use normal gravity')
    paths = {simulator, config_path}

    def includes(path):
        if path in paths:
            return
        paths.add(path)
        for node in ET.parse(path).getroot().iter('include'):
            includes((path.parent/node.attrib['file']).resolve())

    includes(scene)
    sources = [project/'src/main.cc', project/'src/unitree_sdk2_bridge.h', project/'src/param.h']
    paths.update(p for p in sources if p.is_file())
    return dict(scene=str(scene), simulator=str(simulator),
                file_hashes={str(p):sha256(p) for p in sorted(paths)},
                xml_gravity_m_s2=model.opt.gravity.tolist(), physics_dt=float(model.opt.timestep),
                sensor_names=[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i) for i in range(model.nsensor)],
                simulator_config=OmegaConf.to_container(config, resolve=True),
                mujoco_inspector_version=mujoco.__version__,
                evidence_scope='Exact launch binary/config/XML hashes; XML loaded independently. Not an attestation of GUI state. Do not interact with simulator noise/perturbation controls during acquisition.')


def validate(audit_data, simulator):
    if Path(simulator).resolve() != Path(audit_data['simulator']):
        raise ValueError('Simulator differs from prepared runtime')
    for name, expected in audit_data['file_hashes'].items():
        if sha256(name) != expected:
            raise ValueError('Simulator launch input changed: '+name)
