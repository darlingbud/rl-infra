"""Explicit short GPU diagnostic: compare loaded nominal physics to the URDF.

Run with env_isaaclab, PYTHONPATH=.. No training, transport or robot commands.
"""
import argparse
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from rl_infra.config.runtime import compose_experiment
    from rl_infra.learning.preflight import preflight
    from rl_infra.environment.robot.robot_asset import contained
    root = Path(__file__).resolve().parents[2]
    experiment = compose_experiment(root,['motion.bundle=assets/motions/kaihe0915',
        'train.num_envs=1','randomization.enabled=false','rsi.start_mode=first',
        'logging.tensorboard.enabled=false','logging.jsonl.enabled=false','logging.console.enabled=false'])
    c = experiment.config
    motion,asset,_,_ = preflight(experiment)
    asset_path = Path(experiment.paths()['robot.asset_manifest'])
    urdf = ET.parse(contained(asset_path.parent,asset['entrypoint'])).getroot()
    source = {link.get('name'):float(link.find('inertial/mass').get('value'))
              if link.find('inertial/mass') is not None else 0. for link in urdf.findall('link')}
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True,device=c.machine.device).app
    env = None
    try:
        from rl_infra.backends.isaaclab.joint_env import JointReferenceEnv,environment_config
        with tempfile.TemporaryDirectory(prefix='rl-infra-physics-audit-') as folder:
            cfg = environment_config(c,asset,asset_path,motion,Path(folder)/'asset_cache')
            env = JointReferenceEnv(cfg,c,motion,asset)
            env.reset()
            masses = env.dr.nominal['masses'][0].tolist()
            inertias = env.dr.nominal['inertias'][0].tolist()
            rows = [dict(name=name,source_mass_kg=source[name],loaded_mass_kg=mass,
                         mass_delta_kg=mass-source[name],loaded_inertia=inertia)
                    for name,mass,inertia in zip(env.robot.body_names,masses,inertias)]
            report = dict(source_total_mass_kg=sum(source.values()),loaded_total_mass_kg=sum(masses),
                          bodies=rows,body_count=len(rows),shape_count=env.robot.root_physx_view.max_shapes)
            report['merge_fixed_joints'] = c.robot.models.isaaclab.merge_fixed_joints
            report['mass_delta_kg'] = sum(masses)-sum(source.values())
            report['missing_feet'] = sorted(set(c.robot.keybody_names)-set(env.robot.body_names))
            report['minimum_inertia_eigenvalue'] = float(np.linalg.eigvalsh(np.asarray(inertias).reshape(-1,3,3)).min())
            actual = env.robot.data.body_link_pos_w[0,env.foot_ids].detach().cpu().numpy()
            expected = motion.arrays['body_pos_w'][0,env.reference_foot_ids]
            report['foot_fk_max_error_m'] = float(np.linalg.norm(actual-expected,axis=-1).max())
            report['checks_passed'] = (abs(report['mass_delta_kg']) < 1e-4 and not report['missing_feet']
                                      and np.isfinite(inertias).all() and report['minimum_inertia_eigenvalue'] > 0
                                      and report['foot_fk_max_error_m'] < c.robot.reference_position_tolerance_m)
            report['checks_passed'] = bool(report['checks_passed'])
            args.output.parent.mkdir(parents=True,exist_ok=True)
            with args.output.open('x') as stream:
                json.dump(report,stream,indent=2,allow_nan=False)
            if not report['checks_passed']:
                raise ValueError(f'Loaded physics audit failed: {args.output}')
            env.close()
            env = None
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == '__main__':
    main()
