"""Run manually with Isaac Lab Python on a GPU, outside active training dirs.

python tests/integration/dr_smoke.py --project-root /path/to/refactor --output /tmp/dr-check
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root',required=True)
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    from rl_infra.config.runtime import compose_experiment
    from rl_infra.learning.preflight import preflight
    experiment = compose_experiment(args.project_root,[
        'experiment=keyframe_kuabu','motion.bundle=assets/motions/side_step_keyframe',
        'randomization=go2_sim2real','randomization.initial_state_level=1',
        'randomization.push_interval_s=[0.2,0.3]', 'train.num_envs=16'])
    motion,asset,_,_ = preflight(experiment)
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True,device='cuda:0').app
    env = None
    try:
        import torch
        from rl_infra.backends.isaaclab.joint_env import environment_config,JointReferenceEnv
        cfg = environment_config(experiment.config,asset,Path(experiment.paths()['robot.asset_manifest']),motion,output/'cache')
        env = JointReferenceEnv(cfg,experiment.config,motion,asset)
        obs,_ = env.reset()
        dr = env.dr
        assert dr is not None
        before = dr.view.get_masses().clone()
        com_before = dr.view.get_coms().clone()
        material_before = dr.view.get_material_properties().clone()
        env._reset_idx(torch.tensor([1,3],device=env.device))
        unchanged = torch.tensor([i for i in range(16) if i not in (1,3)])
        torch.testing.assert_close(dr.view.get_masses()[unchanged],before[unchanged])
        torch.testing.assert_close(dr.view.get_coms()[unchanged],com_before[unchanged])
        torch.testing.assert_close(dr.view.get_material_properties()[unchanged],material_before[unchanged])
        ratio = dr.view.get_masses()/dr.nominal['masses']
        assert bool(((ratio >= .89999) & (ratio <= 1.10001)).all())
        assert bool((ratio-1.).abs().max() > .01)
        actuator = env.robot.actuators['joints']
        strength = actuator.effort_limit/dr.gains['joints']['effort_limit']
        assert bool(((strength >= .84999) & (strength <= 1.15001)).all())
        assert bool((strength-1.).abs().max() > .01)
        if experiment.config.robot.actuator_kind == 'unitree_go2':
            assert type(actuator).__name__ == 'Go2Actuator'
            envelope_scale = actuator._effort_y1/dr.envelopes['joints']['_effort_y1']
            torch.testing.assert_close(envelope_scale,strength)
            torch.testing.assert_close(actuator._effort_y2/dr.envelopes['joints']['_effort_y2'],strength)
            assert cfg.robot_cfg.spawn.articulation_props.enabled_self_collisions
            assert cfg.robot_cfg.soft_joint_pos_limit_factor == .9
        with torch.inference_mode():
            for i in range(180):
                obs,reward,failed,timeout,extra = env.step(torch.zeros(16,12,device=env.device))
                assert torch.isfinite(reward).all()
                assert all(torch.isfinite(value).all() for value in obs.values())
                if i == 90:
                    env._reset_idx(torch.tensor([2,5],device=env.device))
        metrics = env.metrics.drain()
        assert metrics.get('DR/push_count',0) > 0
        report = {'status':'passed','steps':180,'num_envs':16,
                  'mass_scale_min':ratio.min().item(),'mass_scale_max':ratio.max().item(),
                  'motor_scale_min':strength.min().item(),'motor_scale_max':strength.max().item(),
                  'actuator':type(actuator).__name__,
                  'metrics':{k:v for k,v in metrics.items() if k.startswith('DR/')}}
        (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report))
    except Exception as exc:
        (output/'error.json').write_text(json.dumps({'error':str(exc)})+'\n')
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == '__main__':
    main()
