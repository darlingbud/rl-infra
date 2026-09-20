"""Opt-in local GPU smoke: 16 environments, 32 steps, no PPO or server changes."""
import json
from pathlib import Path
import torch
from sim2real.config.runtime import compose_experiment
from sim2real.learning.preflight import preflight


def main():
    root = Path(__file__).resolve().parents[2]
    output = root/'outputs/acceptance/assistive_wrench'
    output.mkdir(parents=True,exist_ok=True)
    args = ['motion.bundle=assets/motions/zuoyou_kuabu_16_11','train.num_envs=16',
            'assistive_wrench.enabled=true','rsi.initial_failure=1.0','rsi.bin_length=25',
            'randomization.capability.enabled=false']
    initial = compose_experiment(root,args)
    terms = list(initial.config.observation.critic_terms)+[
        'assistive_force','assistive_torque','assistive_wrench_scale']
    experiment = compose_experiment(root,args+['observation.critic_terms=['+','.join(terms)+']'])
    motion,asset,*_ = preflight(experiment)
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True,device='cuda:0').app
    env = None
    try:
        from sim2real.backends.isaaclab.joint_env import JointReferenceEnv, environment_config
        config = environment_config(experiment.config,asset,
            Path(experiment.paths()['robot.asset_manifest']),motion,output/'asset_cache')
        env = JointReferenceEnv(config,experiment.config,motion,asset)
        env.reset()
        assistance = env.assistance
        assert assistance is not None
        torch.testing.assert_close(assistance.beta,torch.full_like(assistance.beta,.6))
        max_force = 0.
        for _ in range(32):
            obs,reward,failed,timeout,info = env.step(torch.zeros_like(env.raw))
            assert torch.isfinite(reward).all() and torch.isfinite(obs['critic']).all()
            assert torch.isfinite(assistance.force).all() and torch.isfinite(assistance.torque).all()
            torch.testing.assert_close(env.robot._external_force_b[:,assistance.base_id],assistance.force)
            torch.testing.assert_close(env.robot._external_force_b[:,env.dr.foot_ids],env.dr.pulses.force)
            max_force = max(max_force,float(assistance.force.norm(dim=-1).max()))
        # Deliberately test simultaneous nonzero foot pulse and zero assistance,
        # without advancing physics; followed by clearing before shutdown.
        env.dr.pulses.force.fill_(1.)
        assistance.force.zero_()
        assistance.com_torque.zero_()
        assistance.write()
        assert env.robot.has_external_wrench
        torch.testing.assert_close(env.robot._external_force_b[:,env.dr.foot_ids],env.dr.pulses.force)
        env.dr.pulses.force.zero_()
        assistance.write()
        assert max_force > 0
        result = {'status':'passed','environments':16,'control_steps':32,
                  'nominal_mass_kg':float(assistance.mass),
                  'nominal_base_inertia':assistance.inertia.cpu().tolist(),
                  'max_assistive_force_n':max_force,'critic_width':obs['critic'].shape[-1],
                  'combined_dr_wrench_verified':True}
        (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result))
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == '__main__':
    main()
