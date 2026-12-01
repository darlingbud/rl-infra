"""Compare a trusted local G1 checkpoint with bounded real MuJoCo Warp rollouts."""
import argparse
from pathlib import Path
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--robot-urdf',required=True,help='Explicit asset; content must match checkpoint')
    parser.add_argument('--output',required=True,help='New diagnostic directory')
    args = parser.parse_args(argv)
    import torch
    from omegaconf import OmegaConf
    from rl_infra.learning.runtime.tracking.runner import check_runtime,atomic_json
    from rl_infra.learning.runtime.tracking.checkpoints import file_digest
    from rl_infra.learning.runtime.tracking.factory import load_task,make_learner
    from rl_infra.backends.mujoco_warp.tracking import WarpTrackingBackend
    from rl_infra.validation.evaluation.reference_tracking.paired import paired_rollout
    checkpoint = Path(args.checkpoint).resolve()
    bundle = torch.load(checkpoint,map_location='cpu',weights_only=False)
    if bundle.get('format') != 'tracking_learning_state_v1' or bundle.get('algorithm') != 'supermimic':
        raise ValueError('Expected trusted G1 SuperMimic checkpoint')
    c = OmegaConf.create(bundle['resolved_config'])
    root = Path(__file__).resolve().parents[2]
    contract = bundle['contract']
    changes = [name for name,sha in contract['source_sha256'].items() if file_digest(root/name) != sha]
    if changes:
        raise ValueError('Checkpoint source differs; diagnostic refuses silent model-semantic changes: '+str(changes))
    original_urdf = str((root/c.sim.robot.urdf).resolve())
    urdf = Path(args.robot_urdf).resolve()
    if file_digest(urdf) != contract['input_sha256'][original_urdf]:
        raise ValueError('Explicit URDF content does not match checkpoint')
    for name,sha in contract['input_sha256'].items():
        if name != original_urdf and file_digest(Path(name)) != sha:
            raise ValueError('Checkpoint input changed: '+name)
    c.sim.robot.urdf = str(urdf)
    c.motion.manifest = str((root/c.motion.manifest).resolve())
    # Diagnostics use inference only, not optimizer/replay recovery or training.
    c.execution.compile = False
    c.execution.capture_graph = False
    c.train.num_envs = 1
    c.algorithm.replay.capacity_vector_steps = max(64,c.algorithm.world_model.rollout_window)
    runtime = check_runtime(c)
    output = Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    try:
        torch.set_num_threads(1)
        torch.cuda.set_device(c.machine.device)
        model,motion,mdp = load_task(c,{'sim.robot.urdf':str(urdf),'motion.manifest':c.motion.manifest},output,device=c.machine.device)
        learner = make_learner(c,motion,mdp,device=c.machine.device)
        for name in ('pi','wm','critic'):
            getattr(learner,name).load_state_dict(bundle[name],strict=True)
        if not 1 <= len(motion.names) <= 64 or int(motion.clip_len.min()) < 33:
            raise ValueError('Bounded diagnostic requires 1..64 clips, each with at least 33 frames')
        env = WarpTrackingBackend(model,motion,mdp,len(motion.names),device=c.machine.device,
            evaluation=True,capture_graph=False,control_substeps=c.sim.control_substeps,
            execution_clip=c.action.clip)
        results = []
        for position,fraction in [('start',0.),('middle',.5)]:
            frames = motion.clip_start+((motion.clip_len-33).clamp_min(0)*fraction).long()
            for mode in ('physical_policy_recorded_actions','imagined_policy_open_loop'):
                result = paired_rollout(learner,env,frames,horizon=32,mode=mode,seed=c.train.seed+313)
                results.append(dict(position=position,**result))
        report = dict(status='completed',scope='Fixed training-set diagnostic; checkpoint quality, convergence and generalization are not certified',
            checkpoint=str(checkpoint),checkpoint_sha256=file_digest(checkpoint),training_clock=bundle['clock'],
            runtime=runtime,compile=False,capture_graph=False,precision=c.execution.precision,
            sampling_scope='Each selected training clip at its beginning and middle of the usable range; not Replay sampling',
            physical_domain_randomization=False,physical_reset_noise=False,
            observation_noise=True,unseen_physical_holdout=False,
            clip_names=motion.names,results=results)
        atomic_json(output/'diagnostic.json',report)
        print(json.dumps({'output':str(output),'status':'completed','conditions':len(results)},indent=2))
        return 0
    except Exception as exc:
        atomic_json(output/'diagnostic_error.json',{'error':str(exc)})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
