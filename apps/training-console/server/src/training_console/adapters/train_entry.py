"""Run the native trainer with a frozen config; core CLI remains independently usable."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    from omegaconf import OmegaConf
    from rl_infra.config.experiment import ComposedExperiment,validate
    from rl_infra.config.schema import Experiment
    payload=json.loads((args.work/'assignment.json').read_text())
    frozen=payload['preview']['resolved_config']
    canonical=json.dumps(frozen,sort_keys=True,separators=(',',':'),allow_nan=False)
    if hashlib.sha256(canonical.encode()).hexdigest()!=payload['preview']['config_hash']:
        raise ValueError('Frozen configuration digest mismatch')
    config=OmegaConf.merge(OmegaConf.structured(Experiment),frozen)
    config.motion.bundle=str(args.work/'bundle')
    config.machine.runs_dir=str(args.work/'runs')
    config.machine.device='cuda:0'  # CUDA_VISIBLE_DEVICES selects the configured physical slot.
    validate(config)
    OmegaConf.set_readonly(config,True)
    experiment=ComposedExperiment(config,args.root,['frozen_preview='+payload['preview']['preview_id']],payload['preview'].get('source_config_hashes',{}))
    from rl_infra.cli import train
    train.compose_experiment=lambda *a,**kw:experiment
    from rl_infra.learning.algorithm import rsl
    original=rsl.make_runner
    def observed_runner(*a,**kw):
        runner=original(*a,**kw)
        from .epoch_observer import EpochObserver
        observer=EpochObserver(a[0],config,args.work,payload,
                               start_iteration=runner.current_learning_iteration)
        original_log=runner.log
        def log(locs,*a,**kw):
            result=original_log(locs,*a,**kw)
            observer.finish(locs['it'])
            progress={'iteration':int(locs['it']),'completed_iterations':int(locs['it'])+1,'total_iterations':int(config.train.iterations)}
            temporary=args.work/'progress.tmp';temporary.write_text(json.dumps(progress));temporary.replace(args.work/'progress.json')
            metrics={key:value for key,value in locs.get('loss_dict',{}).items() if type(value) in (int,float)}
            with (Path(runner.log_dir)/'console-metrics.jsonl').open('a') as stream:
                stream.write(json.dumps({**progress,**metrics},allow_nan=False)+'\n')
            print('TRAINING_CONSOLE_PROGRESS '+json.dumps(progress),flush=True)
            return result
        runner.log=log
        return runner
    rsl.make_runner=observed_runner
    command=['--project-root',str(args.root),'--run-name',payload['attempt_id']]
    if args.preflight:command+=['--preflight']
    return train.main(command)


if __name__=='__main__':
    raise SystemExit(main())
