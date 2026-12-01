"""One independent checkpoint evaluator per run, with latest-first backpressure."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from rl_infra.learning.runtime.go2.evaluate import load_run


def atomic_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def eligible_checkpoints(run,save_interval,every_n,total_iterations):
    result=[]
    for p in run.glob('checkpoint_*.pt'):
        match=re.fullmatch(r'checkpoint_([0-9]+)\.pt',p.name)
        if not match:continue
        iteration=int(match.group(1))
        if iteration > 0 and (iteration%(save_interval*every_n)==0 or iteration==total_iterations):
            result.append((iteration,p))
    return sorted(result)


def process_identity(pid):
    if pid is None:return None
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except (OSError,IndexError):return None


def start_parallel_evaluation(run,config,project_root):
    if not config.evaluation.parallel.enabled:return None
    directory=Path(run)/'evaluations';directory.mkdir(exist_ok=True)
    command=[sys.executable,'-m','rl_infra.learning.runtime.go2.watch','--run',str(Path(run).resolve()),
             '--training-pid',str(os.getpid())]
    with (directory/'watcher.log').open('ab',buffering=0) as log:
        proc=subprocess.Popen(command,cwd=project_root,stdin=subprocess.DEVNULL,stdout=log,
            stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})
    atomic_json(directory/'watcher_launch.json',dict(pid=proc.pid,command=command))
    return proc.pid


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--training-pid',type=int)
    parser.add_argument('--every-n-checkpoints',type=int)
    parser.add_argument('--poll-interval',type=float)
    parser.add_argument('--once',action='store_true',help='Evaluate only the newest currently available checkpoint')
    args=parser.parse_args(argv);run=args.run.resolve();ex=load_run(run);c=ex.config
    every=args.every_n_checkpoints if args.every_n_checkpoints is not None else c.evaluation.parallel.every_n_checkpoints
    poll=args.poll_interval if args.poll_interval is not None else c.evaluation.parallel.poll_interval_s
    if every <= 0 or not __import__('math').isfinite(poll) or poll <= 0:parser.error('Positive interval required')
    directory=run/'evaluations';directory.mkdir(exist_ok=True)
    with (directory/'watcher.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('An evaluator is already active for this run') from None
        # The child inherits the lock, so a watcher crash cannot start a second
        # evaluator while its original child is still using the GPU.
        status_path=directory/'watcher_status.json'
        training_identity=process_identity(args.training_pid)
        attempted=set()
        for p in directory.glob('checkpoint_*'):
            m=re.fullmatch(r'checkpoint_([0-9]+)',p.name)
            if m and ((p/'evaluation_result.json').exists() or (p/'evaluation_error.json').exists()):attempted.add(int(m.group(1)))
        inputs=directory/'inputs';inputs.mkdir(exist_ok=True)
        for p in inputs.glob('checkpoint_*.pt'):p.unlink()
        state=dict(pid=os.getpid(),status='watching',every_n_checkpoints=every,
            poll_interval_s=poll,trials_per_clip=c.evaluation.num_envs,seed=c.evaluation.parallel.seed,
            training_pid=args.training_pid,attempted_iterations=sorted(attempted))
        try:
            while True:
                available=eligible_checkpoints(run,c.train.save_interval,every,c.train.iterations)
                watermark=max(attempted,default=0)
                pending=[(i,p) for i,p in available if i>watermark]
                if pending:
                    iteration,source=pending[-1];pin=inputs/source.name
                    try:os.link(source,pin)
                    except FileNotFoundError:continue # training retention won the race; rescan
                    output=directory/f'checkpoint_{iteration}'
                    if output.exists():output.rename(directory/f'checkpoint_{iteration}.interrupted.{time.time_ns()}')
                    state.update(status='evaluating',checkpoint_iteration=iteration,
                        skipped_backlog_iterations=[i for i,_ in pending[:-1]])
                    atomic_json(status_path,state)
                    command=[sys.executable,'-m','rl_infra.learning.runtime.go2.evaluate','--run',str(run),
                        '--checkpoint',str(pin),'--output',str(output),'--all-clips','--publish']
                    try:
                        with (directory/f'checkpoint_{iteration}.log').open('ab',buffering=0) as log:
                            process=subprocess.run(command,cwd=ex.root,stdin=subprocess.DEVNULL,stdout=log,
                                stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),),env={**os.environ,'PYTHONUNBUFFERED':'1'})
                        result_path=output/'evaluation_result.json';error_path=output/'evaluation_error.json'
                        success=False
                        if process.returncode==0 and result_path.exists() and not error_path.exists():
                            result=json.loads(result_path.read_text())
                            success=(result.get('status')=='completed' and result.get('iteration')==iteration)
                        if success:
                            state['last_completed_iteration']=iteration
                            state['last_normalized_return']=result['scalars']['Evaluation/normalized_return']
                        else:
                            output.mkdir(exist_ok=True)
                            if not error_path.exists():atomic_json(error_path,dict(error='Evaluator did not produce a valid completed result',returncode=process.returncode))
                            state['last_failed_iteration']=iteration
                        attempted.add(iteration);state['attempted_iterations']=sorted(attempted)
                        state['status']='watching';atomic_json(status_path,state)
                    finally:
                        pin.unlink(missing_ok=True)
                    if args.once:break
                    continue
                terminal=(run/'training_result.json').exists() or (run/'training_error.json').exists()
                if args.training_pid is not None:
                    terminal=terminal or training_identity is None or process_identity(args.training_pid)!=training_identity
                if args.once or terminal:break
                state['status']='watching';atomic_json(status_path,state);time.sleep(poll)
            state['status']='stopped';atomic_json(status_path,state)
        except BaseException as exc:
            state.update(status='error',error=str(exc));atomic_json(status_path,state);raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
