"""Fixed-denominator scoring, complete checkpoint handoff and independent worker."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
from omegaconf import OmegaConf
from tests.tracking.test_go2_shared import config
from rl_infra.learning.runtime.go2.evaluate import (planned_steps,maximum_step_reward,
    summarize_trials,load_run)
from rl_infra.learning.runtime.go2.watch import eligible_checkpoints,main as watch


def clip(name,frames,periodic=False):
    return SimpleNamespace(name=name,identity=name+'@1',frame_count=frames,sample_dt=.02,periodic=periodic)


def test_clip_endpoint_counts_and_failure_tail():
    a,b=clip('short',11),clip('long',21)
    assert planned_steps(a,.02)==10
    assert planned_steps(clip('loop',11,True),.02)==11
    per,values=summarize_trials([a,b],[2,20],[.46,4.6],[1.,18.],[True,False],
        {'foot_position':[1,0]},.23,.02,1)
    assert per[0]['normalized_return']==pytest.approx([.2]) # not divided by the two surviving steps
    assert values['Evaluation/normalized_return']==pytest.approx(.6) # equal clip weighting
    assert values['Evaluation/normalized_return_frame_weighted']==pytest.approx(5.06/6.9)
    assert values['Evaluation/completion_fraction']==.5
    assert values['Evaluation/failure_fraction']==.5
    assert values['Evaluation/survived_fraction']==pytest.approx(.6)
    assert values['Evaluation/termination/foot_position']==.5


def test_replicas_negative_returns_and_last_step_failure():
    per,values=summarize_trials([clip('one',11)],[10,2],[-.23,.46],[1,1],[True,True],{},.23,.02,2)
    assert per[0]['normalized_return']==pytest.approx([-.1,.2]) # no score clipping
    assert per[0]['completed_clip']==[False,False] # terminal failure on last step stays failed
    assert values['Evaluation/normalized_return']==pytest.approx(.05)
    assert values['Evaluation/completion_fraction']==0.


def test_reward_upper_bound_and_snapshot_not_current_defaults(tmp_path):
    ex=config(extra=['evaluation.parallel.every_n_checkpoints=3','evaluation.parallel.enabled=false'])
    path=ex.snapshot(tmp_path/'run')
    restored=load_run(path)
    assert maximum_step_reward(restored.config)==pytest.approx(.23)
    assert restored.config.evaluation.parallel.every_n_checkpoints==3
    assert not restored.config.evaluation.parallel.enabled
    assert restored.config.train.num_envs==4


@pytest.mark.parametrize('override',['evaluation.parallel.every_n_checkpoints=0',
    'evaluation.parallel.poll_interval_s=0','evaluation.parallel.seed=-1'])
def test_evaluation_config_rejects_invalid_intervals(override):
    with pytest.raises(ValueError):config(extra=[override])


def test_checkpoint_interval_atomic_names_and_final_checkpoint(tmp_path):
    for n in (50,100,150,175): (tmp_path/f'checkpoint_{n}.pt').touch()
    (tmp_path/'checkpoint.tmp').touch();(tmp_path/'checkpoint_broken.pt').touch()
    assert [n for n,_ in eligible_checkpoints(tmp_path,50,2,175)]==[100,175]


@pytest.mark.parametrize('valid',[True,False])
def test_worker_pins_latest_skips_backlog_and_checks_result_not_just_exit_code(tmp_path,monkeypatch,valid):
    ex=config(extra=['train.save_interval=1','train.iterations=10'])
    run=ex.snapshot(tmp_path/'run')
    for n in (1,2,3):(run/f'checkpoint_{n}.pt').write_bytes(b'complete model')
    calls=[]
    def child(command,**kwargs):
        calls.append(command)
        pin=Path(command[command.index('--checkpoint')+1])
        source=run/'checkpoint_3.pt'
        assert pin.stat().st_ino==source.stat().st_ino
        source.unlink() # training retention cannot invalidate the pinned input
        assert pin.read_bytes()==b'complete model'
        assert '--all-clips' in command and '--publish' in command and kwargs['pass_fds']
        output=Path(command[command.index('--output')+1]);output.mkdir()
        if valid:
            (output/'evaluation_result.json').write_text(json.dumps(dict(status='completed',iteration=3,
                scalars={'Evaluation/normalized_return':.75})))
        return SimpleNamespace(returncode=0) # Isaac shutdown can mask exceptions
    monkeypatch.setattr('rl_infra.learning.runtime.go2.watch.subprocess.run',child)
    assert watch(['--run',str(run),'--once'])==0
    assert len(calls)==1
    state=json.loads((run/'evaluations/watcher_status.json').read_text())
    assert state['skipped_backlog_iterations']==[1,2]
    assert state['attempted_iterations']==[3]
    assert not list((run/'evaluations/inputs').glob('*.pt'))
    if valid:assert state['last_normalized_return']==.75
    else:assert (run/'evaluations/checkpoint_3/evaluation_error.json').exists()
    # Restart must not duplicate event steps or repeatedly retry the same failure.
    assert watch(['--run',str(run),'--once'])==0
    assert len(calls)==1


def test_single_watcher_lock(tmp_path):
    import fcntl
    run=config().snapshot(tmp_path/'run');d=run/'evaluations';d.mkdir()
    with (d/'watcher.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(RuntimeError,match='already active'):watch(['--run',str(run),'--once'])


def test_kit_does_not_parse_evaluator_publish_flag(monkeypatch):
    import sys
    from rl_infra.learning.runtime.go2.evaluate import simulation_arguments
    original=['evaluate.py','--publish','--all-clips']
    monkeypatch.setattr(sys,'argv',original)
    with pytest.raises(RuntimeError):
        with simulation_arguments():
            assert sys.argv==['evaluate.py']
            raise RuntimeError('startup error')
    assert sys.argv is original
