"""Run bounded Go2/Isaac acceptance. Use the Isaac Lab environment's Python.

Each simulation is a separate process. No server writes, background training,
service restarts, external data download or hardware commands are performed.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',default=datetime.now().strftime('%Y%m%dT%H%M%S'))
    args=p.parse_args()
    root=Path(__file__).resolve().parents[2]
    archive=root/'runs'/('go2-isaac-'+args.tag)
    archive.mkdir(parents=True,exist_ok=False)
    common=['train.num_envs=4','train.steps_per_env=16','train.iterations=2','train.save_interval=1',
        'network.actor_hidden_dims=[32,32]','network.critic_hidden_dims=[32,32]',
        'network.world_hidden_dims=[64,64]','algorithm.model.world_batch=16',
        'algorithm.model.imagination_batch=8','algorithm.model.world_window=2',
        'algorithm.model.imagination_horizon=3','algorithm.model.warmup_steps=8',
        'algorithm.model.world_only_updates=2','algorithm.num_learning_epochs=2',
        'algorithm.num_mini_batches=2']
    records=[]
    def run(label,module,arguments):
        cmd=[sys.executable,'-m',module,*arguments]
        with (archive/(label+'.log')).open('w') as f:
            result=subprocess.run(cmd,cwd=root,stdout=f,stderr=subprocess.STDOUT,timeout=180)
        if result.returncode: raise RuntimeError(f'{label} failed; see {archive/(label+".log")}')
    clips=dict(stand='assets/motions/go2_stand_10s',dynamic='assets/motions/board_actions54/dstudio_sequential_foot_lift_taps')
    for algorithm in ('supermimic_go2_control_transition','ppo_go2_control_transition'):
        for clip,bundle in clips.items():
            name=f'{args.tag}-{clip}'
            selected=common if algorithm.startswith('supermimic') else [v for v in common if not v.startswith('algorithm.model.')]
            overrides=[f'experiment={algorithm}',f'motion.bundle={bundle}',*selected]
            run(f'{algorithm}-{clip}','rl_infra.cli.train',['--run-name',name,*overrides])
            directory=root/'runs'/algorithm/name
            result=json.loads((directory/'training_result.json').read_text())
            assert result['actor_dimension']==64 and result['actor_updates']>0 and result['critic_updates']>0
            assert result['world_updates']>0 if algorithm.startswith('supermimic') else result['world_updates']==0
            run(f'{algorithm}-{clip}-eval','rl_infra.learning.runtime.go2.evaluate',
                ['--run',str(directory),'--output',str(archive/(algorithm+'-'+clip+'-eval'))])
            eval_result=json.loads((archive/(algorithm+'-'+clip+'-eval')/'evaluation_result.json').read_text())
            # Restore optimizer, model, replay, normalizers, RNG and counters,
            # then collect another bounded physical rollout from fresh episodes.
            checkpoint=directory/'checkpoint_2.pt'
            resumed_name=name+'-resumed'
            run(f'{algorithm}-{clip}-resume','rl_infra.cli.train',['--run-name',resumed_name,*overrides,
                'train.iterations=3','train.resume_mode=full',f'train.checkpoint={checkpoint}'])
            resumed=json.loads((root/'runs'/algorithm/resumed_name/'training_result.json').read_text())
            assert resumed['real_vector_steps']==48 and resumed['actor_updates']>result['actor_updates']
            records.append(dict(algorithm=algorithm,clip=clip,training=result,evaluation=eval_result,resumed=resumed))
    (archive/'acceptance.json').write_text(json.dumps(dict(status='passed',runs=records),indent=2)+'\n')
    print(archive/'acceptance.json')


if __name__=='__main__': main()
