"""Explicit real GPU smoke: isolated gateway, 32 envs/2 iterations, never production defaults."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import threading
import time
from urllib.request import Request, build_opener, ProxyHandler
from uuid import uuid4

from training_console.app import create_server
from training_console.settings import Settings
from training_console.executor import Pipeline


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--train-python',required=True)
    parser.add_argument('--post-python',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.root.resolve();output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    settings=Settings(mode='gateway',port=0,executor_enabled=True,admin_token=secrets.token_urlsafe(32),
                      integration_token=secrets.token_urlsafe(32),enrollment_token=secrets.token_urlsafe(32))
    data=output/'gateway';data.mkdir()
    work=data/'inputs'/str(uuid4());bundle=work/'bundle';bundle.mkdir(parents=True)
    for name in ('motion_manifest.json','motion.npz'):
        shutil.copy2(root/'assets/motions/step/go2_step_yaw_p010'/name,bundle/name)
    environment={**os.environ,'PYTHONPATH':str(root)+os.pathsep+str(Path(__file__).resolve().parents[1]/'src')}
    subprocess.run([args.train_python,'-m','training_console.adapters.prepare_input','--root',str(root),'--work',str(work),'--format','rl_infra_motion_bundle_zip_v1'],env=environment,cwd=root,check=True)
    preview=json.loads((work/'preview.json').read_text())
    preview['resolved_config']['train'].update(num_envs=32,iterations=2,save_interval=1)
    preview['summary'].update(num_envs=32,iterations=2)
    preview['config_hash']=hashlib.sha256(json.dumps(preview['resolved_config'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    preview.update(input_id=work.name,action_id='executor-smoke',trajectory_revision='smoke-v1',display_name='执行器冒烟：32环境2轮，非质量验收',
                   conversion={'training_bundle_sha256':preview.pop('bundle_sha256')})
    server=create_server(port=0,directory=data,settings=settings);settings.public_url='http://127.0.0.1:'+str(server.server_port)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    opener=build_opener(ProxyHandler({}))
    def request(path,body,token):
        req=Request(settings.public_url+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+token})
        with opener.open(req,timeout=60) as r:return json.load(r)
    boot=str(uuid4());node=request('/api/worker/v1/register',{'display_name':'isolated GPU smoke','boot_id':boot,'capabilities':{'executor_enabled':True}},settings.enrollment_token)
    identity={'server_id':node['server_id'],'boot_id':boot}
    def post(op,body):return request('/api/worker/v1/'+op,{**identity,**body},node['worker_token'])
    frozen=server.control.save_preview(settings.source_id,'executor-smoke','smoke-v1','a'*64,preview)
    req=Request(settings.public_url+'/api/integrations/v1/actions/executor-smoke/training-jobs',data=json.dumps({'preview_id':frozen['preview_id']}).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+settings.integration_token,'Idempotency-Key':'gpu-smoke'})
    with opener.open(req,timeout=10) as r:job=json.load(r)
    assignment=post('claim',{'gpu_available':True})['assignment']
    server.store.ensure_job(job['job_id'],job['attempt_id']);server.store.subscribe(job['job_id'])
    stopped=threading.Event()
    def heartbeat():
        while not stopped.wait(5):
            try:
                post('heartbeat',{})
                server.store.subscribe(job['job_id'])
            except OSError:pass
    threading.Thread(target=heartbeat,daemon=True).start()
    pipeline=Pipeline({'repository_root':str(root),'train_python':args.train_python,'post_python':args.post_python,'gpu_index':0},output/'worker',assignment,post)
    print('SMOKE_OUTPUT',output,flush=True);print('SMOKE_JOB',job['job_id'],flush=True)
    try:
        result=pipeline.execute();pipeline.flush()
        post('report',{'job_id':job['job_id'],'attempt_id':job['attempt_id'],'lease':assignment['lease'],**result})
        snapshot=server.control.job(job['job_id'],settings.source_id,settings.public_url)
        (output/'snapshot.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2))
        assert len(snapshot['artifacts'])>=5
        assert server.store.latest(job['job_id'])['latest'] is not None,'No complete real training epoch received'
        print('SMOKE_RESULT',snapshot['status'],snapshot['validation_status'],[a['name'] for a in snapshot['artifacts']],flush=True)
        print('REAL_EPOCH',server.store.latest(job['job_id'])['latest'],flush=True)
    finally:
        stopped.set();server.shutdown();thread.join();server.server_close()


if __name__=='__main__':main()
