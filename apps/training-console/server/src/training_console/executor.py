"""Single GPU process supervisor. Only trusted local deployment config selects commands."""
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import shutil

ACTIVE_PROCESSES=set()


def stop_all():
    for process in list(ACTIVE_PROCESSES):
        if process.poll() is None:
            try:
                os.killpg(process.pid,signal.SIGTERM)
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
            except ProcessLookupError:pass


class Canceled(RuntimeError):
    pass


class Pipeline:
    def __init__(self, config, state_dir, assignment, post):
        self.config,self.assignment,self.post=config,assignment,post
        self.root=Path(config['repository_root']).resolve()
        self.work=Path(state_dir).resolve()/'jobs'/assignment['job_id']/assignment['attempt_id']
        self.work.mkdir(parents=True,exist_ok=True)
        self.stage='preflight';self.logs=[];self.seq=0;self.log_offset=0
        self.progress={};self.validation='pending';self.process=None
        self.log_path=self.work/'training.log'
        self.journal=self.work/'events.jsonl'
        if self.journal.exists():
            self.logs=[json.loads(line) for line in self.journal.read_text().splitlines()]
            self.seq=len(self.logs)
        stage_marker=self.work/'failure-stage.json'
        if stage_marker.exists():self.retry_stage=json.loads(stage_marker.read_text())['stage']
        else:self.retry_stage=None
        self.environment={**os.environ,'PYTHONUNBUFFERED':'1','PYTHONPATH':str(self.root)+os.pathsep+str(Path(__file__).resolve().parents[1]),
                          'CUDA_VISIBLE_DEVICES':str(config.get('gpu_index',0)),'MUJOCO_GL':'egl','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
        # Enrollment and node secrets never enter training subprocess environments.
        for key in list(self.environment):
            if key.startswith('TRAINING_CONSOLE_') and key.endswith('_TOKEN'):self.environment.pop(key)
        (self.work/'assignment.json').write_text(json.dumps(assignment,ensure_ascii=False))
        os.chmod(self.work/'assignment.json',0o600)

    def api(self,operation,**body):
        from urllib.error import HTTPError, URLError
        while True:
            try:
                result=self.post(operation,{'job_id':self.assignment['job_id'],'attempt_id':self.assignment['attempt_id'],'lease':self.assignment['lease'],**body})
                if result.get('cancel_requested'):raise Canceled('用户取消训练')
                return result
            except HTTPError as exc:
                if exc.code in (401,403,409,422):raise
            except (OSError,URLError):pass
            time.sleep(5)

    def append(self,text):
        entry={'seq':self.seq,'stage':self.stage,'text':text[:16384]};self.seq+=1;self.logs.append(entry)
        with self.journal.open('a') as stream:stream.write(json.dumps(entry,ensure_ascii=False)+'\n')

    def flush(self):
        while self.log_offset<len(self.logs):
            batch=self.logs[:100]
            self.api('logs',entries=batch);del self.logs[:len(batch)]
        result=self.api('report',stage=self.stage,progress=self.progress,validation_status=self.validation)
        temporary=self.work/'watch.tmp';temporary.write_text(json.dumps({'watching':result.get('watching',False),'expires':time.time()+15}));temporary.replace(self.work/'watch.json')
        clip=self.work/'epoch.json'
        if clip.exists():
            raw=clip.read_text();payload=json.loads(raw)
            if getattr(self,'last_clip',None)!=payload['clip_id']:
                self.api('clip',clip=payload);self.last_clip=payload['clip_id']

    def run(self,command,stage,timeout=None,accepted_codes=(0,)):
        self.stage=stage;self.append('执行阶段：'+stage)
        self.flush()
        with self.log_path.open('ab',buffering=0) as output,self.log_path.open('r',errors='replace') as source:
            source.seek(0,2)
            self.process=subprocess.Popen(command,cwd=self.root,env=self.environment,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
            ACTIVE_PROCESSES.add(self.process)
            (self.work/'process.json').write_text(json.dumps({'pid':self.process.pid,'stage':stage,'started_at':time.time()}))
            started=last_flush=time.monotonic();pending=''
            try:
                while True:
                    text=source.read(256*1024)
                    if text:
                        lines=(pending+text).split('\n');pending=lines.pop()
                        for line in lines:
                            self.append(line)
                            if line.startswith('TRAINING_CONSOLE_PROGRESS '):
                                self.progress=json.loads(line.split(' ',1)[1])
                    if time.monotonic()-last_flush>2:
                        try:self.flush()
                        except (OSError,ValueError):pass  # Training continues; durable journal is retried.
                        last_flush=time.monotonic()
                    if self.process.poll() is not None:
                        remaining=pending+source.read()
                        if remaining:
                            for line in remaining.splitlines():self.append(line)
                        if self.process.returncode not in accepted_codes:raise RuntimeError(f'{stage} 子进程退出码 {self.process.returncode}')
                        break
                    if timeout and time.monotonic()-started>timeout:raise TimeoutError(stage+' timeout')
                    time.sleep(.2)
            finally:
                if self.process.poll() is None:
                    os.killpg(self.process.pid,signal.SIGTERM)
                    try:self.process.wait(timeout=15)
                    except subprocess.TimeoutExpired:os.killpg(self.process.pid,signal.SIGKILL);self.process.wait()
                ACTIVE_PROCESSES.discard(self.process)
                self.process=None
                (self.work/'process.json').unlink(missing_ok=True)

    def download(self):
        bundle=self.work/'bundle';bundle.mkdir(exist_ok=True)
        for name in ('motion_manifest.json','motion.npz'):
            temporary=bundle/(name+'.tmp');offset=0
            with temporary.open('wb') as stream:
                while True:
                    result=self.api('input',name=name,offset=offset)
                    raw=base64.b64decode(result['data'],validate=True);stream.write(raw);offset+=len(raw)
                    if offset==result['size_bytes']:break
                    if not raw or offset>result['size_bytes']:raise ValueError('Incomplete frozen input')
            temporary.replace(bundle/name)
        digest=hashlib.sha256((bundle/'motion_manifest.json').read_bytes()+(bundle/'motion.npz').read_bytes()).hexdigest()
        expected=self.assignment['preview']['conversion']['training_bundle_sha256']
        if digest!=expected:raise ValueError('Frozen training input digest mismatch')

    def upload(self,path,name):
        size=path.stat().st_size
        with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(stream.read()).hexdigest()
        with path.open('rb') as stream:
            offset=0
            while chunk:=stream.read(1024*1024):
                self.api('artifact',name=name,offset=offset,size_bytes=size,sha256=digest,data=base64.b64encode(chunk).decode());offset+=len(chunk)

    def execute(self):
        saved=self.work/'completed.json'
        if saved.exists():return json.loads(saved.read_text())
        self.download()
        actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=self.root,text=True).strip()
        if actual!=self.assignment['preview']['code_revision']:raise ValueError('Worker code revision differs from frozen preview')
        train=self.config['train_python'];post=self.config['post_python']
        command=[train,'-m','training_console.adapters.train_entry','--root',str(self.root),'--work',str(self.work)]
        run=self.work/'runs'/self.assignment['preview']['resolved_config']['name']/self.assignment['attempt_id']
        if not (run/'training_result.json').exists():
            self.run(command+['--preflight'],'preflight',180)
            self.run(command,'training')
        result=json.loads((run/'training_result.json').read_text())
        checkpoint=run/Path(result['checkpoint']).name
        expected=self.assignment['preview']['summary']['iterations']
        if result['status']!='completed' or result['completed_iterations']!=expected or not checkpoint.is_file():
            raise ValueError('Training result, completed iterations and checkpoint disagree')
        from .package_version import validate_checkpoint_version
        validate_checkpoint_version(self.assignment['action_version'], checkpoint)
        self.progress={'iteration':expected-1,'completed_iterations':expected,'total_iterations':expected}
        self.run([train,'-m','rl_infra.cli.export',str(checkpoint),'--output',str(self.work/'torchscript'),'--project-root',str(self.root)],'exporting',600)
        self.run([train,'-m','rl_infra.cli.export_onnx',str(self.work/'torchscript'),'--output',str(self.work/'onnx')],'exporting',600)
        manifest=json.loads((self.work/'bundle/motion_manifest.json').read_text())
        config=self.assignment['preview']['resolved_config']
        # Full one-shot reference duration, never a fixed 10-second cut.
        duration=self.assignment['preview'].get('motion_duration_s',0)
        if not duration:
            # The CPU conversion helper is the sole source of timeline length.
            duration=self.assignment['preview'].get('motion_duration_s',config['task']['episode_length_s'])
        proof=self.work/'validation-complete.json'
        if not proof.exists():
            existing=self.work/'validation'
            if existing.exists():existing.rename(self.work/('validation-incomplete-'+str(int(time.time()))))
            self.run([post,'-m','training_console.adapters.validate_entry','--root',str(self.root),'--model',str(self.work/'onnx'),'--output',str(self.work/'validation'),'--duration',str(duration)],'validating',max(600,duration*100),accepted_codes=(0,2))
            proof.write_text(json.dumps({name:hashlib.sha256((self.work/'validation'/name).read_bytes()).hexdigest() for name in ('sim2sim.mp4','result.json')}))
        else:
            for name,digest in json.loads(proof.read_text()).items():
                if hashlib.sha256((self.work/'validation'/name).read_bytes()).hexdigest()!=digest:raise ValueError('Verified validation artifact changed')
        report=json.loads((self.work/'validation/result.json').read_text())
        complete=report['status'] in ('completed','motion_end') and not report.get('failures') and report['steps']>0 and abs(report['simulated_s']-duration)<=report['control_dt']+1e-6
        self.validation='passed' if complete and report['threshold_exceeded_steps']==0 else 'failed'
        if self.validation=='passed':
            self.run([post,'-m','training_console.adapters.package_entry',str(self.work/'onnx'),'--project-root',str(self.root),'--output',str(self.work/'package'),
                '--action-id',self.assignment['package_action_id'],'--action-version',self.assignment['action_version'],
                '--display-name',str(self.assignment['preview'].get('display_name',self.assignment['action_id'])),
                '--contract-dir',self.config['package_contract_dir'],'--verifier',self.config['package_verifier']],'packaging',600)
        self.stage='uploading';self.flush()
        for name in ('sim2sim.mp4','result.json'):
            self.upload(self.work/'validation'/name,name)
        for path in (self.work/'validation').glob('*.csv'):
            self.upload(path,'steps.csv');break
        if self.validation=='passed':
            packages=list(self.work.glob('*.go2pkg.zip'))
            if len(packages)!=1:raise ValueError('Expected exactly one generated action package')
            self.upload(packages[0],'action.go2pkg.zip')
            sidecar=self.work/'action.go2pkg.zip.sha256'
            sidecar.write_text(hashlib.sha256(packages[0].read_bytes()).hexdigest()+'  action.go2pkg.zip\n')
            self.upload(sidecar,'action.go2pkg.zip.sha256')
        config_path=self.work/'resolved_config.json';config_path.write_text(json.dumps(config,ensure_ascii=False,indent=2))
        self.upload(config_path,'resolved_config.json')
        self.upload(run/'policy_interface.json','policy_interface.json')
        metrics=self.work/'metrics-snapshot.jsonl'
        if not metrics.exists():
            source=run/'metrics.jsonl' if (run/'metrics.jsonl').exists() else run/'console-metrics.jsonl'
            if source.exists():shutil.copy2(source,metrics)
            else:metrics.write_text(json.dumps(self.progress)+'\n')
        self.upload(metrics,'metrics.jsonl')
        summary=self.work/'job_summary.json'
        summary.write_text(json.dumps({'job_id':self.assignment['job_id'],'attempt_id':self.assignment['attempt_id'],
            'action_id':self.assignment['action_id'],'trajectory_revision':self.assignment['preview']['trajectory_revision'],
            'config_hash':self.assignment['preview']['config_hash'],'validation_status':self.validation,
            'intended_status':'succeeded' if self.validation=='passed' else 'validation_failed','code_revision':actual},ensure_ascii=False))
        self.upload(summary,'job_summary.json')
        log_snapshot=self.work/'training-log-snapshot.log'
        if not log_snapshot.exists():shutil.copy2(self.log_path,log_snapshot)
        self.upload(log_snapshot,'training.log')
        result={'stage':'done','validation_status':self.validation,'progress':self.progress}
        saved.write_text(json.dumps(result));return result


def gpu_snapshot(config):
    try:
        result=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used,memory.free','--format=csv,noheader,nounits'],text=True,timeout=10)
        selected=[line.split(',') for line in result.splitlines() if line.split(',')[0].strip()==str(config.get('gpu_index',0))]
        if len(selected)!=1:return {}
        _,uuid,total,used,free=selected[0]
        raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
        processes={}
        for line in raw.splitlines():
            parts=[part.strip() for part in line.split(',')]
            if len(parts)==3 and parts[0]==uuid.strip():
                processes[int(parts[1])]=int(parts[2]) if parts[2].isdigit() else None
        return dict(total_mb=int(total),used_mb=int(used),free_mb=int(free),processes=processes)
    except (OSError,ValueError,subprocess.SubprocessError):return {}


def snapshot_available(snapshot, config):
    return (bool(snapshot) and snapshot.get('free_mb',0)>=int(config.get('minimum_free_memory_mb',16000))
            and (not config.get('require_idle_gpu',True) or not snapshot.get('processes')))


def gpu_available(config):
    return snapshot_available(gpu_snapshot(config),config)
