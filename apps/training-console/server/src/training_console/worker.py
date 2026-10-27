"""Outbound worker with persistent, independently owned execution slots."""
import json
import os
from pathlib import Path
import platform
import secrets
import time
import threading
import subprocess
from urllib.request import Request, build_opener, ProxyHandler
from urllib.parse import urlsplit
from urllib.error import HTTPError, URLError
from uuid import uuid4


def run_agent(url, name, state_dir, enrollment_token, *, once=False, executor_config=None):
    parsed = urlsplit(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ('', '/'):
        raise ValueError('gateway-url must be an HTTP(S) origin without credentials')
    url = url.rstrip('/')
    maximum = executor_config.get('max_concurrent_jobs', 1) if executor_config else 1
    if type(maximum) is not int or not 1 <= maximum <= 16:
        raise ValueError('max_concurrent_jobs must be 1..16')
    if executor_config:
        for field, default, minimum, maximum_value in (('startup_grace_s',60,0,3600),('minimum_free_memory_mb',16000,1024,1024*1024)):
            value=executor_config.get(field,default)
            if type(value) is not int or not minimum <= value <= maximum_value:
                raise ValueError('Invalid executor resource setting: '+field)
        if type(executor_config.get('require_idle_gpu',True)) is not bool:
            raise ValueError('require_idle_gpu must be boolean')
    if executor_config:
        for field in ('repository_root','train_python','post_python'):
            if not Path(executor_config[field]).is_absolute() or not Path(executor_config[field]).exists():
                raise ValueError('Executor needs an existing absolute path: '+field)
        subprocess.run([executor_config['post_python'],'-c',
            'import onnxruntime,mujoco,imageio_ffmpeg; imageio_ffmpeg.get_ffmpeg_exe()'],check=True,timeout=30)
        subprocess.run([executor_config['train_python'],'-c',
            'import torch,onnx,hydra,isaaclab; assert torch.cuda.is_available(), "CUDA unavailable"'],check=True,timeout=30)
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    identity_path = state_dir / 'worker-identity.json'
    identity = json.loads(identity_path.read_text()) if identity_path.exists() else {}
    if identity and identity.get('gateway_url') != url:
        raise ValueError('This worker identity belongs to another gateway; use a different state directory')
    if not identity.get('registered', bool(identity)) and not enrollment_token:
        raise ValueError('A first registration requires the enrollment-token environment variable')
    boot = str(uuid4())

    def post(path, body, token):
        raw = json.dumps(body, allow_nan=False).encode()
        request = Request(url + path, data=raw, method='POST',
                          headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token})
        with build_opener(ProxyHandler({})).open(request, timeout=15) as response:
            return json.load(response)

    def save_identity():
        temporary = identity_path.with_suffix('.tmp')
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as output:
            json.dump(identity, output)
        os.chmod(temporary, 0o600)
        temporary.replace(identity_path)

    if not identity:
        identity = {'server_id': str(uuid4()), 'worker_token': secrets.token_urlsafe(32),
                    'gateway_url': url, 'registered': False}
        save_identity()  # Persist before sending: a lost response cannot create a second node.
    body = {'display_name': name, 'boot_id': boot, 'server_id': identity['server_id'],
            'capabilities': {'executor_enabled': bool(executor_config), 'stages': ['preflight','training','exporting','validating','packaging','uploading'] if executor_config else [],
                             'max_concurrent_jobs': maximum,
                             'gpu_index': executor_config.get('gpu_index',0) if executor_config else None,
                             'python': platform.python_version(), 'platform': platform.system()}}
    if not identity.get('registered', True):
        body['worker_token'] = identity['worker_token']
    result = post('/api/worker/v1/register', body, identity['worker_token'] if identity.get('registered', True) else enrollment_token)
    identity['registered'] = True
    save_identity()
    print(f'Worker {identity["server_id"]} registered: {name}; executor={bool(executor_config)}', flush=True)
    slots = [ExecutionSlot(index, state_dir) for index in range(16)]
    if executor_config:
        import fcntl
        from .executor import gpu_snapshot, snapshot_available
        lock_dir=Path.home()/'.cache/rl-infra/training-console'
        lock_dir.mkdir(parents=True,exist_ok=True)
        lock = (lock_dir / ('gpu-'+str(executor_config.get('gpu_index',0))+'.lock')).open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def owned_post(operation, payload):
        return post('/api/worker/v1/' + operation, {'server_id':identity['server_id'],'boot_id':boot,**payload},identity['worker_token'])
    last_start = float('-inf')
    while True:
        try:
            resource = {}
            available = False
            if executor_config:
                snapshot = gpu_snapshot(executor_config)
                cooldown = time.monotonic()-last_start >= executor_config.get('startup_grace_s',60)
                available = snapshot_available(snapshot, executor_config) and cooldown
                resource = {'gpu_available':available and any(slot.available for slot in slots[:maximum]),
                            'gpu_memory':{key:snapshot.get(key) for key in ('total_mb','used_mb','free_mb')}}
                resource['gpu_memory']['tasks'] = [slot.memory(snapshot) for slot in slots if slot.assignment]
            result = post('/api/worker/v1/heartbeat', {'server_id': identity['server_id'], 'boot_id': boot,**resource}, identity['worker_token'])
            if once:
                return result
            if executor_config:
                for slot in slots:
                    slot.reconcile(owned_post)
                    slot.finish(owned_post)
                limit = min(maximum,result.get('max_concurrent_jobs',1))
                # One admission per heartbeat plus startup grace avoids allocating
                # several Isaac Lab simulators against the same stale free-memory sample.
                if available and not any(slot.quarantined for slot in slots):
                    for slot in slots[:limit]:
                        if slot.available:
                            assignment=owned_post('claim',{'gpu_available':True,'slot_id':slot.index}).get('assignment')
                            if assignment:
                                slot.start(assignment, executor_config, owned_post)
                                last_start=time.monotonic()
                            break
        except HTTPError as exc:
            status = exc.code
            exc.close()
            if once:
                raise
            if status in (401, 403, 409):
                raise RuntimeError('Worker identity rejected, superseded or retired; stopping agent') from exc
            print(f'Gateway returned HTTP {status}; will retry heartbeat', flush=True)
        except (OSError, URLError):
            if once:
                raise
            print('Gateway unavailable; will retry heartbeat without creating a new identity', flush=True)
        time.sleep(10)


class ExecutionSlot:
    def __init__(self, index, directory):
        self.index, self.directory = index, Path(directory)
        self.record = self.directory / ('active-assignment.json' if index==0 else f'active-assignment-{index}.json')
        self.quarantined = self.record.exists()
        self.assignment = self.thread = self.pipeline = self.result = None

    @property
    def available(self):
        return self.thread is None and not self.quarantined

    def memory(self, snapshot):
        process = self.pipeline.process if self.pipeline else None
        value = snapshot.get('processes',{}).get(process.pid) if process else None
        return {'job_id':self.assignment['job_id'],'used_mb':value}

    def start(self, assignment, config, post):
        if not self.available:
            raise RuntimeError('Execution slot is occupied')
        temporary = self.record.with_suffix('.tmp')
        fd = os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
        with os.fdopen(fd,'w') as stream:json.dump(assignment,stream)
        os.replace(temporary,self.record)
        self.assignment=assignment
        def execute():
            from .executor import Pipeline, Canceled
            try:
                self.pipeline=Pipeline(config,self.directory,assignment,post)
                self.result=self.pipeline.execute()
                self.pipeline.flush()
            except Exception as exc:
                stage=self.pipeline.stage if self.pipeline else 'preflight'
                if self.pipeline:
                    (self.pipeline.work/'failure-stage.json').write_text(json.dumps({'stage':stage}))
                self.result={'stage':stage,'status':'canceled' if isinstance(exc,Canceled) else 'failed',
                             'error':{'code':'EXECUTION_FAILED','message':str(exc)[-2000:],'stage':stage,
                                      'retryable':stage in ('exporting','validating','packaging','uploading')}}
        self.thread=threading.Thread(target=execute,daemon=True)
        self.thread.start()

    def finish(self, post):
        if self.thread and not self.thread.is_alive():
            post('report',{**{key:self.assignment[key] for key in ('job_id','attempt_id','lease')},**self.result})
            self.record.unlink(missing_ok=True)
            self.assignment=self.thread=self.pipeline=self.result=None

    def reconcile(self, post):
        if not self.quarantined:return
        previous=json.loads(self.record.read_text())
        work=self.directory/'jobs'/previous['job_id']/previous['attempt_id']
        process_path=work/'process.json'
        running=False
        if process_path.exists():
            pid=json.loads(process_path.read_text())['pid']
            try:running=str(work).encode() in Path('/proc',str(pid),'cmdline').read_bytes()
            except FileNotFoundError:pass
        if not running:
            post('reconcile',{**{key:previous[key] for key in ('job_id','attempt_id','lease')},
                             'previous_execution_stopped':True,
                             'training_completed':any((work/'runs').glob('*/'+previous['attempt_id']+'/training_result.json'))})
            self.record.unlink()
            self.quarantined=False
