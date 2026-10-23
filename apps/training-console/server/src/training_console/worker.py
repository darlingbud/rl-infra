"""Outbound registry/heartbeat agent. No job claim or training process is started."""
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
    opener = build_opener(ProxyHandler({}))

    def post(path, body, token):
        raw = json.dumps(body, allow_nan=False).encode()
        request = Request(url + path, data=raw, method='POST',
                          headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token})
        with opener.open(request, timeout=15) as response:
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
                             'gpu_index': executor_config.get('gpu_index',0) if executor_config else None,
                             'python': platform.python_version(), 'platform': platform.system()}}
    if not identity.get('registered', True):
        body['worker_token'] = identity['worker_token']
    result = post('/api/worker/v1/register', body, identity['worker_token'] if identity.get('registered', True) else enrollment_token)
    identity['registered'] = True
    save_identity()
    print(f'Worker {identity["server_id"]} registered: {name}; executor={bool(executor_config)}', flush=True)
    active = None
    thread = None
    outcome = {}
    quarantine = (state_dir / 'active-assignment.json').exists()
    if quarantine:
        print('Previous assignment retained; refusing duplicate execution until administrator reconciliation', flush=True)
    if executor_config:
        import fcntl
        from .executor import Pipeline, gpu_available, Canceled
        lock_dir=Path.home()/'.cache/rl-infra/training-console'
        lock_dir.mkdir(parents=True,exist_ok=True)
        lock = (lock_dir / ('gpu-'+str(executor_config.get('gpu_index',0))+'.lock')).open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def owned_post(operation, payload):
        return post('/api/worker/v1/' + operation, {'server_id':identity['server_id'],'boot_id':boot,**payload},identity['worker_token'])
    def execute(assignment):
        try:
            pipeline=Pipeline(executor_config,state_dir,assignment,owned_post)
            outcome['result']=pipeline.execute()
            pipeline.flush()
        except Exception as exc:
            if 'pipeline' in locals():
                (pipeline.work/'failure-stage.json').write_text(json.dumps({'stage':pipeline.stage}))
            outcome['result']={'stage':pipeline.stage if 'pipeline' in locals() else 'preflight', 'status':'canceled' if isinstance(exc,Canceled) else 'failed',
                               'error':{'code':'EXECUTION_FAILED','message':str(exc)[-2000:],
                                        'stage':pipeline.stage if 'pipeline' in locals() else 'preflight',
                                        'retryable':'pipeline' in locals() and pipeline.stage in ('exporting','validating','packaging','uploading')}}
    while True:
        try:
            resource={'gpu_available':gpu_available(executor_config) and thread is None} if executor_config else {}
            result = post('/api/worker/v1/heartbeat', {'server_id': identity['server_id'], 'boot_id': boot,**resource}, identity['worker_token'])
            if once:
                return result
            if quarantine and executor_config:
                previous=json.loads((state_dir/'active-assignment.json').read_text())
                work=state_dir/'jobs'/previous['job_id']/previous['attempt_id']
                process_path=work/'process.json'
                running=False
                if process_path.exists():
                    pid=json.loads(process_path.read_text())['pid']
                    try:running=str(work).encode() in Path('/proc',str(pid),'cmdline').read_bytes()
                    except FileNotFoundError:pass
                if not running:
                    owned_post('reconcile',{'job_id':previous['job_id'],'attempt_id':previous['attempt_id'],'lease':previous['lease'],
                        'previous_execution_stopped':True,'training_completed':any((work/'runs').glob('*/'+previous['attempt_id']+'/training_result.json'))})
                    (state_dir/'active-assignment.json').unlink();quarantine=False
            if executor_config and not quarantine:
                if thread and not thread.is_alive():
                    owned_post('report', {'job_id':active['job_id'],'attempt_id':active['attempt_id'],
                               'lease':active['lease'],**outcome['result']})
                    (state_dir/'active-assignment.json').unlink(missing_ok=True)
                    active=thread=None;outcome.clear()
                if thread is None and gpu_available(executor_config):
                    active=owned_post('claim',{'gpu_available':True}).get('assignment')
                    if active:
                        (state_dir/'active-assignment.json').write_text(json.dumps(active))
                        os.chmod(state_dir/'active-assignment.json',0o600)
                        thread=threading.Thread(target=execute,args=(active,),daemon=True);thread.start()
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
