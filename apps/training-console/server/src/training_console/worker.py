"""Outbound registry/heartbeat agent. No job claim or training process is started."""
import json
import os
from pathlib import Path
import platform
import secrets
import time
from urllib.request import Request, build_opener, ProxyHandler
from urllib.parse import urlsplit
from urllib.error import HTTPError, URLError
from uuid import uuid4


def run_agent(url, name, state_dir, enrollment_token, *, once=False):
    parsed = urlsplit(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ('', '/'):
        raise ValueError('gateway-url must be an HTTP(S) origin without credentials')
    url = url.rstrip('/')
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
            'capabilities': {'executor_enabled': False, 'stages': [], 'python': platform.python_version(), 'platform': platform.system()}}
    if not identity.get('registered', True):
        body['worker_token'] = identity['worker_token']
    result = post('/api/worker/v1/register', body, identity['worker_token'] if identity.get('registered', True) else enrollment_token)
    identity['registered'] = True
    save_identity()
    print(f'Worker {identity["server_id"]} registered: {name}; registry/heartbeat only, executor disabled', flush=True)
    while True:
        try:
            result = post('/api/worker/v1/heartbeat', {'server_id': identity['server_id'], 'boot_id': boot}, identity['worker_token'])
            if once:
                return result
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
