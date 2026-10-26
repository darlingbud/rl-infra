"""Independent local preview or authenticated fixed-gateway control service."""
import hashlib
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import socket
import secrets
from http.cookies import SimpleCookie
from urllib.parse import urlsplit, unquote, parse_qs

from .preview.assets import ASSET, ASSET_ID, MODEL
from .preview.demo import make_clip
from .preview.protocol import MAX_BYTES, Problem, decode
from .preview.store import ClipStore
from .settings import Settings
from .control import ControlStore
from .adapters.motions import MotionIntake

APP_ROOT = Path(__file__).resolve().parents[3]
PREFIX = '/api/integrations/v1'
JOB_ROUTE = re.compile(r'^' + PREFIX + r'/training-jobs/([0-9a-f-]{36})(/.*)$')


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()


def create_server(*, port=8370, host='127.0.0.1', directory=None, settings=None):
    address = f'[{host}]' if ':' in host else host
    settings = settings or Settings(host=host, port=port, public_url=f'http://{address}:{port}')
    settings.validate()
    if settings.mode == 'local' and host not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('The unauthenticated prototype only supports loopback addresses')
    store = ClipStore(directory or APP_ROOT.parents[1] / 'outputs' / 'training-console' / settings.mode)
    try:
        control = ControlStore(store.directory, settings)
    except Exception:
        store.close()
        raise
    intake = MotionIntake(store.directory, settings, control)
    ui = APP_ROOT / 'ui'

    class Handler(BaseHTTPRequestHandler):
        # HTTP/1.0 closes each request: malformed or rejected bodies cannot poison a reused connection.
        server_version = 'TrainingConsole/0.3'

        def log_message(self, *args):
            pass

        def response(self, status, body=b'', content_type='application/json; charset=utf-8', etag=None, headers=None):
            if not isinstance(body, bytes):
                body = encoded(body)
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'self'")
            if etag:
                self.send_header('ETag', etag)
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            if self.command != 'HEAD':
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def cache_response(self, body, content_type='application/json; charset=utf-8', digest=None):
            tag = '"' + (digest or hashlib.sha256(body).hexdigest()) + '"'
            if self.headers.get('If-None-Match') == tag:
                self.response(304, b'', content_type, tag)
            else:
                self.response(200, body, content_type, tag)

        def read_body(self):
            if self.headers.get('Transfer-Encoding'):
                raise Problem(400, 'INVALID_LENGTH', 'Chunked uploads are not supported')
            try:
                length = int(self.headers.get('Content-Length', '-1'))
            except ValueError:
                length = -1
            if length < 0:
                raise Problem(411, 'LENGTH_REQUIRED', 'Content-Length required')
            if length > MAX_BYTES:
                raise Problem(413, 'CLIP_TOO_LARGE', 'JSON exceeds 32 MiB')
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                raise Problem(415, 'JSON_REQUIRED', 'Use application/json')
            self.connection.settimeout(10)
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise Problem(400, 'INCOMPLETE_UPLOAD', 'Incomplete JSON body')
            return raw

        def dispatch(self):
            try:
                host_header = self.headers.get('Host', '')
                hostname = urlsplit('http://' + host_header).hostname
                if hostname not in settings.allowed_hosts:
                    raise Problem(403, 'HOST_REJECTED', 'Host is not in the gateway allowlist')
                if self.command in ('POST', 'PUT'):
                    origin = self.headers.get('Origin')
                    if (self.headers.get('Sec-Fetch-Site') == 'cross-site' or
                            (origin and urlsplit(origin).netloc != host_header)):
                        raise Problem(403, 'ORIGIN_REJECTED', 'Cross-origin mutations are not allowed')
                path = unquote(urlsplit(self.path).path)
                self.query = parse_qs(urlsplit(self.path).query)
                self.role = 'admin' if settings.mode == 'local' else None
                if path.startswith('/api/worker/v1/'):
                    self.role = 'worker'
                elif path.startswith('/api/') and path not in ('/api/session', '/api/session/login'):
                    self.authorize()
                if settings.mode == 'gateway' and path.startswith('/api/local/'):
                    raise Problem(404, 'LOCAL_ONLY', 'Demo endpoints are disabled on the gateway')
                if self.command in ('GET', 'HEAD'):
                    return self.get(path)
                return self.mutate(path)
            except Problem as exc:
                self.response(exc.status, exc.payload())
            except (TimeoutError, socket.timeout):
                self.response(408, {'error': {'code': 'UPLOAD_TIMEOUT', 'message': 'Upload timed out'}})
            except Exception:
                import traceback
                traceback.print_exc()
                self.response(500, {'error': {'code': 'INTERNAL_ERROR', 'message': 'See local server log'}})

        def bearer(self):
            value = self.headers.get('Authorization', '')
            return value[7:] if value.startswith('Bearer ') else ''

        def authorize(self):
            if settings.mode == 'local':
                return
            token = self.bearer()
            cookie = SimpleCookie()
            try:
                cookie.load(self.headers.get('Cookie', ''))
                session = cookie['console_session'].value if 'console_session' in cookie else ''
            except Exception:
                session = ''
            if (token and secrets.compare_digest(token, settings.admin_token)) or (session and control.valid_session(session)):
                self.role = 'admin'
            elif token and secrets.compare_digest(token, settings.integration_token):
                self.role = 'integration'
            else:
                raise Problem(401, 'AUTH_REQUIRED', 'Sign in or supply an integration credential')

        def admin(self):
            if self.role != 'admin':
                raise Problem(403, 'ADMIN_REQUIRED', 'Node management requires an administrator session')

        def number(self, name, default):
            try:
                return int(self.query.get(name, [str(default)])[0])
            except ValueError:
                raise Problem(422, 'INVALID_QUERY', 'Invalid integer query parameter: ' + name)

        def get(self, path):
            if path == '/api/session':
                authenticated = settings.mode == 'local'
                if not authenticated:
                    try:
                        self.authorize(); authenticated = True
                    except Problem:
                        pass
                return self.response(200, {'mode': settings.mode, 'authenticated': authenticated,
                                           'gateway_url': settings.public_url, 'executor_enabled': settings.executor_enabled})
            if path == PREFIX + '/servers':
                return self.response(200, control.servers(settings.source_id, self.query.get('include_retired') == ['true']))
            if path == PREFIX + '/training-jobs':
                return self.response(200, control.jobs(settings.source_id, settings.public_url,
                    server=self.query.get('server_id', [None])[0], status=self.query.get('status', [None])[0],
                    stage=self.query.get('stage', [None])[0], limit=self.number('limit', 20), cursor=self.number('cursor', 0)))
            action_list = re.fullmatch(re.escape(PREFIX) + r'/actions/([^/]+)/training-jobs', path)
            if action_list:
                return self.response(200, control.jobs(settings.source_id, settings.public_url,
                    action=action_list[1], limit=self.number('limit', 20), cursor=self.number('cursor', 0)))
            job_detail = re.fullmatch(re.escape(PREFIX) + r'/training-jobs/([0-9a-f-]{36})', path)
            if job_detail:
                return self.response(200, control.job(job_detail[1], settings.source_id, settings.public_url))
            if path == '/api/local/session':
                session = store.session()
                return self.response(200, {'job_id': session['job_id'], 'attempt_id': session['attempt_id'],
                                           'local_only': True, 'asset': ASSET})
            if path == PREFIX + '/preview-assets/' + ASSET_ID:
                return self.cache_response(encoded(ASSET))
            if path == ASSET['model_url']:
                return self.cache_response(MODEL, 'model/gltf-binary', ASSET['sha256'])
            match = JOB_ROUTE.fullmatch(path)
            if match:
                job, rest = match.groups()
                if rest == '/logs':
                    control.job(job, settings.source_id, settings.public_url)
                    return self.response(200, control.execution.read_logs(job, self.number('cursor', 0), self.number('limit', 200)))
                if rest in ('/artifacts','/delivery-event'):
                    formal=control.job(job,settings.source_id,settings.public_url)
                    return self.response(200,{'items':formal['artifacts']} if rest=='/artifacts' else control.delivery.event(job))
                artifact = re.fullmatch(r'/artifacts/([0-9a-f-]{36})', rest)
                if artifact:
                    control.job(job, settings.source_id, settings.public_url)
                    target, metadata = control.execution.artifact_file(job, artifact[1])
                    # Chunked uploads are bounded; downloads stream without loading a video in RAM.
                    start,end=0,metadata['size']-1
                    partial=self.headers.get('Range')
                    if partial:
                        bounds=re.fullmatch(r'bytes=(\d{0,20})-(\d{0,20})',partial)
                        if bounds and any(bounds.groups()):
                            left,right=bounds.groups()
                            if left:start=int(left);end=min(end,int(right)) if right else end
                            else:start=max(0,metadata['size']-int(right))
                        else:start=metadata['size']
                        if start>end or start>=metadata['size']:
                            return self.response(416,headers={'Content-Range':'bytes */'+str(metadata['size'])})
                    length=end-start+1
                    self.send_response(206 if partial else 200)
                    self.send_header('Content-Type', 'video/mp4' if metadata['name'].endswith('.mp4') else 'application/octet-stream')
                    self.send_header('Content-Length', str(length))
                    self.send_header('Accept-Ranges','bytes')
                    if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{metadata["size"]}')
                    disposition='inline' if metadata['name'].endswith('.mp4') else 'attachment'
                    self.send_header('Content-Disposition', disposition+'; filename="' + metadata['name'] + '"')
                    self.end_headers()
                    if self.command != 'HEAD':
                        with target.open('rb') as source:
                            source.seek(start)
                            while length:
                                chunk=source.read(min(length,1024*1024))
                                if not chunk:break
                                self.wfile.write(chunk);length-=len(chunk)
                    return
                if settings.mode == 'gateway':
                    formal=control.job(job,settings.source_id,settings.public_url)
                    store.ensure_job(job,formal['attempt_id'])
                job, rest = match.groups()
                if rest == '/preview/latest':
                    return self.cache_response(encoded(store.latest(job)))
                clip = re.fullmatch(r'/attempts/([0-9a-f-]{36})/preview/clips/([0-9a-f-]{36})', rest)
                if clip:
                    body, digest = store.read(job, *clip.groups())
                    return self.cache_response(body, digest=digest)
            if path == '/' or path == '/servers' or path.startswith('/src/') or path == '/styles.css':
                target = (ui / ('index.html' if path in ('/', '/servers') else path.lstrip('/'))).resolve()
                if target.is_relative_to(ui.resolve()) and target.is_file():
                    mime = {'.js': 'text/javascript; charset=utf-8', '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8'}.get(target.suffix, mimetypes.guess_type(target.name)[0] or 'application/octet-stream')
                    return self.response(200, target.read_bytes(), mime)
            raise Problem(404, 'NOT_FOUND', 'Unknown route')

        def mutate(self, path):
            raw = self.read_body()
            if path == '/api/session/login' and self.command == 'POST':
                body = decode(raw)
                if settings.mode != 'gateway' or not isinstance(body.get('token'), str) or not secrets.compare_digest(body['token'], settings.admin_token):
                    raise Problem(401, 'LOGIN_FAILED', 'Invalid administrator credential')
                token = control.browser_session()
                cookie = 'console_session=' + token + '; HttpOnly; SameSite=Strict; Path=/; Max-Age=28800'
                if settings.public_url.startswith('https://'):
                    cookie += '; Secure'
                return self.response(200, {'authenticated': True}, headers={'Set-Cookie': cookie})
            if path.startswith('/api/worker/v1/') and self.command == 'POST':
                body = decode(raw)
                if path == '/api/worker/v1/register':
                    return self.response(200, control.register(body, self.bearer()))
                if path == '/api/worker/v1/heartbeat':
                    return self.response(200, control.heartbeat(self.bearer(), body))
                if path == '/api/worker/v1/clip':
                    control.execution.owned(self.bearer(),body)
                    clip=body.get('clip',{})
                    store.ensure_job(body['job_id'],body['attempt_id'])
                    status,result=store.publish(encoded(clip),body['job_id'],body['attempt_id'],clip.get('epoch'),training=True)
                    return self.response(status,result)
                operation = path.removeprefix('/api/worker/v1/')
                if operation in ('claim', 'input', 'report', 'logs', 'artifact','reconcile'):
                    result=getattr(control.execution, operation)(self.bearer(), body)
                    if operation=='report':
                        store.ensure_job(body['job_id'],body['attempt_id'])
                        result['watching']=store.subscribers(body['job_id'])>0
                        if body.get('stage')=='done' or body.get('status') in ('failed','canceled'):
                            store.finish(body['job_id'],body['attempt_id'])
                    return self.response(200, result)
                raise Problem(404, 'NOT_FOUND', 'Unknown worker operation')
            node_capacity = re.fullmatch(re.escape(PREFIX) + r'/servers/([0-9a-f-]{36})/concurrency', path)
            if node_capacity and self.command == 'POST':
                self.admin()
                return self.response(200, control.set_concurrency(node_capacity[1], decode(raw).get('max_concurrent_jobs')))
            node_state = re.fullmatch(re.escape(PREFIX) + r'/servers/([0-9a-f-]{36})/scheduling', path)
            if node_state and self.command == 'POST':
                self.admin()
                return self.response(200, control.set_scheduling(node_state[1], decode(raw).get('scheduling_status')))
            cancel = re.fullmatch(re.escape(PREFIX) + r'/training-jobs/([0-9a-f-]{36})/cancel', path)
            if cancel:
                return self.response(202,control.execution.mutate('cancel',cancel[1],settings.source_id,decode(raw),self.headers.get('Idempotency-Key')))
            retry = re.fullmatch(re.escape(PREFIX)+r'/training-jobs/([0-9a-f-]{36})/retry',path)
            if retry:
                return self.response(202,control.execution.mutate('retry',retry[1],settings.source_id,decode(raw),self.headers.get('Idempotency-Key')))
            ack=re.fullmatch(re.escape(PREFIX)+r'/training-jobs/([0-9a-f-]{36})/delivery-ack',path)
            if ack:
                return self.response(200,control.delivery.ack(ack[1],settings.source_id,decode(raw)))
            preview_route = re.fullmatch(re.escape(PREFIX) + r'/actions/([^/]+)/training-preview', path)
            if preview_route and self.command == 'POST':
                return self.response(201, intake.prepare(settings.source_id, preview_route[1], decode(raw)))
            create_route = re.fullmatch(re.escape(PREFIX) + r'/actions/([^/]+)/training-jobs', path)
            if create_route and self.command == 'POST':
                return self.response(202, control.create_job(settings.source_id, create_route[1], decode(raw),
                                                           self.headers.get('Idempotency-Key'), settings.public_url))
            match = JOB_ROUTE.fullmatch(path)
            if settings.mode == 'gateway' and match:
                job, rest=match.groups()
                formal=control.job(job,settings.source_id,settings.public_url)
                store.ensure_job(job,formal['attempt_id'])
                if self.command!='POST' or '/preview/subscriptions' not in rest:
                    raise Problem(403,'WORKER_REQUIRED','Training clips require worker lease ownership')
            if self.command == 'PUT' and match:
                job, rest = match.groups()
                route = re.fullmatch(r'/attempts/([0-9a-f-]{36})/preview/clips/(\d+)', rest)
                if route:
                    attempt, epoch = route.groups()
                    status, result = store.publish(raw, job, attempt, int(epoch))
                    return self.response(status, result)
            body = decode(raw)
            if self.command == 'POST' and match:
                job, rest = match.groups()
                if rest == '/preview/subscriptions':
                    return self.response(201, store.subscribe(job))
                route = re.fullmatch(r'/preview/subscriptions/([0-9a-f-]{36})/renew', rest)
                if route:
                    return self.response(200, store.subscribe(job, route.group(1)))
            if self.command == 'POST' and path.startswith('/api/local/'):
                session = store.session()
                job, attempt = session['job_id'], session['attempt_id']
                if body.get('expected_attempt_id') != attempt:
                    raise Problem(409, 'ATTEMPT_CHANGED', 'Refresh the current attempt before publishing')
                if path == '/api/local/demo':
                    clip = make_clip(job, attempt, epoch=body.get('epoch', 0), steps=body.get('steps', 24), reset_at=body.get('reset_at'))
                    status, result = store.publish(encoded(clip), job, attempt, clip['epoch'])
                    return self.response(status, result)
                if path == '/api/local/restart':
                    return self.response(200, store.restart(job, attempt))
                if path == '/api/local/finish':
                    return self.response(200, store.finish(job, attempt))
            raise Problem(404, 'NOT_FOUND', 'Unknown route')

        do_GET = dispatch
        do_HEAD = dispatch
        do_POST = dispatch
        do_PUT = dispatch

    class PreviewServer(ThreadingHTTPServer):
        daemon_threads = True

        def server_close(self):
            if hasattr(self,'delivery_stop'):self.delivery_stop.set()
            if getattr(self,'delivery_thread',None):self.delivery_thread.join(timeout=12)
            super().server_close()
            store.close()
            control.close()

    if host == '::1':
        PreviewServer.address_family = socket.AF_INET6
    try:
        server = PreviewServer((host, port), Handler)
        import threading
        server.delivery_stop=threading.Event()
        def delivery_loop():
            while not server.delivery_stop.wait(2):
                try:control.delivery.dispatch()
                except Exception:
                    import traceback
                    traceback.print_exc()
        if settings.callback_url:
            server.delivery_thread=threading.Thread(target=delivery_loop,daemon=True)
            server.delivery_thread.start()
    except Exception:
        store.close()
        control.close()
        raise
    server.store = store
    server.control = control
    server.settings = settings
    return server
