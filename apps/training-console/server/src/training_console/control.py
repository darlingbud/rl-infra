"""Gateway-owned node and API-job registry. Does not discover remote processes."""
from datetime import datetime, timezone
import hashlib
import json
import re
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .preview.protocol import Problem, uuid_string as clip_uuid

STATUSES = ('queued', 'running', 'recovering', 'canceling', 'succeeded', 'validation_failed', 'failed', 'canceled')
TERMINAL = ('succeeded', 'validation_failed', 'failed', 'canceled')
SCHEDULING = ('enabled', 'draining', 'disabled', 'retired')


def require(condition, field, message):
    if not condition:
        raise Problem(422, 'INVALID_INPUT', message, field)


def uuid_string(value, field):
    try:
        return clip_uuid(value, field)
    except Problem as exc:
        raise Problem(422, 'INVALID_INPUT', exc.message, field) from exc


def stamp(seconds=None):
    return datetime.fromtimestamp(time.time() if seconds is None else seconds, timezone.utc).isoformat().replace('+00:00', 'Z')


def hash_token(token):
    return hashlib.sha256(token.encode()).hexdigest()


def identifier(value, name, limit=128):
    require(isinstance(value, str) and 0 < len(value.strip()) <= limit, name, f'Expected a non-empty string <= {limit} characters')
    return value


def counts(rows):
    result = {status: 0 for status in STATUSES}
    for row in rows:
        result[row['status']] += 1
    return {'total': len(rows), **result}


class ControlStore:
    def __init__(self, directory, settings):
        self.settings = settings
        self.directory = Path(directory)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(Path(directory) / 'control.sqlite3', check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS nodes (
                server_id TEXT PRIMARY KEY, name TEXT NOT NULL, boot_id TEXT NOT NULL,
                token_hash TEXT NOT NULL, scheduling TEXT NOT NULL, heartbeat REAL,
                capabilities TEXT NOT NULL, registered_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, action_id TEXT NOT NULL,
                trajectory_revision TEXT NOT NULL, attempt_id TEXT NOT NULL,
                action_version TEXT NOT NULL, server_id TEXT, status TEXT NOT NULL,
                stage TEXT NOT NULL, revision INTEGER NOT NULL, preview_id TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS jobs_source ON jobs(source_id, created_at);
            CREATE TABLE IF NOT EXISTS package_identities (
                job_id TEXT PRIMARY KEY, action_id TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS previews (
                preview_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, action_id TEXT NOT NULL,
                trajectory_revision TEXT NOT NULL, source_hash TEXT NOT NULL,
                payload TEXT NOT NULL, expires REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS idempotency (
                source_id TEXT NOT NULL, operation TEXT NOT NULL, key TEXT NOT NULL,
                request_hash TEXT NOT NULL, job_id TEXT NOT NULL,
                PRIMARY KEY(source_id, operation, key));
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY, expires REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
        mode = self.db.execute("SELECT value FROM metadata WHERE key='mode'").fetchone()
        if mode and mode['value'] != settings.mode:
            self.db.close()
            raise ValueError('Local demo and gateway must use different data directories')
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('mode', ?)", (settings.mode,))
        from .execution import ExecutionStore
        self.execution = ExecutionStore(self)
        from .delivery import Delivery
        self.delivery = Delivery(self)

    @contextmanager
    def transaction(self):
        with self.lock:
            outer = not self.db.in_transaction
            if outer:self.db.execute('BEGIN IMMEDIATE')
            try:
                yield
            except BaseException:
                if outer:self.db.rollback()
                raise
            else:
                if outer:self.db.commit()

    def close(self):
        with self.lock:
            self.db.close()

    def browser_session(self):
        token = secrets.token_urlsafe(32)
        with self.transaction():
            self.db.execute('DELETE FROM sessions WHERE expires<=?', (time.time(),))
            self.db.execute('INSERT INTO sessions VALUES (?, ?)', (hash_token(token), time.time() + 8*3600))
        return token

    def valid_session(self, token):
        with self.lock:
            return bool(self.db.execute('SELECT 1 FROM sessions WHERE token_hash=? AND expires>?',
                                        (hash_token(token), time.time())).fetchone())

    def node_auth(self, token, body):
        server = body.get('server_id')
        uuid_string(server, 'server_id')
        uuid_string(body.get('boot_id'), 'boot_id')
        with self.lock:
            row = self.db.execute('SELECT * FROM nodes WHERE server_id=?', (server,)).fetchone()
            if not row or not secrets.compare_digest(row['token_hash'], hash_token(token)):
                raise Problem(401, 'WORKER_UNAUTHORIZED', 'Invalid worker identity')
            if row['boot_id'] != body.get('boot_id'):
                raise Problem(409, 'BOOT_CHANGED', 'A different agent instance owns this node')
            if row['scheduling'] == 'retired':
                raise Problem(409, 'NODE_RETIRED', 'This node is retired')
            return dict(row)

    def register(self, body, token):
        name = identifier(body.get('display_name'), 'display_name')
        boot = uuid_string(body.get('boot_id'), 'boot_id')
        capabilities = body.get('capabilities', {})
        require(isinstance(capabilities, dict), 'capabilities', 'Expected a capability object')
        require(type(capabilities.get('executor_enabled', False)) is bool, 'capabilities.executor_enabled', 'Expected boolean')
        maximum = capabilities.get('max_concurrent_jobs', 1)
        require(type(maximum) is int and 1 <= maximum <= 16, 'max_concurrent_jobs', 'Expected 1..16 execution slots')
        require(not capabilities.get('executor_enabled') or self.settings.executor_enabled,
                'capabilities.executor_enabled', 'Gateway executor admission is disabled')
        require(len(json.dumps(capabilities)) <= 8192, 'capabilities', 'Capability report too large')
        server = body.get('server_id')
        if server is not None:
            uuid_string(server, 'server_id')
        with self.transaction():
            if server is not None:
                row = self.db.execute('SELECT * FROM nodes WHERE server_id=?', (server,)).fetchone()
                if row:
                    pending_token = body.get('worker_token', '')
                    retry_enrollment = (bool(self.settings.enrollment_token) and secrets.compare_digest(token, self.settings.enrollment_token)
                                        and isinstance(pending_token, str) and secrets.compare_digest(row['token_hash'], hash_token(pending_token)))
                    if not secrets.compare_digest(row['token_hash'], hash_token(token)) and not retry_enrollment:
                        raise Problem(401, 'WORKER_UNAUTHORIZED', 'Re-registration requires this node identity')
                    if row['scheduling'] == 'retired':
                        raise Problem(409, 'NODE_RETIRED', 'An administrator must reactivate this identity')
                    self.db.execute('UPDATE nodes SET name=?,boot_id=?,heartbeat=?,capabilities=? WHERE server_id=?',
                                    (name, boot, time.time(), json.dumps(capabilities), server))
                    return {'server_id': server, 'boot_id': boot, 'heartbeat_interval_s': 10}
            if not secrets.compare_digest(token, self.settings.enrollment_token) or not token:
                raise Problem(401, 'ENROLLMENT_REQUIRED', 'Use the enrollment credential to join a node')
            worker_token = body.get('worker_token')
            if server is not None:
                require(isinstance(worker_token, str) and len(worker_token) >= 32, 'worker_token', 'Client-generated identity needs a secret of at least 32 characters')
            else:
                server, worker_token = str(uuid4()), secrets.token_urlsafe(32)
            self.db.execute('INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                            (server, name, boot, hash_token(worker_token), 'enabled', time.time(),
                             json.dumps(capabilities), stamp()))
            result = {'server_id': server, 'boot_id': boot, 'heartbeat_interval_s': 10}
            if 'server_id' not in body:
                result['worker_token'] = worker_token
            return result

    def heartbeat(self, token, body):
        with self.transaction():
            self.execution.expire()
            node = self.node_auth(token, body)
            if 'gpu_available' in body:
                require(type(body['gpu_available']) is bool,'gpu_available','Expected boolean')
                capabilities=json.loads(node['capabilities']);capabilities['gpu_available']=body['gpu_available']
                self.db.execute('UPDATE nodes SET capabilities=? WHERE server_id=?',(json.dumps(capabilities),node['server_id']))
            if 'gpu_memory' in body:
                memory = body['gpu_memory']
                require(isinstance(memory, dict) and len(json.dumps(memory)) <= 8192, 'gpu_memory', 'Invalid GPU memory report')
                for field in ('total_mb', 'used_mb', 'free_mb'):
                    require(memory.get(field) is None or (type(memory[field]) is int and memory[field] >= 0), 'gpu_memory', 'Expected nonnegative MiB')
                tasks = memory.get('tasks', [])
                require(isinstance(tasks,list) and len(tasks) <= 16, 'gpu_memory.tasks', 'Invalid task memory report')
                for task in tasks:
                    require(isinstance(task,dict), 'gpu_memory.tasks', 'Expected a task object')
                    uuid_string(task.get('job_id'), 'job_id')
                    value = task.get('used_mb')
                    require(value is None or (type(value) is int and value >= 0), 'gpu_memory.tasks', 'Invalid task memory')
                capabilities = json.loads(self.db.execute('SELECT capabilities FROM nodes WHERE server_id=?',(node['server_id'],)).fetchone()[0])
                capabilities['gpu_memory'] = memory
                self.db.execute('UPDATE nodes SET capabilities=? WHERE server_id=?',(json.dumps(capabilities),node['server_id']))
            self.db.execute('UPDATE nodes SET heartbeat=? WHERE server_id=?', (time.time(), node['server_id']))
            return {'server_id': node['server_id'], 'scheduling_status': node['scheduling'],
                    'heartbeat_at': stamp(), 'executor_enabled': self.settings.executor_enabled,
                    'max_concurrent_jobs': self.concurrency_limit(node['server_id'], json.loads(node['capabilities']).get('max_concurrent_jobs',1))}

    def concurrency_limit(self, server_id, maximum):
        row = self.db.execute('SELECT value FROM metadata WHERE key=?', ('concurrency:'+server_id,)).fetchone()
        return min(int(row['value']), maximum) if row else maximum

    def set_concurrency(self, server_id, limit):
        require(type(limit) is int and 1 <= limit <= 16, 'max_concurrent_jobs', 'Expected 1..16 jobs')
        with self.transaction():
            row = self.db.execute('SELECT capabilities FROM nodes WHERE server_id=?',(server_id,)).fetchone()
            if not row:
                raise Problem(404,'NODE_NOT_FOUND','Unknown registered node')
            maximum = json.loads(row['capabilities']).get('max_concurrent_jobs',1)
            require(limit <= maximum, 'max_concurrent_jobs', 'Worker upgrade/configuration required for this capacity')
            self.db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', ('concurrency:'+server_id, str(limit)))
            return {'server_id':server_id,'max_concurrent_jobs':limit}

    def set_scheduling(self, server_id, status):
        require(status in SCHEDULING, 'scheduling_status', 'Unknown scheduling state')
        with self.transaction():
            row = self.db.execute('SELECT * FROM nodes WHERE server_id=?', (server_id,)).fetchone()
            if not row:
                raise Problem(404, 'NODE_NOT_FOUND', 'Unknown registered node')
            if status == 'retired' and self.db.execute(
                    "SELECT 1 FROM jobs WHERE server_id=? AND status NOT IN ('succeeded','validation_failed','failed','canceled')",
                    (server_id,)).fetchone():
                raise Problem(409, 'ACTIVE_JOBS', 'Drain this node and resolve its active jobs before retirement')
            self.db.execute('UPDATE nodes SET scheduling=? WHERE server_id=?', (status, server_id))
            return {'server_id': server_id, 'scheduling_status': status}

    def save_preview(self, source, action, revision, digest, payload):
        with self.transaction():
            prior = self.db.execute('SELECT source_hash FROM previews WHERE source_id=? AND action_id=? AND trajectory_revision=? LIMIT 1',
                                    (source, action, revision)).fetchone()
            if prior and prior['source_hash'] != digest:
                raise Problem(409, 'TRAJECTORY_REVISION_CONFLICT', 'An immutable trajectory revision cannot change its bytes')
            preview = str(uuid4())
            expires = time.time() + 1800
            payload = {**payload, 'preview_id': preview, 'expires_at': stamp(expires)}
            self.db.execute('INSERT INTO previews VALUES (?, ?, ?, ?, ?, ?, ?)',
                            (preview, source, action, revision, digest, json.dumps(payload), expires))
            return payload

    def create_job(self, source, action, body, key, public_url):
        identifier(action, 'action_id')
        identifier(key, 'Idempotency-Key', 200)
        preview_id = body.get('preview_id')
        uuid_string(preview_id, 'preview_id')
        require(set(body) == {'preview_id'}, '$', 'Only a frozen preview_id is accepted')
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        operation = 'create:' + action
        with self.transaction():
            old = self.db.execute('SELECT * FROM idempotency WHERE source_id=? AND operation=? AND key=?', (source, operation, key)).fetchone()
            if old:
                if old['request_hash'] != digest:
                    raise Problem(409, 'IDEMPOTENCY_CONFLICT', 'Key was used for different input')
                return self.job(old['job_id'], source, public_url) | {'deduplicated': True}
            preview = self.db.execute('SELECT * FROM previews WHERE preview_id=? AND source_id=? AND action_id=?',
                                      (preview_id, source, action)).fetchone()
            if not preview:
                raise Problem(404, 'PREVIEW_NOT_FOUND', 'Unknown frozen configuration preview')
            if preview['expires'] <= time.time():
                raise Problem(409, 'PREVIEW_EXPIRED', 'Create another configuration preview')
            active = self.db.execute("SELECT job_id FROM jobs WHERE source_id=? AND action_id=? AND trajectory_revision=? AND status NOT IN ('succeeded','validation_failed','failed','canceled')",
                                     (source, action, preview['trajectory_revision'])).fetchone()
            if active:
                job = active['job_id']
            else:
                package_id = action if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', action) else \
                    'action-'+hashlib.sha256((source+'\0'+action).encode()).hexdigest()[:32]
                from .motion_assets import archive_motion
                frozen = json.loads(preview['payload'])
                asset = archive_motion(self.directory, self.settings, source, action,
                                       preview['trajectory_revision'], frozen)
                if asset is not None:
                    frozen['motion_asset'] = asset
                    self.db.execute('UPDATE previews SET payload=? WHERE preview_id=?',
                                    (json.dumps(frozen), preview_id))
                from .package_version import package_version
                version = package_version(frozen.get('summary', {}).get('iterations', 7000), time.time())
                job, attempt = str(uuid4()), str(uuid4())
                self.db.execute('INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, 1, ?, ?, ?)',
                                (job, source, action, preview['trajectory_revision'], attempt, version,
                                 'queued', 'queued', preview_id, stamp(), stamp()))
                self.db.execute('INSERT INTO package_identities VALUES (?, ?)', (job, package_id))
            self.db.execute('INSERT INTO idempotency VALUES (?, ?, ?, ?, ?)', (source, operation, key, digest, job))
            return self.job(job, source, public_url) | {'deduplicated': bool(active)}

    def package_action_id(self, job):
        identity = self.db.execute('SELECT action_id FROM package_identities WHERE job_id=?',
                                   (job['job_id'],)).fetchone()
        if identity:
            return identity['action_id']
        # Historical jobs and retries retain the identity used by their original artifacts.
        return 'action-'+hashlib.sha256((job['source_id']+'\0'+job['action_id']).encode()).hexdigest()[:32]

    def job(self, job, source, public_url):
        with self.lock:
            row = self.db.execute('SELECT * FROM jobs WHERE job_id=? AND source_id=?', (job, source)).fetchone()
            if not row:
                raise Problem(404, 'JOB_NOT_FOUND', 'Unknown API-submitted job')
            result = dict(row)
            preview = self.db.execute('SELECT payload FROM previews WHERE preview_id=?', (row['preview_id'],)).fetchone()
            frozen = json.loads(preview['payload']) if preview else {}
            result['training_server_id'] = result.pop('server_id')
            result['gpu_memory_used_mb'] = None
            if result['training_server_id'] and result['status'] not in TERMINAL and result['stage'] != 'done':
                node = self.db.execute('SELECT heartbeat,capabilities FROM nodes WHERE server_id=?',(result['training_server_id'],)).fetchone()
                if node and node['heartbeat'] and time.time()-node['heartbeat'] <= self.settings.heartbeat_timeout_s:
                    tasks = json.loads(node['capabilities']).get('gpu_memory',{}).get('tasks',[])
                    result['gpu_memory_used_mb'] = next((task.get('used_mb') for task in tasks if task['job_id']==job),None)
            result['detail_url'] = public_url.rstrip('/') + '/#training-jobs/' + job
            result['preview_url'] = None
            result['preview_available'] = False
            result['config_hash'] = frozen.get('config_hash')
            result['resolved_config'] = frozen.get('resolved_config', {})
            result['summary'] = frozen.get('summary', {})
            for field in ('code_revision','trajectory_sha256','template_version','template_id','conversion','input_id','robot_asset_sha256','motion_asset'):
                result[field]=frozen.get(field)
            result['run_id']=(frozen.get('resolved_config',{}).get('name','mimic')+'/'+row['attempt_id']) if row['server_id'] else None
            result['package_action_id']=self.package_action_id(row)
            result['progress'] = {'iteration': None, 'completed_iterations': 0,
                                  'total_iterations': frozen.get('summary', {}).get('iterations', 7000)}
            result.update(validation_status='pending', delivery_status='pending', heartbeat_at=None, error=None, artifacts=[])
            result['executor_enabled'] = self.settings.executor_enabled
            result['queue_reason'] = '等待空闲 GPU 节点领取' if self.settings.executor_enabled else '训练执行器尚未启用；任务仅持久化排队'
            if result['status']!='queued':result['queue_reason']='训练计算完成，等待动作端导入确认' if result['stage']=='done' else ''
            result.update(self.execution.snapshot(job, public_url))
            if self.settings.executor_enabled:
                result['preview_url']=result['detail_url']+'/preview'
                result['preview_available']=True
            return result

    def jobs(self, source, public_url, *, server=None, status=None, stage=None, limit=20, cursor=0, action=None):
        require(type(limit) is int and 1 <= limit <= 100 and type(cursor) is int and cursor >= 0, 'pagination', 'Invalid limit or cursor')
        if status is not None:
            require(status in STATUSES, 'status', 'Unknown status')
        query, args = ['source_id=?'], [source]
        for field, value in (('server_id', server), ('status', status), ('stage', stage), ('action_id', action)):
            if value is not None:
                query.append(field + '=?'); args.append(value)
        with self.lock:
            rows = self.db.execute('SELECT job_id FROM jobs WHERE ' + ' AND '.join(query) + ' ORDER BY created_at DESC,job_id LIMIT ? OFFSET ?',
                                   [*args, limit + 1, cursor]).fetchall()
            return {'items': [self.job(row['job_id'], source, public_url) for row in rows[:limit]],
                    'next_cursor': str(cursor + limit) if len(rows) > limit else None}

    def servers(self, source, include_retired=False):
        with self.lock:
            rows = self.db.execute('SELECT * FROM nodes ORDER BY registered_at,server_id').fetchall()
            jobs = [dict(row) for row in self.db.execute('SELECT * FROM jobs WHERE source_id=?', (source,)).fetchall()]
            nodes, retired_jobs = [], []
            for row in rows:
                assigned = [j for j in jobs if j['server_id'] == row['server_id']]
                if row['scheduling'] == 'retired' and not include_retired:
                    retired_jobs.extend(assigned); continue
                online = row['heartbeat'] is not None and time.time() - row['heartbeat'] <= self.settings.heartbeat_timeout_s
                capabilities = json.loads(row['capabilities'])
                nodes.append({'server_id': row['server_id'], 'display_name': row['name'],
                              'worker_status': ('online' if online else 'offline') if row['heartbeat'] else 'unknown',
                              'scheduling_status': row['scheduling'], 'heartbeat_at': stamp(row['heartbeat']) if row['heartbeat'] else None,
                              'capabilities': capabilities, 'counts': counts(assigned),
                              'max_concurrent_jobs': self.concurrency_limit(row['server_id'],capabilities.get('max_concurrent_jobs',1)),
                              'active_execution_count': sum(j['status'] not in TERMINAL and j['status']!='queued' and j['stage']!='done' for j in assigned),
                              'training_running': sum(j['status'] == 'running' and j['stage'] == 'training' for j in assigned)})
            return {'gateway': {'display_name': self.settings.gateway_name, 'url': self.settings.public_url, 'role': 'control_plane'},
                    'registered_server_count': sum(r['scheduling'] != 'retired' for r in rows),
                    'online_server_count': sum(n['worker_status'] == 'online' and n['scheduling_status'] != 'retired' for n in nodes),
                    'schedulable_server_count': sum(n['worker_status'] == 'online' and n['scheduling_status'] == 'enabled' and
                                                   n['capabilities'].get('executor_enabled') is True and n['capabilities'].get('gpu_available',False) and n['active_execution_count'] < n['max_concurrent_jobs'] for n in nodes),
                    'servers': nodes, 'global_counts': counts(jobs),
                    'unassigned_counts': counts([j for j in jobs if j['server_id'] is None]),
                    'retired_counts': counts(retired_jobs), 'as_of': stamp(), 'executor_enabled': self.settings.executor_enabled}
