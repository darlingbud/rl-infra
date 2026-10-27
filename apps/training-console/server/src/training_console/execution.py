"""Transactional worker ownership. Expired work is quarantined, never reassigned."""
import base64
import hashlib
import json
from pathlib import Path
import secrets
import time
from uuid import uuid4

from .control import require, stamp, TERMINAL
from .preview.protocol import Problem

STAGES = ('preflight', 'training', 'exporting', 'validating', 'packaging', 'uploading', 'done')


class ExecutionStore:
    def __init__(self, control):
        self.c = control
        self.directory = Path(control.db.execute('PRAGMA database_list').fetchone()[2]).parent
        control.db.executescript('''
          CREATE TABLE IF NOT EXISTS executions (
            job_id TEXT PRIMARY KEY, lease TEXT NOT NULL, boot_id TEXT NOT NULL,
            heartbeat REAL NOT NULL, payload TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS job_logs (
            job_id TEXT NOT NULL, seq INTEGER NOT NULL, stage TEXT NOT NULL, text TEXT NOT NULL,
            PRIMARY KEY(job_id, seq));
          CREATE TABLE IF NOT EXISTS artifacts (
            artifact_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, name TEXT NOT NULL,
            sha256 TEXT NOT NULL, size INTEGER NOT NULL, complete INTEGER NOT NULL,
            UNIQUE(job_id,name));
          CREATE TABLE IF NOT EXISTS mutation_keys (
            source_id TEXT NOT NULL,operation TEXT NOT NULL,key TEXT NOT NULL,
            digest TEXT NOT NULL,result TEXT NOT NULL,PRIMARY KEY(source_id,operation,key));
        ''')
        if 'slot_id' not in {row['name'] for row in control.db.execute('PRAGMA table_info(executions)')}:
            control.db.execute('ALTER TABLE executions ADD COLUMN slot_id INTEGER NOT NULL DEFAULT 0')

    def expire(self):
        self.c.db.execute("UPDATE jobs SET status='recovering' WHERE status='running' AND stage!='done' AND job_id IN "
                          "(SELECT job_id FROM executions WHERE heartbeat<?)", (time.time()-60,))

    def claim(self, token, body):
        with self.c.transaction():
            node = self.c.node_auth(token, body)
            self.expire()
            capabilities = json.loads(node['capabilities'])
            maximum = capabilities.get('max_concurrent_jobs', 1)
            slot = body.get('slot_id', 0)
            require(type(slot) is int and 0 <= slot < maximum, 'slot_id', 'Invalid execution slot')
            active = self.c.db.execute("SELECT j.*, e.boot_id AS execution_boot, e.slot_id FROM jobs j LEFT JOIN executions e USING(job_id) WHERE j.server_id=? AND j.stage!='done' AND j.status NOT IN ('queued','succeeded','validation_failed','failed','canceled')", (node['server_id'],)).fetchall()
            if any(row['execution_boot'] != body['boot_id'] for row in active):
                return {'assignment': None, 'blocked_reason': 'Earlier execution needs administrator reconciliation; no duplicate launch'}
            for row in active:
                if row['slot_id'] == slot:
                    lease = self.c.db.execute('SELECT * FROM executions WHERE job_id=?', (row['job_id'],)).fetchone()
                    return self.assignment(row, lease)
            limit = self.c.concurrency_limit(node['server_id'], maximum)
            if slot >= limit or len(active) >= limit:
                return {'assignment': None}
            if not self.c.settings.executor_enabled or node['scheduling'] != 'enabled' or not capabilities.get('executor_enabled'):
                return {'assignment': None}
            require(body.get('gpu_available') is True, 'gpu_available', 'Claim only an idle configured GPU')
            row = self.c.db.execute("SELECT * FROM jobs WHERE status='queued' AND (server_id IS NULL OR server_id=?) ORDER BY created_at,job_id LIMIT 1",(node['server_id'],)).fetchone()
            if not row:
                return {'assignment': None}
            lease = secrets.token_urlsafe(32)
            previous=self.c.db.execute('SELECT payload FROM executions WHERE job_id=?',(row['job_id'],)).fetchone()
            payload = json.loads(previous[0]) if previous else {'progress': {}, 'validation_status': 'pending', 'delivery_status': 'pending'}
            payload['error']=None
            self.c.db.execute('INSERT OR REPLACE INTO executions (job_id,lease,boot_id,heartbeat,payload,slot_id) VALUES (?,?,?,?,?,?)', (row['job_id'], lease, body['boot_id'], time.time(), json.dumps(payload), slot))
            self.c.db.execute("UPDATE jobs SET server_id=?,status='running',stage='preflight',revision=revision+1,updated_at=? WHERE job_id=?", (node['server_id'],stamp(),row['job_id']))
            row = self.c.db.execute('SELECT * FROM jobs WHERE job_id=?', (row['job_id'],)).fetchone()
            return self.assignment(row, {'lease': lease})

    def assignment(self, job, lease):
        preview = json.loads(self.c.db.execute('SELECT payload FROM previews WHERE preview_id=?', (job['preview_id'],)).fetchone()[0])
        return {'assignment': {'job_id':job['job_id'], 'attempt_id':job['attempt_id'], 'lease':lease['lease'],
                'action_id':job['action_id'], 'action_version':job['action_version'],
                'package_action_id':'action-'+hashlib.sha256((job['source_id']+'\0'+job['action_id']).encode()).hexdigest()[:32], 'preview':preview}}

    def owned(self, token, body):
        node = self.c.node_auth(token, body)
        job = self.c.db.execute('SELECT * FROM jobs WHERE job_id=?', (body.get('job_id'),)).fetchone()
        lease = self.c.db.execute('SELECT * FROM executions WHERE job_id=?', (body.get('job_id'),)).fetchone()
        if (not job or not lease or job['server_id'] != node['server_id'] or job['attempt_id'] != body.get('attempt_id')
                or lease['boot_id'] != body['boot_id'] or not secrets.compare_digest(lease['lease'],str(body.get('lease','')))):
            raise Problem(409,'LEASE_CHANGED','Execution ownership changed')
        if job['status'] in TERMINAL:
            raise Problem(409,'JOB_FINISHED','Execution is already terminal')
        return job,lease

    def reconcile(self,token,body):
        with self.c.transaction():
            node=self.c.node_auth(token,body)
            row=self.c.db.execute('SELECT j.*,e.lease,e.boot_id FROM jobs j JOIN executions e USING(job_id) WHERE j.job_id=?',(body.get('job_id'),)).fetchone()
            require(row and row['server_id']==node['server_id'] and row['attempt_id']==body.get('attempt_id')
                    and secrets.compare_digest(row['lease'],str(body.get('lease',''))),'lease','Unknown previous execution')
            require(row['boot_id']!=body['boot_id'] and body.get('previous_execution_stopped') is True,'boot_id','Reconciliation requires a restarted agent and confirmed process absence')
            if row['status'] in TERMINAL or row['stage']=='done':return {'accepted':True}
            payload=json.loads(self.c.db.execute('SELECT payload FROM executions WHERE job_id=?',(row['job_id'],)).fetchone()[0])
            payload['error']={'code':'WORKER_RESTARTED','message':'执行节点重启，已确认旧子进程停止；保留本地检查点和日志，等待显式重试','stage':row['stage'],'retryable':True}
            stage='exporting' if row['stage']=='training' and body.get('training_completed') is True else row['stage']
            self.c.db.execute('UPDATE executions SET payload=? WHERE job_id=?',(json.dumps(payload),row['job_id']))
            self.c.db.execute("UPDATE jobs SET status='failed',stage=?,revision=revision+1,updated_at=? WHERE job_id=?",(stage,stamp(),row['job_id']))
            return {'accepted':True,'status':'failed'}

    def input(self, token, body):
        with self.c.transaction():
            job,_ = self.owned(token,body)
            preview = json.loads(self.c.db.execute('SELECT payload FROM previews WHERE preview_id=?',(job['preview_id'],)).fetchone()[0])
            input_id = str(preview['input_id'])
            require('/' not in input_id and '..' not in input_id,'input_id','Invalid input identity')
            name = body.get('name')
            require(name in ('motion_manifest.json','motion.npz'),'name','Unknown input file')
            path = self.directory/'inputs'/input_id/'bundle'/name
            offset = body.get('offset',0)
            require(type(offset) is int and 0 <= offset <= path.stat().st_size,'offset','Invalid offset')
            with path.open('rb') as stream:
                stream.seek(offset);data=stream.read(1024*1024)
            return {'data':base64.b64encode(data).decode(),'offset':offset,'size_bytes':path.stat().st_size}

    def report(self, token, body):
        with self.c.transaction():
            node = self.c.node_auth(token, body)
            previous = self.c.db.execute('SELECT j.*,e.lease,e.boot_id FROM jobs j JOIN executions e USING(job_id) WHERE j.job_id=?', (body.get('job_id'),)).fetchone()
            if (previous and previous['status'] in TERMINAL and previous['server_id']==node['server_id']
                    and previous['attempt_id']==body.get('attempt_id') and previous['boot_id']==body['boot_id']
                    and secrets.compare_digest(previous['lease'],str(body.get('lease','')))
                    and (previous['status']==body.get('status') or (previous['stage']=='done' and body.get('stage')=='done'))
                    and previous['stage']==body.get('stage')):
                return {'accepted':True,'status':previous['status']}
            job,lease = self.owned(token,body)
            stage = body.get('stage',job['stage'])
            require(stage in STAGES,'stage','Unknown stage')
            require(STAGES.index(stage)>=STAGES.index(job['stage']),'stage','Cannot roll back execution stage')
            status = body.get('status','running')
            require(status in ('running','failed','validation_failed','canceled'),'status','Unknown worker result')
            payload = json.loads(lease['payload'])
            for key in ('progress','validation_status','error','run_id'):
                if key in body: payload[key]=body[key]
            if stage=='done' and status=='running':
                require(payload.get('validation_status') in ('passed','failed'),'validation_status','Validation must finish')
                names={r[0] for r in self.c.db.execute('SELECT name FROM artifacts WHERE job_id=? AND complete=1',(job['job_id'],))}
                required={'sim2sim.mp4','result.json','steps.csv','resolved_config.json','policy_interface.json','job_summary.json','training.log','metrics.jsonl'}
                require(required<=names,'artifacts','Validation evidence missing')
                if payload['validation_status']=='passed':
                    require({'action.go2pkg.zip','action.go2pkg.zip.sha256'}<=names,'artifacts','Action package missing')
                payload['delivery_status']='awaiting_import'
                # Keep running until the action service confirms import, never claim delivered.
                status='validation_failed' if payload['validation_status']=='failed' else 'running'
            if job['status']=='canceling' and status=='running' and stage!='done':
                status='canceling'
            self.c.db.execute('UPDATE executions SET heartbeat=?,payload=? WHERE job_id=?',(time.time(),json.dumps(payload),job['job_id']))
            self.c.db.execute('UPDATE jobs SET status=?,stage=?,revision=revision+1,updated_at=? WHERE job_id=?',(status,stage,stamp(),job['job_id']))
            if stage=='done':self.c.delivery.freeze(job['job_id'])
            return {'accepted':True,'status':status,'cancel_requested':job['status']=='canceling'}

    def cancel(self,job,source,body):
        with self.c.transaction():
            row=self.c.db.execute('SELECT * FROM jobs WHERE job_id=? AND source_id=?',(job,source)).fetchone()
            if not row:raise Problem(404,'JOB_NOT_FOUND','Unknown job')
            require(body.get('expected_attempt_id')==row['attempt_id'],'expected_attempt_id','Attempt changed')
            if row['status'] in TERMINAL:return {'status':row['status']}
            status='canceled' if row['server_id'] is None or row['stage']=='done' else 'canceling'
            self.c.db.execute('UPDATE jobs SET status=?,revision=revision+1,updated_at=? WHERE job_id=?',(status,stamp(),job))
            return {'status':status}

    def mutate(self,operation,job,source,body,key):
        from .control import identifier
        identifier(key,'Idempotency-Key',200)
        digest=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
        path=operation+':'+job
        with self.c.transaction():
            row=self.c.db.execute('SELECT * FROM mutation_keys WHERE source_id=? AND operation=? AND key=?',(source,path,key)).fetchone()
            if row:
                if row['digest']!=digest:raise Problem(409,'IDEMPOTENCY_CONFLICT','Key was used with another request')
                return json.loads(row['result'])
            result=getattr(self,operation)(job,source,body)
            self.c.db.execute('INSERT INTO mutation_keys VALUES (?,?,?,?,?)',(source,path,key,digest,json.dumps(result)))
            return result

    def retry(self,job,source,body):
        with self.c.transaction():
            row=self.c.db.execute('SELECT * FROM jobs WHERE job_id=? AND source_id=?',(job,source)).fetchone()
            if not row:raise Problem(404,'JOB_NOT_FOUND','Unknown job')
            require(body.get('expected_attempt_id')==row['attempt_id'],'expected_attempt_id','Attempt changed')
            if row['stage']=='done' and row['status']=='failed':
                self.c.db.execute('UPDATE deliveries SET tries=0,next_at=?,accepted_at=NULL WHERE job_id=?',(time.time(),job))
                payload=json.loads(self.c.db.execute('SELECT payload FROM executions WHERE job_id=?',(job,)).fetchone()[0])
                payload.update(error=None,delivery_status='awaiting_import')
                self.c.db.execute('UPDATE executions SET payload=? WHERE job_id=?',(json.dumps(payload),job))
                self.c.db.execute("UPDATE jobs SET status='running',revision=revision+1,updated_at=? WHERE job_id=?",(stamp(),job))
                return {'status':'running','attempt_id':row['attempt_id']}
            require(row['status']=='failed' and row['stage'] in ('exporting','validating','packaging','uploading'),'stage','Only failed postprocessing can reuse this training attempt')
            require(body.get('stage')==row['stage'],'stage','Retry the failed stage')
            self.c.db.execute("UPDATE jobs SET status='queued',revision=revision+1,updated_at=? WHERE job_id=?",(stamp(),job))
            return {'status':'queued','attempt_id':row['attempt_id']}

    def logs(self, token, body):
        entries=body.get('entries',[])
        require(isinstance(entries,list) and len(entries)<=200,'entries','At most 200 log lines')
        with self.c.transaction():
            job,_=self.owned(token,body)
            for row in entries:
                seq,text,stage=row.get('seq'),row.get('text'),row.get('stage')
                require(type(seq) is int and seq>=0 and isinstance(text,str) and len(text)<=16384 and stage in STAGES,'entries','Invalid log line')
                prior=self.c.db.execute('SELECT stage,text FROM job_logs WHERE job_id=? AND seq=?',(job['job_id'],seq)).fetchone()
                if prior and tuple(prior)!=(stage,text):raise Problem(409,'LOG_CONFLICT','Log sequence already has different content')
                self.c.db.execute('INSERT OR IGNORE INTO job_logs VALUES (?,?,?,?)',(job['job_id'],seq,stage,text))
            return {'accepted':True}

    def read_logs(self, job, cursor=0, limit=200):
        require(type(cursor) is int and cursor>=0 and 1<=limit<=1000,'cursor','Invalid log cursor')
        with self.c.lock:
            rows=[dict(r) for r in self.c.db.execute('SELECT seq,stage,text FROM job_logs WHERE job_id=? AND seq>=? ORDER BY seq LIMIT ?',(job,cursor,limit+1))]
            return {'items':rows[:limit], 'next_cursor':rows[min(len(rows),limit)-1]['seq']+1 if rows else cursor, 'has_more':len(rows)>limit}

    def artifact(self, token, body):
        name=body.get('name');allowed={'sim2sim.mp4','result.json','steps.csv','action.go2pkg.zip','action.go2pkg.zip.sha256','resolved_config.json','training.log','policy_interface.json','job_summary.json','metrics.jsonl'}
        require(name in allowed,'name','Unsupported artifact')
        size,digest,offset=body.get('size_bytes'),body.get('sha256'),body.get('offset',0)
        require(type(size) is int and 0<size<=1024**3 and isinstance(digest,str) and len(digest)==64 and all(c in '0123456789abcdef' for c in digest),'artifact','Invalid size or SHA256')
        data=base64.b64decode(body.get('data',''),validate=True)
        require(len(data)<=1024*1024 and type(offset) is int and 0<=offset<=size and offset+len(data)<=size,'offset','Invalid chunk')
        with self.c.transaction():
            job,_=self.owned(token,body)
            row=self.c.db.execute('SELECT * FROM artifacts WHERE job_id=? AND name=?',(job['job_id'],name)).fetchone()
            if not row:
                require(offset==0,'offset','First chunk must start at zero')
                aid=str(uuid4());self.c.db.execute('INSERT INTO artifacts VALUES (?,?,?,?,?,0)',(aid,job['job_id'],name,digest,size))
            else:
                require(row['sha256']==digest and row['size']==size,'artifact','Artifact is immutable')
                aid=row['artifact_id']
            folder=self.directory/'artifacts'/job['job_id'];folder.mkdir(parents=True,exist_ok=True)
            target=folder/aid
            current=target.stat().st_size if target.exists() else 0
            if offset<current:
                with target.open('rb') as f:f.seek(offset);require(f.read(len(data))==data,'offset','Retry content differs')
            else:
                require(offset==current,'offset','Chunk gap')
                with target.open('ab') as f:f.write(data)
            complete=target.stat().st_size==size
            if complete:
                with target.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
                require(actual==digest,'sha256','Artifact digest mismatch')
                self.c.db.execute('UPDATE artifacts SET complete=1 WHERE artifact_id=?',(aid,))
            return {'artifact_id':aid,'received_bytes':target.stat().st_size,'complete':complete}

    def snapshot(self, job, url):
        row=self.c.db.execute('SELECT * FROM executions WHERE job_id=?',(job,)).fetchone()
        payload=json.loads(row['payload']) if row else {}
        artifacts=[{'artifact_id':r['artifact_id'],'name':r['name'],'size_bytes':r['size'],'sha256':r['sha256'],
                    'download_url':url.rstrip('/')+'/api/integrations/v1/training-jobs/'+job+'/artifacts/'+r['artifact_id']}
                   for r in self.c.db.execute('SELECT * FROM artifacts WHERE job_id=? AND complete=1',(job,))]
        result={'artifacts':artifacts,'heartbeat_at':stamp(row['heartbeat']) if row else None}
        result.update({k:v for k,v in payload.items() if k!='progress'})
        event=self.c.db.execute('SELECT event FROM deliveries WHERE job_id=?',(job,)).fetchone()
        if event:
            delivery=json.loads(event[0]);result.update(delivery_id=delivery['delivery_id'],event_id=delivery['event_id'])
        if payload.get('progress'):result['progress']=payload['progress']
        return result

    def artifact_file(self,job,aid):
        row=self.c.db.execute('SELECT * FROM artifacts WHERE job_id=? AND artifact_id=? AND complete=1',(job,aid)).fetchone()
        if not row:raise Problem(404,'ARTIFACT_NOT_FOUND','Unknown complete artifact')
        return self.directory/'artifacts'/job/aid,dict(row)
