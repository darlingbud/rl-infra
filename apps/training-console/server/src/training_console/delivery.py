"""Immutable artifact events and explicit action-side import acknowledgement."""
import json
import secrets
import threading
import time
from uuid import uuid4
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

from .control import require, stamp
from .preview.protocol import Problem

KINDS={'sim2sim.mp4':'sim2sim_video','result.json':'validation_report','steps.csv':'validation_steps',
       'action.go2pkg.zip':'action_package','action.go2pkg.zip.sha256':'action_package_sha256',
       'resolved_config.json':'resolved_config','policy_interface.json':'policy_interface',
       'job_summary.json':'job_summary','training.log':'log_archive','metrics.jsonl':'metrics'}


class Delivery:
    def __init__(self,control):
        self.c=control
        control.db.execute('CREATE TABLE IF NOT EXISTS deliveries(job_id TEXT PRIMARY KEY,event TEXT NOT NULL,ack TEXT,tries INTEGER NOT NULL,next_at REAL NOT NULL,accepted_at REAL)')

    def freeze(self,job_id):
        existing=self.c.db.execute('SELECT event FROM deliveries WHERE job_id=?',(job_id,)).fetchone()
        if existing:return json.loads(existing[0])
        job=self.c.db.execute('SELECT * FROM jobs WHERE job_id=?',(job_id,)).fetchone()
        execution=json.loads(self.c.db.execute('SELECT payload FROM executions WHERE job_id=?',(job_id,)).fetchone()[0])
        artifacts=self.c.execution.snapshot(job_id,self.c.settings.public_url)['artifacts']
        event={'schema_version':'1','event_id':str(uuid4()),'delivery_id':str(uuid4()),'event_type':'training.artifacts_ready',
               'source_id':job['source_id'],'job_id':job_id,'attempt_id':job['attempt_id'],'action_id':job['action_id'],
               'trajectory_revision':job['trajectory_revision'],'action_version':job['action_version'],'revision':job['revision'],
               'validation_status':execution['validation_status'],
               'intended_status':'succeeded' if execution['validation_status']=='passed' else 'validation_failed',
               'artifacts':[{**item,'kind':KINDS[item['name']],'filename':item['name'],
                   'content_type':'video/mp4' if item['name'].endswith('.mp4') else 'application/octet-stream'} for item in artifacts]}
        self.c.db.execute('INSERT INTO deliveries VALUES (?,?,NULL,0,?,NULL)',(job_id,json.dumps(event),time.time()))
        return event

    def event(self,job_id):
        row=self.c.db.execute('SELECT event FROM deliveries WHERE job_id=?',(job_id,)).fetchone()
        if not row:raise Problem(409,'DELIVERY_NOT_READY','Artifacts have not been frozen')
        return json.loads(row[0])

    def ack(self,job_id,source,body):
        with self.c.transaction():
            job=self.c.db.execute('SELECT * FROM jobs WHERE job_id=? AND source_id=?',(job_id,source)).fetchone()
            if not job:raise Problem(404,'JOB_NOT_FOUND','Unknown job')
            if job['status'] in ('canceled','canceling'):raise Problem(409,'DELIVERY_SUPERSEDED','Job canceled')
            event=self.event(job_id)
            for key in ('attempt_id','event_id','delivery_id'):
                if body.get(key)!=event[key]:raise Problem(409,'DELIVERY_SUPERSEDED','Delivery identity changed')
            supplied=body.get('artifacts')
            require(isinstance(supplied,list),'artifacts','Expected all imported artifacts')
            expected={item['artifact_id']:item['sha256'] for item in event['artifacts']}
            require(len(supplied)==len(expected) and len({item.get('artifact_id') for item in supplied})==len(expected),'artifacts','Artifact list incomplete or duplicated')
            for item in supplied:
                require(expected.get(item.get('artifact_id'))==item.get('sha256') and bool(item.get('attachment_id')),'artifacts','Digest or attachment identity missing')
            canonical=json.dumps(body,sort_keys=True)
            old=self.c.db.execute('SELECT ack FROM deliveries WHERE job_id=?',(job_id,)).fetchone()[0]
            if old and old!=canonical:raise Problem(409,'ACK_CONFLICT','Import acknowledgement changed')
            if old:return {'accepted':True,'status':event['intended_status']}
            self.c.db.execute('UPDATE deliveries SET ack=? WHERE job_id=?',(canonical,job_id))
            payload=json.loads(self.c.db.execute('SELECT payload FROM executions WHERE job_id=?',(job_id,)).fetchone()[0]);payload['delivery_status']='imported'
            self.c.db.execute('UPDATE executions SET payload=? WHERE job_id=?',(json.dumps(payload),job_id))
            self.c.db.execute('UPDATE jobs SET status=?,revision=revision+1,updated_at=? WHERE job_id=?',(event['intended_status'],stamp(),job_id))
            return {'accepted':True,'status':event['intended_status']}

    def dispatch(self):
        """One due outbox event. No callback destination is accepted from a job body."""
        settings=self.c.settings
        if not settings.callback_url:return
        with self.c.transaction():
            row=self.c.db.execute("SELECT d.* FROM deliveries d JOIN jobs j USING(job_id) WHERE d.ack IS NULL AND j.status NOT IN ('canceled','canceling') AND d.next_at<=? ORDER BY next_at LIMIT 1",(time.time(),)).fetchone()
            if not row:return
            event=json.loads(row['event']);tries=row['tries']
            if row['accepted_at'] is not None and time.time()-row['accepted_at']<1800:return
            if row['accepted_at'] is not None or tries>=6:
                self.fail(row['job_id'],'附件导入确认超时' if row['accepted_at'] is not None else '产物回调重试耗尽')
                self.c.db.execute('UPDATE deliveries SET next_at=? WHERE job_id=?',(1e20,row['job_id']));return
        class NoRedirect(HTTPRedirectHandler):
            def redirect_request(self,*a,**kw):return None
        accepted=False
        try:
            request=Request(settings.callback_url,data=json.dumps(event).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+settings.callback_token,'X-Event-Id':event['event_id']})
            with build_opener(ProxyHandler({}),NoRedirect()).open(request,timeout=10) as response:
                result=json.loads(response.read(8192))
                accepted=response.status==202 and result.get('event_id')==event['event_id'] and result.get('accepted') is True
        except (OSError,ValueError):pass
        with self.c.transaction():
            now=time.time();delay=[10,30,120,600,1800,1800][min(tries,5)]
            self.c.db.execute('UPDATE deliveries SET tries=tries+1,next_at=?,accepted_at=? WHERE job_id=?',
                              (now+1800 if accepted else now+delay,now if accepted else None,row['job_id']))

    def fail(self,job,message):
        payload=json.loads(self.c.db.execute('SELECT payload FROM executions WHERE job_id=?',(job,)).fetchone()[0])
        payload['delivery_status']='failed';payload['error']={'code':'DELIVERY_FAILED','message':message,'stage':'uploading','retryable':True}
        self.c.db.execute('UPDATE executions SET payload=? WHERE job_id=?',(json.dumps(payload),job))
        self.c.db.execute("UPDATE jobs SET status='failed',revision=revision+1,updated_at=? WHERE job_id=?",(stamp(),job))
