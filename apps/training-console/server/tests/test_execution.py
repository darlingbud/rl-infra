"""Execution ownership, durable evidence and network retry invariants."""
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from uuid import uuid4

from training_console.control import ControlStore
from training_console.settings import Settings
from training_console.preview.protocol import Problem


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.directory=Path(self.temp.name)
        self.settings=Settings(executor_enabled=True,enrollment_token='enroll-'+'a'*32)
        self.c=ControlStore(self.directory,self.settings);self.x=self.c.execution
        self.node,self.body=self.register('first')
        preview=self.c.save_preview('board','action','rev','a'*64,{'config_hash':'b'*64,'input_id':str(uuid4()),'resolved_config':{},'summary':{'iterations':2}})
        self.job=self.c.create_job('board','action',{'preview_id':preview['preview_id']},'once','http://gateway')
    def tearDown(self):self.c.close();self.temp.cleanup()
    def register(self,name):
        body={'display_name':name,'boot_id':str(uuid4()),'capabilities':{'executor_enabled':True}}
        node=self.c.register(body,self.settings.enrollment_token)
        return node,{'server_id':node['server_id'],'boot_id':body['boot_id'],'gpu_available':True}
    def claim(self):
        assignment=self.x.claim(self.node['worker_token'],self.body)['assignment']
        return {**self.body,**{k:assignment[k] for k in ('job_id','attempt_id','lease')}}
    def test_concurrent_claims_start_exactly_one_execution(self):
        other,body=self.register('second')
        with ThreadPoolExecutor(2) as pool:
            futures=[pool.submit(self.x.claim,self.node['worker_token'],self.body),pool.submit(self.x.claim,other['worker_token'],body)]
            assignments=[f.result()['assignment'] for f in futures]
        self.assertEqual(sum(a is not None for a in assignments),1)
        self.assertEqual(self.c.servers('board')['global_counts']['running'],1)
    def test_lost_claim_reply_returns_same_lease_and_attempt(self):
        a=self.x.claim(self.node['worker_token'],self.body)
        b=self.x.claim(self.node['worker_token'],self.body)
        self.assertEqual(a,b)
        self.assertEqual(a['assignment']['package_action_id'], 'action')
    def test_expired_execution_quarantines_without_reassignment(self):
        self.claim()
        other,body=self.register('second')
        with patch('training_console.execution.time.time',return_value=time.time()+120):
            self.assertIsNone(self.x.claim(other['worker_token'],body)['assignment'])
        self.assertEqual(self.c.job(self.job['job_id'],'board','http://gateway')['status'],'recovering')
    def test_new_boot_cannot_launch_duplicate_or_report_old_lease(self):
        owner=self.claim();new_boot=str(uuid4())
        self.c.register({'server_id':self.node['server_id'],'boot_id':new_boot,'display_name':'reboot','capabilities':{'executor_enabled':True}},self.node['worker_token'])
        result=self.x.claim(self.node['worker_token'],{**self.body,'boot_id':new_boot})
        self.assertIsNone(result['assignment']);self.assertIn('blocked_reason',result)
        with self.assertRaises(Problem):self.x.report(self.node['worker_token'],{**owner,'stage':'training'})
    def test_logs_retry_is_idempotent_and_conflicts_fail(self):
        owner=self.claim();entries=[{'seq':0,'stage':'training','text':'hello'}]
        for _ in range(2):self.x.logs(self.node['worker_token'],{**owner,'entries':entries})
        self.assertEqual(len(self.x.read_logs(owner['job_id'])['items']),1)
        with self.assertRaises(Problem):self.x.logs(self.node['worker_token'],{**owner,'entries':[{'seq':0,'stage':'training','text':'changed'}]})
    def test_artifact_chunks_retry_and_verified_publication(self):
        owner=self.claim();raw=b'video-bytes';base={**owner,'name':'sim2sim.mp4','size_bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
        first={**base,'offset':0,'data':base64.b64encode(raw[:4]).decode()}
        a=self.x.artifact(self.node['worker_token'],first);self.assertFalse(a['complete'])
        self.assertEqual(self.x.snapshot(owner['job_id'],'http://gateway')['artifacts'],[])
        self.x.artifact(self.node['worker_token'],first)
        result=self.x.artifact(self.node['worker_token'],{**base,'offset':4,'data':base64.b64encode(raw[4:]).decode()})
        self.assertTrue(result['complete'])
        path,_=self.x.artifact_file(owner['job_id'],result['artifact_id']);self.assertEqual(path.read_bytes(),raw)
    def test_cannot_claim_success_without_validation_evidence(self):
        owner=self.claim()
        with self.assertRaises(Problem):self.x.report(self.node['worker_token'],{**owner,'stage':'done','validation_status':'passed'})
    def test_backward_stage_and_cross_attempt_are_rejected(self):
        owner=self.claim();self.x.report(self.node['worker_token'],{**owner,'stage':'training'})
        for change in ({'stage':'preflight'},{'attempt_id':str(uuid4()),'stage':'training'}):
            with self.assertRaises(Problem):self.x.report(self.node['worker_token'],{**owner,**change})

    def finish_diagnostic(self):
        owner=self.claim()
        for name in ('sim2sim.mp4','result.json','steps.csv','resolved_config.json','policy_interface.json','job_summary.json','training.log','metrics.jsonl'):
            raw=(name+'-content').encode()
            self.x.artifact(self.node['worker_token'],{**owner,'name':name,'offset':0,'size_bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'data':base64.b64encode(raw).decode()})
        result=self.x.report(self.node['worker_token'],{**owner,'stage':'done','validation_status':'failed'})
        self.assertEqual(result['status'],'validation_failed')
        return owner,self.c.delivery.event(owner['job_id'])
    def test_diagnostic_delivery_requires_every_artifact_and_exact_event(self):
        owner,event=self.finish_diagnostic()
        ack={key:event[key] for key in ('event_id','attempt_id','delivery_id')}
        ack['artifacts']=[{'artifact_id':item['artifact_id'],'sha256':item['sha256'],'attachment_id':'board-'+item['artifact_id']} for item in event['artifacts']]
        for change in ({'event_id':str(uuid4())},{'artifacts':ack['artifacts'][:-1]}):
            with self.assertRaises(Problem):self.c.delivery.ack(owner['job_id'],'board',{**ack,**change})
        for _ in range(2):self.assertTrue(self.c.delivery.ack(owner['job_id'],'board',ack)['accepted'])
        result=self.c.job(owner['job_id'],'board','http://gateway')
        self.assertEqual(result['delivery_status'],'imported');self.assertEqual(result['status'],'validation_failed')
        self.assertNotIn('action_package',[a['kind'] for a in event['artifacts']])
    def test_final_report_retry_does_not_change_delivery_event(self):
        owner,event=self.finish_diagnostic()
        self.x.report(self.node['worker_token'],{**owner,'stage':'done','validation_status':'failed'})
        self.assertEqual(self.c.delivery.event(owner['job_id']),event)
    def test_cancel_only_completes_after_worker_confirms_stop(self):
        owner=self.claim()
        self.c.execution.cancel(owner['job_id'],'board',{'expected_attempt_id':owner['attempt_id']})
        result=self.x.report(self.node['worker_token'],{**owner,'stage':'training'})
        self.assertTrue(result['cancel_requested']);self.assertEqual(result['status'],'canceling')
        self.x.report(self.node['worker_token'],{**owner,'stage':'training','status':'canceled'})
        self.assertEqual(self.c.job(owner['job_id'],'board','http://gateway')['status'],'canceled')

    def test_postprocessing_retry_reuses_attempt_and_original_node_only(self):
        owner=self.claim()
        self.x.report(self.node['worker_token'],{**owner,'stage':'validating','status':'failed'})
        self.x.retry(owner['job_id'],'board',{'expected_attempt_id':owner['attempt_id'],'stage':'validating'})
        other,other_body=self.register('other')
        self.assertIsNone(self.x.claim(other['worker_token'],other_body)['assignment'])
        resumed=self.x.claim(self.node['worker_token'],self.body)['assignment']
        self.assertEqual(resumed['attempt_id'],owner['attempt_id']);self.assertNotEqual(resumed['lease'],owner['lease'])

    def test_retry_key_replays_even_after_job_is_claimed(self):
        owner=self.claim();body={'expected_attempt_id':owner['attempt_id'],'stage':'validating'}
        self.x.report(self.node['worker_token'],{**owner,'stage':'validating','status':'failed'})
        first=self.x.mutate('retry',owner['job_id'],'board',body,'retry-key')
        self.x.claim(self.node['worker_token'],self.body)
        self.assertEqual(self.x.mutate('retry',owner['job_id'],'board',body,'retry-key'),first)
        with self.assertRaises(Problem):self.x.mutate('retry',owner['job_id'],'board',{**body,'stage':'exporting'},'retry-key')

    def test_restart_reconciliation_requires_confirmed_process_absence(self):
        owner=self.claim();boot=str(uuid4())
        self.c.register({'server_id':self.node['server_id'],'boot_id':boot,'display_name':'reboot','capabilities':{'executor_enabled':True}},self.node['worker_token'])
        with self.assertRaises(Problem):self.x.reconcile(self.node['worker_token'],{**owner,'boot_id':boot,'previous_execution_stopped':False})
        self.x.reconcile(self.node['worker_token'],{**owner,'boot_id':boot,'previous_execution_stopped':True})
        self.assertEqual(self.c.job(owner['job_id'],'board','http://gateway')['status'],'failed')

    def test_callback_event_is_persisted_and_202_is_not_import_success(self):
        from unittest.mock import MagicMock
        owner,event=self.finish_diagnostic()
        self.settings.callback_url='http://receiver.example/import'
        self.settings.callback_token='callback-'+'s'*32
        response=MagicMock();response.status=202
        response.read.return_value=json.dumps({'event_id':event['event_id'],'accepted':True}).encode()
        response.__enter__.return_value=response
        opener=MagicMock();opener.open.return_value=response
        with patch('training_console.delivery.build_opener',return_value=opener):self.c.delivery.dispatch()
        sent=opener.open.call_args.args[0]
        self.assertEqual(json.loads(sent.data),event)
        self.assertEqual(self.c.job(owner['job_id'],'board','http://gateway')['delivery_status'],'awaiting_import')


if __name__=='__main__':unittest.main()
