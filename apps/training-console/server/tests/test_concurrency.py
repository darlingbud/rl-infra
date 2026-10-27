"""Per-node slot limits, idempotent claims, isolated workers and memory admission."""
import json
from pathlib import Path
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch
from uuid import uuid4

from training_console.control import ControlStore
from training_console.executor import gpu_snapshot, snapshot_available
from training_console.preview.protocol import Problem
from training_console.settings import Settings
from training_console.worker import ExecutionSlot


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.c=ControlStore(self.root,Settings(executor_enabled=True,enrollment_token='enrollment'))
        self.boot=str(uuid4())
        self.node=self.c.register(dict(display_name='three slots',boot_id=self.boot,
            capabilities={'executor_enabled':True,'max_concurrent_jobs':3}),'enrollment')
        self.body=dict(server_id=self.node['server_id'],boot_id=self.boot,gpu_available=True)
        for index in range(6):
            preview=self.c.save_preview('board',str(index),'v1','a'*64,{})
            self.c.create_job('board',str(index),{'preview_id':preview['preview_id']},str(index),'http://gateway')
    def tearDown(self):self.c.close();self.temp.cleanup()
    def claim(self,index):return self.c.execution.claim(self.node['worker_token'],dict(self.body,slot_id=index))['assignment']
    def test_three_slots_and_retries_never_exceed_limit(self):
        with ThreadPoolExecutor(6) as pool:
            assignments=list(pool.map(self.claim,[0,1,2,0,1,2]))
        self.assertEqual(len({a['job_id'] for a in assignments}),3)
        self.assertEqual(self.c.servers('board')['global_counts']['queued'],3)
        self.assertEqual(self.c.servers('board')['servers'][0]['active_execution_count'],3)
        with self.assertRaises(Problem):self.claim(3)
    def test_reduction_does_not_cancel_running_slots(self):
        owners=[self.claim(i) for i in range(3)]
        self.c.set_concurrency(self.node['server_id'],1)
        self.assertEqual(self.claim(2),owners[2])
        self.c.db.execute("UPDATE jobs SET status='failed' WHERE job_id=?",(owners[2]['job_id'],));self.c.db.commit()
        self.assertIsNone(self.claim(2))
        self.assertEqual(self.c.servers('board')['global_counts']['running'],2)
    def test_reboot_quarantines_all_slots(self):
        self.claim(0);self.claim(1)
        boot=str(uuid4())
        self.c.register(dict(server_id=self.node['server_id'],display_name='new boot',boot_id=boot,
            capabilities={'executor_enabled':True,'max_concurrent_jobs':3}),self.node['worker_token'])
        body=dict(self.body,boot_id=boot,slot_id=2)
        self.assertIsNone(self.c.execution.claim(self.node['worker_token'],body)['assignment'])
    def test_live_memory_only_matches_owned_task_and_fresh_node(self):
        owner=self.claim(0)
        report=dict(total_mb=48000,used_mb=5000,free_mb=43000,tasks=[dict(job_id=owner['job_id'],used_mb=5000)])
        self.c.heartbeat(self.node['worker_token'],dict(self.body,gpu_memory=report))
        self.assertEqual(self.c.job(owner['job_id'],'board','http://gateway')['gpu_memory_used_mb'],5000)
        self.c.db.execute('UPDATE nodes SET heartbeat=0');self.c.db.commit()
        self.assertIsNone(self.c.job(owner['job_id'],'board','http://gateway')['gpu_memory_used_mb'])
    def test_invalid_limits_and_slots_rejected(self):
        for value in (0,4,True,'3'):
            with self.assertRaises(Problem):self.c.set_concurrency(self.node['server_id'],value)
        with self.assertRaises(Problem):self.claim(True)


class WorkerSlotTests(unittest.TestCase):
    def test_independent_threads_and_durable_completion_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            gate=threading.Event()
            class Pipeline:
                def __init__(self,config,directory,assignment,post):
                    self.assignment=assignment;self.stage='training';self.work=Path(directory);self.process=None
                def execute(self):gate.wait(3);return {'stage':'done'}
                def flush(self):pass
            slots=[ExecutionSlot(i,folder) for i in range(3)]
            owners=[dict(job_id=str(uuid4()),attempt_id=str(uuid4()),lease=str(uuid4())) for _ in slots]
            with patch('training_console.executor.Pipeline',Pipeline):
                for slot,owner in zip(slots,owners):slot.start(owner,{},lambda *args:None)
                self.assertTrue(all(slot.thread.is_alive() for slot in slots))
                self.assertEqual(len(list(Path(folder).glob('active-assignment*.json'))),3)
                with self.assertRaises(RuntimeError):slots[0].start(owners[0],{},lambda *args:None)
                gate.set()
                for slot in slots:slot.thread.join(3)
                def fail(*args):raise OSError('lost response')
                with self.assertRaises(OSError):slots[0].finish(fail)
                self.assertTrue(slots[0].record.exists())
                for slot in slots:slot.finish(lambda *args:None)
                self.assertTrue(all(slot.available for slot in slots))
                self.assertEqual(list(Path(folder).glob('active-assignment*.json')),[])
    def test_restart_discovers_legacy_and_other_slot_records(self):
        with tempfile.TemporaryDirectory() as folder:
            for index in range(3):
                slot=ExecutionSlot(index,folder)
                slot.record.write_text(json.dumps(dict(job_id=str(uuid4()),attempt_id=str(uuid4()),lease='lease')))
            slots=[ExecutionSlot(index,folder) for index in range(3)]
            self.assertTrue(all(slot.quarantined for slot in slots))
            for slot in slots:slot.reconcile(lambda *args:None)
            self.assertTrue(all(slot.available for slot in slots))
    def test_memory_admission_and_unknown_fail_closed(self):
        config={'require_idle_gpu':False,'minimum_free_memory_mb':16000}
        snapshot=dict(free_mb=20000,processes={123:5000})
        self.assertTrue(snapshot_available(snapshot,config))
        self.assertFalse(snapshot_available(dict(snapshot,free_mb=15000),config))
        self.assertFalse(snapshot_available(snapshot,dict(config,require_idle_gpu=True)))
        self.assertFalse(snapshot_available({},config))
        with patch('training_console.executor.subprocess.check_output',side_effect=[
                '0, GPU-1, 48000, 6000, 42000\n','GPU-1, 123, 5000\nGPU-2, 124, 1000\n']):
            report=gpu_snapshot({'gpu_index':0})
        self.assertEqual(report['free_mb'],42000)
        self.assertEqual(report['processes'],{123:5000})
