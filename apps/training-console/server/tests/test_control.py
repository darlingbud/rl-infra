import json
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.request import Request, build_opener, HTTPCookieProcessor, ProxyHandler
from urllib.error import HTTPError
from http.cookiejar import CookieJar
from uuid import uuid4

from training_console.app import create_server, encoded
from training_console.control import ControlStore, STATUSES
from training_console.preview.protocol import Problem
from training_console.settings import Settings
from training_console.worker import run_agent


def settings():
    return Settings(mode='gateway', public_url='http://172.21.32.10:8370',
                    admin_token='test-admin-' + 'a'*32, integration_token='test-api-' + 'b'*32,
                    enrollment_token='test-enroll-' + 'c'*32)


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.settings = settings()
        self.store = ControlStore(self.directory.name, self.settings)

    def tearDown(self):
        self.store.close(); self.directory.cleanup()

    def node(self, name='node-a'):
        body = {'display_name': name, 'boot_id': str(uuid4()), 'capabilities': {'executor_enabled': False}}
        result = self.store.register(body, self.settings.enrollment_token)
        return result, {'server_id': result['server_id'], 'boot_id': result['boot_id']}

    def job(self, source='board', action='a', revision='1', key=None):
        preview = self.store.save_preview(source, action, revision, 'a'*64, {'config_hash': 'b'*64})
        return self.store.create_job(source, action, {'preview_id': preview['preview_id']}, key or str(uuid4()), self.settings.public_url)

    def test_package_version_frozen_from_training_plan_and_survives_retry(self):
        preview = self.store.save_preview('board', 'a', '1', 'a'*64,
                                         {'summary': {'iterations': 1200}})
        body = {'preview_id': preview['preview_id']}
        with patch('training_console.control.time.time', return_value=time.time()):
            first = self.store.create_job('board', 'a', body, 'version-test', self.settings.public_url)
        self.assertRegex(first['action_version'], r'^\d{8}\.model1199$')
        with patch('training_console.control.time.time', return_value=time.time() + 86400):
            repeated = self.store.create_job('board', 'a', body, 'version-test', self.settings.public_url)
        self.assertEqual(first['action_version'], repeated['action_version'])

    def test_package_identity_uses_platform_id_and_survives_restart(self):
        action = 'dstudio_move_1102_yuan_di_dui_jiao_gao_tai_tui_si_zu_168f3d08'
        first = self.job(action=action)
        self.assertEqual(first['package_action_id'], action)
        self.store.close()
        self.store = ControlStore(self.directory.name, self.settings)
        self.assertEqual(self.store.job(first['job_id'], 'board', self.settings.public_url)['package_action_id'], action)

    def test_legacy_identity_preserved_when_same_preview_is_reused(self):
        import hashlib
        first = self.job()
        self.store.db.execute('DELETE FROM package_identities WHERE job_id=?', (first['job_id'],))
        self.store.db.execute("UPDATE jobs SET status='succeeded' WHERE job_id=?", (first['job_id'],))
        self.store.db.commit()
        second = self.store.create_job('board', 'a', {'preview_id': first['preview_id']}, 'another-run', self.settings.public_url)
        self.assertEqual(second['package_action_id'], 'a')
        historical = self.store.job(first['job_id'], 'board', self.settings.public_url)
        self.assertEqual(historical['package_action_id'], 'action-'+hashlib.sha256(b'board\0a').hexdigest()[:32])

    def test_unsupported_platform_id_retains_safe_legacy_mapping(self):
        for action in ('a'*65, '中文动作', '../external/action'):
            job = self.job(action=action)
            self.assertRegex(job['package_action_id'], r'^action-[0-9a-f]{32}$')

    def test_reboot_keeps_stable_id_and_fences_old_process(self):
        first, old_body = self.node()
        new_boot = str(uuid4())
        result = self.store.register({'server_id': first['server_id'], 'display_name': 'renamed', 'boot_id': new_boot}, first['worker_token'])
        self.assertEqual(result['server_id'], first['server_id'])
        with self.assertRaises(Problem) as caught:
            self.store.heartbeat(first['worker_token'], old_body)
        self.assertEqual(caught.exception.code, 'BOOT_CHANGED')
        self.store.heartbeat(first['worker_token'], {'server_id': first['server_id'], 'boot_id': new_boot})
        self.assertEqual(self.store.servers('board')['registered_server_count'], 1)

    def test_tokens_are_hashed_and_wrong_credentials_rejected(self):
        first, body = self.node()
        raw = self.store.db.execute('SELECT token_hash FROM nodes').fetchone()[0]
        self.assertNotEqual(raw, first['worker_token'])
        for token in ('', self.settings.enrollment_token, self.settings.integration_token):
            with self.assertRaises(Problem): self.store.heartbeat(token, body)
        self.assertNotIn(first['worker_token'], json.dumps(self.store.servers('board')))

    def test_first_registration_response_loss_retries_same_persisted_identity(self):
        body = {'server_id': str(uuid4()), 'worker_token': 'client-generated-' + 'd'*32,
                'display_name': 'one node', 'boot_id': str(uuid4())}
        first = self.store.register(body, self.settings.enrollment_token)
        second = self.store.register(body, self.settings.enrollment_token)
        self.assertEqual(first['server_id'], second['server_id'])
        self.assertEqual(self.store.servers('board')['registered_server_count'], 1)
        self.assertNotIn('worker_token', second)

    def test_worker_timeout_and_drain_retirement(self):
        first, body = self.node()
        self.assertEqual(self.store.servers('board')['online_server_count'], 1)
        self.assertEqual(self.store.servers('board')['schedulable_server_count'], 0)
        with patch('training_console.control.time.time', return_value=time.time() + 120):
            self.assertEqual(self.store.servers('board')['servers'][0]['worker_status'], 'offline')
        self.store.set_scheduling(first['server_id'], 'draining')
        self.store.set_scheduling(first['server_id'], 'retired')
        self.assertEqual(self.store.servers('board')['servers'], [])
        self.assertEqual(len(self.store.servers('board', True)['servers']), 1)
        with self.assertRaises(Problem): self.store.heartbeat(first['worker_token'], body)

    def test_only_api_jobs_count_source_isolation_and_unassigned_queue(self):
        self.node()
        self.job(); self.job(source='another-source')
        summary = self.store.servers('board')
        self.assertEqual(summary['global_counts']['total'], 1)
        self.assertEqual(summary['unassigned_counts']['queued'], 1)
        self.assertEqual(summary['servers'][0]['counts']['total'], 0)
        self.assertEqual(len(self.store.jobs('board', self.settings.public_url)['items']), 1)

    def test_job_create_is_idempotent_even_after_preview_expiry(self):
        preview = self.store.save_preview('board', 'a', '1', 'a'*64, {'config_hash': 'b'*64})
        body = {'preview_id': preview['preview_id']}
        first = self.store.create_job('board', 'a', body, 'key', self.settings.public_url)
        self.store.db.execute('UPDATE previews SET expires=0'); self.store.db.commit()
        same = self.store.create_job('board', 'a', body, 'key', self.settings.public_url)
        self.assertEqual(first['job_id'], same['job_id'])
        self.assertTrue(same['deduplicated'])
        with self.assertRaises(Problem): self.store.create_job('board', 'a', body, 'other-key', self.settings.public_url)

    def test_different_previews_of_same_revision_cannot_duplicate_active_job(self):
        first = self.job()
        second = self.job()
        self.assertEqual(first['job_id'], second['job_id'])
        self.assertEqual(self.store.servers('board')['global_counts']['total'], 1)
        with self.assertRaises(Problem): self.store.save_preview('board', 'a', '1', 'c'*64, {})

    def test_retired_counts_preserve_totals_and_active_jobs_block_retirement(self):
        node, _ = self.node()
        job = self.job()
        self.store.db.execute('UPDATE jobs SET server_id=? WHERE job_id=?', (node['server_id'], job['job_id'])); self.store.db.commit()
        with self.assertRaises(Problem): self.store.set_scheduling(node['server_id'], 'retired')
        self.store.db.execute("UPDATE jobs SET status='succeeded',stage='done' WHERE job_id=?", (job['job_id'],)); self.store.db.commit()
        self.store.set_scheduling(node['server_id'], 'retired')
        response = self.store.servers('board')
        self.assertEqual(response['retired_counts']['succeeded'], 1)
        response = self.store.servers('board', True)
        self.assertEqual(response['retired_counts']['total'], 0)
        self.assertEqual(response['servers'][0]['counts']['succeeded'], 1)

    def test_gateway_requires_distinct_secrets(self):
        invalid = Settings(mode='gateway')
        with self.assertRaises(ValueError): invalid.validate()
        valid = settings(); valid.validate()
        valid.integration_token = valid.admin_token
        with self.assertRaises(ValueError): valid.validate()


class GatewayHttpTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.settings = settings()
        self.server = create_server(port=0, directory=self.directory.name, settings=self.settings)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.opener = build_opener(ProxyHandler({}))

    def tearDown(self):
        self.server.shutdown(); self.thread.join(); self.server.server_close(); self.directory.cleanup()

    def call(self, path, body=None, token=None, headers=None, opener=None):
        headers = dict(headers or {})
        if token: headers['Authorization'] = 'Bearer ' + token
        if body is not None: headers['Content-Type'] = 'application/json'
        request = Request(self.url + path, data=encoded(body) if body is not None else None, headers=headers)
        with (opener or self.opener).open(request, timeout=5) as response:
            return response.status, json.load(response)

    def rejected(self, code, *args, **kwargs):
        with self.assertRaises(HTTPError) as caught: self.call(*args, **kwargs)
        self.assertEqual(caught.exception.code, code); caught.exception.close()

    def test_authentication_and_cookie_login(self):
        prefix = '/api/integrations/v1'
        self.rejected(401, prefix + '/servers')
        self.assertFalse(self.call('/api/session')[1]['authenticated'])
        opener = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))
        self.call('/api/session/login', {'token': self.settings.admin_token}, opener=opener)
        self.assertTrue(self.call('/api/session', opener=opener)[1]['authenticated'])
        self.assertEqual(self.call(prefix + '/servers', opener=opener)[0], 200)
        self.rejected(404, '/api/local/session', token=self.settings.admin_token)
        self.rejected(403, '/api/session/login', {'token': self.settings.admin_token}, headers={'Origin': 'http://different.example'})

    def test_node_agent_restarts_reuse_identity_and_admin_only_management(self):
        state = self.directory.name + '/agent'
        result = run_agent(self.url, 'test node', state, self.settings.enrollment_token, once=True)
        server_id = result['server_id']
        result = run_agent(self.url, 'test node restarted', state, '', once=True)
        self.assertEqual(result['server_id'], server_id)
        status, response = self.call('/api/integrations/v1/servers', token=self.settings.integration_token)
        self.assertEqual(response['registered_server_count'], 1)
        self.assertEqual(response['global_counts']['total'], 0)
        path = f'/api/integrations/v1/servers/{server_id}/scheduling'
        self.rejected(403, path, {'scheduling_status': 'disabled'}, token=self.settings.integration_token)
        self.assertEqual(self.call(path, {'scheduling_status': 'disabled'}, token=self.settings.admin_token)[0], 200)

    def test_frozen_preview_required_then_jobs_only_enter_queue(self):
        prefix = '/api/integrations/v1'
        self.rejected(404, prefix + '/actions/motion/training-jobs', {'preview_id': str(uuid4())},
                      token=self.settings.integration_token, headers={'Idempotency-Key': 'a'})
        preview = self.server.control.save_preview(self.settings.source_id, 'motion', 'rev1', 'a'*64,
                                                   {'config_hash': 'b'*64, 'compatible': True})
        status, job = self.call(prefix + '/actions/motion/training-jobs', {'preview_id': preview['preview_id']},
                               token=self.settings.integration_token, headers={'Idempotency-Key': 'a'})
        self.assertEqual(status, 202); self.assertEqual(job['status'], 'queued'); self.assertFalse(job['executor_enabled'])
        self.assertEqual(self.call(prefix + '/training-jobs', token=self.settings.integration_token)[1]['items'][0]['job_id'], job['job_id'])
        summary = self.call(prefix + '/servers', token=self.settings.integration_token)[1]
        self.assertEqual(summary['unassigned_counts']['queued'], 1)
        self.rejected(422, prefix + '/training-jobs?limit=999', token=self.settings.integration_token)

    def test_admin_changes_concurrency_within_worker_capacity(self):
        node=self.server.control.register({'display_name':'three slots','boot_id':str(uuid4()),
            'capabilities':{'max_concurrent_jobs':3}},self.settings.enrollment_token)
        path=f'/api/integrations/v1/servers/{node["server_id"]}/concurrency'
        self.rejected(403,path,{'max_concurrent_jobs':2},token=self.settings.integration_token)
        self.rejected(422,path,{'max_concurrent_jobs':4},token=self.settings.admin_token)
        status,result=self.call(path,{'max_concurrent_jobs':2},token=self.settings.admin_token)
        self.assertEqual(status,200);self.assertEqual(result['max_concurrent_jobs'],2)
        servers=self.call('/api/integrations/v1/servers',token=self.settings.integration_token)[1]
        self.assertEqual(servers['servers'][0]['max_concurrent_jobs'],2)

    def test_authenticated_video_ranges_and_unsatisfiable_requests(self):
        import hashlib
        from pathlib import Path
        control=self.server.control
        preview=control.save_preview(self.settings.source_id,'video','v1','a'*64,{})
        job=control.create_job(self.settings.source_id,'video',{'preview_id':preview['preview_id']},'video',self.url)
        aid=str(uuid4());raw=b'0123456789'
        directory=control.execution.directory/'artifacts'/job['job_id'];directory.mkdir(parents=True)
        (directory/aid).write_bytes(raw)
        with control.transaction():control.db.execute('INSERT INTO artifacts VALUES (?,?,?,?,?,1)',(aid,job['job_id'],'sim2sim.mp4',hashlib.sha256(raw).hexdigest(),len(raw)))
        path='/api/integrations/v1/training-jobs/'+job['job_id']+'/artifacts/'+aid
        self.rejected(401,path)
        for value,expected in [('bytes=2-5',b'2345'),('bytes=-3',b'789'),('bytes=7-',b'789')]:
            request=Request(self.url+path,headers={'Range':value,'Authorization':'Bearer '+self.settings.integration_token})
            with self.opener.open(request,timeout=5) as response:
                self.assertEqual(response.status,206);self.assertEqual(response.read(),expected)
                self.assertEqual(response.headers['Accept-Ranges'],'bytes')
        self.rejected(416,path,token=self.settings.integration_token,headers={'Range':'bytes=99-'})
