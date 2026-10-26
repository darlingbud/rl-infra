"""Run from repository root: see handoff README. Uses isolated HTTP servers, no GPU."""
import base64
import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler
from uuid import uuid4
from unittest.mock import patch

from client import Client, PREFIX, read_json
from callback_receiver import make_server
from training_console.app import create_server
from training_console.settings import Settings

ROOT = Path(__file__).resolve().parents[4]
FIXTURES = Path(__file__).parent / 'fixtures'


class QuietFiles(SimpleHTTPRequestHandler):
    def log_message(self, *args): pass


class IntegrationExampleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.servers = []
        self.assets = ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(QuietFiles, directory=str(FIXTURES)))
        self.start(self.assets)
        self.settings = Settings(mode='gateway', executor_enabled=True,
            admin_token='test-admin-'+'a'*32, integration_token='test-api-'+'b'*32,
            enrollment_token='test-enroll-'+'c'*32, allowed_asset_hosts=['127.0.0.1'],
            motion_assets_dir=str(self.directory/'motions'), repository_root=str(ROOT), converter_python=os.environ.get('TRAINING_CONSOLE_CONVERSION_PYTHON','python3'))
        self.gateway = create_server(port=0, directory=self.directory/'gateway', settings=self.settings)
        self.settings.public_url = f'http://127.0.0.1:{self.gateway.server_port}'
        self.start(self.gateway)
        self.client = Client(self.settings.public_url, self.settings.integration_token)
        self.schemas = read_json(Path(__file__).parents[1]/'openapi.json')['components']['schemas']

    def start(self, server):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start(); self.servers.append((server, thread))

    def tearDown(self):
        for server, thread in reversed(self.servers):
            server.shutdown(); thread.join(); server.server_close()
            if hasattr(server, 'inbox'): server.inbox.close()
        self.temp.cleanup()

    def validate(self, name, value):
        from jsonschema import Draft202012Validator
        schema = {**self.schemas[name], 'components': {'schemas': self.schemas}}
        Draft202012Validator(schema).validate(value)

    def test_preview_submit_logs_delivery_download_ack_over_http(self):
        self.assertIn('registered_server_count', self.client.request(PREFIX+'/servers'))
        with self.assertRaises(HTTPError) as error:
            Client(self.settings.public_url, 'wrong-token').request(PREFIX+'/servers')
        self.assertEqual(error.exception.code, 401)
        previews = []
        for kind, filename in [('bundle','motion-bundle.zip'),('keyframe','keyframe-studio.npz')]:
            body = read_json(FIXTURES/f'preview-{kind}.json')
            body['trajectory']['download_url'] = f'http://127.0.0.1:{self.assets.server_port}/{filename}'
            preview = self.client.request(PREFIX+f'/actions/fixture_{kind}/training-preview', body)
            self.validate('Preview', preview)
            previews.append(preview)
            # Real conversion over the HTTP preview API, with no asset downloads.
            body['trajectory']['data_base64'] = base64.b64encode((FIXTURES/filename).read_bytes()).decode()
            body['trajectory']['download_url'] = 'ignored-even-if-invalid'
            with patch('training_console.adapters.motions.build_opener', side_effect=AssertionError('Inline must not download')):
                inline = self.client.request(PREFIX+f'/actions/fixture_{kind}/training-preview', body)
            self.validate('Preview', inline)
            self.assertEqual(inline['summary'], preview['summary'])
            self.assertEqual(inline['trajectory_sha256'], preview['trajectory_sha256'])
            if kind == 'bundle':
                self.assertEqual(inline['config_hash'], preview['config_hash'])
        self.assertFalse((self.directory/'motions').exists())
        # Execute the remainder of the simulated worker/delivery flow from inline intake.
        previews[0] = inline
        path = PREFIX+'/actions/fixture_keyframe/training-jobs'
        job = self.client.request(path, {'preview_id':previews[0]['preview_id']}, 'one-click')
        self.validate('Job',job)
        self.validate('MotionAsset',job['motion_asset'])
        asset = self.directory/'motions'/job['motion_asset']['relative_path']
        self.assertTrue((asset/'motion.npz').is_file())
        replay = self.client.request(path, {'preview_id':previews[0]['preview_id']}, 'one-click')
        self.assertEqual(job['job_id'], replay['job_id']); self.assertTrue(replay['deduplicated'])
        job_id = job['job_id']; control = self.gateway.control
        boot = str(uuid4())
        node = control.register({'display_name':'isolated-test','boot_id':boot,'capabilities':{'executor_enabled':True}}, self.settings.enrollment_token)
        worker = {'server_id':node['server_id'],'boot_id':boot,'gpu_available':True}
        assignment = control.execution.claim(node['worker_token'],worker)['assignment']
        owner = {**worker, **{key:assignment[key] for key in ('job_id','attempt_id','lease')}}
        control.execution.logs(node['worker_token'],{**owner,'entries':[{'seq':0,'stage':'training','text':'isolated HTTP contract test; no GPU'}]})
        logs = self.client.request(PREFIX+f'/training-jobs/{job_id}/logs?cursor=0')
        self.validate('Logs',logs); self.assertEqual(len(logs['items']),1)
        with self.assertRaises(HTTPError) as error:
            self.client.request(PREFIX+f'/training-jobs/{job_id}/delivery-event')
        self.assertEqual(error.exception.code,409)
        # Synthetic worker evidence tests transport/import only, never model quality.
        for name in ('sim2sim.mp4','result.json','steps.csv','resolved_config.json','policy_interface.json','job_summary.json','training.log','metrics.jsonl'):
            raw = ('isolated-test:'+name).encode()
            control.execution.artifact(node['worker_token'],{**owner,'name':name,'size_bytes':len(raw),
                'sha256':hashlib.sha256(raw).hexdigest(),'offset':0,'data':base64.b64encode(raw).decode()})
        control.execution.report(node['worker_token'],{**owner,'stage':'done','validation_status':'failed'})
        event = self.client.request(PREFIX+f'/training-jobs/{job_id}/delivery-event')
        self.validate('DeliveryEvent',event)
        output = self.directory/'downloads'
        self.assertEqual(self.client.download(event, output)['downloaded'],8)
        attachments = read_json(output/'attachments.template.json')
        with self.assertRaises(ValueError):self.client.acknowledge(event,attachments)
        for i, item in enumerate(attachments['artifacts']):item['attachment_id']=f'isolated-test-attachment-{i}'
        result = self.client.acknowledge(event,attachments)
        self.validate('AckResult',result)
        self.assertEqual(result,self.client.acknowledge(event,attachments))
        snapshot = self.client.request(PREFIX+f'/training-jobs/{job_id}')
        self.assertEqual((snapshot['status'],snapshot['delivery_status']),('validation_failed','imported'))
        bad = json.loads(json.dumps(event)); bad['artifacts'][0]['download_url']='https://untrusted.example/file'
        with self.assertRaises(ValueError):self.client.download(bad,self.directory/'bad')
        bad = json.loads(json.dumps(event)); bad['artifacts'][0]['sha256']='0'*64
        with self.assertRaises(ValueError):self.client.download(bad,self.directory/'bad-digest')
        self.assertFalse(list((self.directory/'bad-digest').glob('*.part')))

    def test_callback_is_durable_idempotent_and_conflicting_replay_rejected(self):
        token='test-callback-'+'d'*32
        server=make_server('127.0.0.1',0,self.directory/'inbox',token); self.start(server)
        event={'event_id':str(uuid4()),'job_id':str(uuid4()),'attempt_id':str(uuid4()),'delivery_id':str(uuid4()),
               'schema_version':'1','event_type':'training.artifacts_ready','artifacts':[]}
        def send(body,credential=token):
            request=Request(f'http://127.0.0.1:{server.server_port}/training/events',data=json.dumps(body).encode(),
                headers={'Content-Type':'application/json','Authorization':'Bearer '+credential,'X-Event-Id':body['event_id']})
            return build_opener(ProxyHandler({})).open(request,timeout=10)
        with self.assertRaises(HTTPError) as error:send(event,'wrong')
        self.assertEqual(error.exception.code,401)
        for _ in range(2):
            with send(event) as response:self.assertEqual(response.status,202)
        self.assertEqual(server.inbox.execute('SELECT COUNT(*) FROM events').fetchone()[0],1)
        self.assertEqual(read_json(self.directory/'inbox'/f'{event["event_id"]}.json'),event)
        with self.assertRaises(HTTPError) as error:send({**event,'source_id':'changed'})
        self.assertEqual(error.exception.code,409)


if __name__ == '__main__':unittest.main()
