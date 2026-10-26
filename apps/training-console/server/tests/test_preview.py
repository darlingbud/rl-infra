import hashlib
import json
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4
from unittest.mock import patch

from training_console.app import create_server, encoded
from training_console.preview.assets import ASSET, MODEL
from training_console.preview.demo import make_clip
from training_console.preview.protocol import Problem, decode, validate
from training_console.preview.store import ClipStore


class ProtocolTests(unittest.TestCase):
    def clip(self, **kwargs):
        return make_clip(str(uuid4()), str(uuid4()), **kwargs)

    def test_complete_rollout_changes_duration_with_steps(self):
        for steps in (24, 100, 250):
            clip = self.clip(steps=steps)
            validate(clip, ASSET)
            self.assertEqual(len(clip['frames']), steps + 1)
            self.assertAlmostEqual(clip['duration_s'], steps * .02)
            self.assertEqual(clip['frames'][-1]['t_s'], clip['duration_s'])

    def test_half_epoch_missing_endpoint_is_rejected(self):
        clip = self.clip()
        clip['frames'].pop()
        with self.assertRaisesRegex(Problem, r'N\+1'):
            validate(clip, ASSET)

    def test_reset_boundaries_must_match_actual_episode_changes(self):
        clip = self.clip(reset_at=12)
        validate(clip, ASSET)
        self.assertEqual(clip['reset_frame_indices'], [12])
        clip['reset_frame_indices'] = []
        with self.assertRaisesRegex(Problem, 'Episode boundaries'):
            validate(clip, ASSET)

    def test_bad_pose_and_wrong_asset_are_rejected(self):
        for field, value in [('robot_asset_sha256', '0'*64), ('duration_s', .5), ('sample_dt_s', True)]:
            clip = self.clip()
            clip[field] = value
            with self.assertRaises(Problem):
                validate(clip, ASSET)
        clip = self.clip()
        clip['frames'][1]['quaternions'][0] = [0, 0, 0, 0]
        with self.assertRaises(Problem):
            validate(clip, ASSET)

    def test_duplicate_keys_non_finite_and_invalid_document(self):
        for raw in (b'{"epoch":1,"epoch":2}', b'{"x":NaN}', b'[]', b'{'):
            with self.assertRaises(Problem):
                decode(raw)

    def test_large_numbers_and_invalid_integer_types(self):
        for key, value in [('epoch', 2**63), ('env_id', True), ('duration_s', 10**400)]:
            clip = self.clip()
            clip[key] = value
            with self.assertRaises(Problem):
                validate(clip, ASSET)

    def test_glb_header_and_registered_digest(self):
        self.assertEqual(MODEL[:4], b'glTF')
        self.assertEqual(hashlib.sha256(MODEL).hexdigest(), ASSET['sha256'])


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = ClipStore(self.temp.name)
        self.session = self.store.session()
        self.job, self.attempt = self.session['job_id'], self.session['attempt_id']

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def raw(self, epoch):
        return encoded(make_clip(self.job, self.attempt, epoch=epoch))

    def publish(self, raw):
        clip = json.loads(raw)
        return self.store.publish(raw, self.job, clip['attempt_id'], clip['epoch'])

    def test_atomic_publication_immutable_retry_and_stale(self):
        raw = self.raw(2)
        status, desc = self.publish(raw)
        self.assertEqual(status, 201)
        self.publish(self.raw(5))
        status, retry = self.publish(raw)
        self.assertEqual(status, 200)
        self.assertTrue(retry['duplicate'])
        self.assertEqual(self.store.latest(self.job)['latest']['epoch'], 5)
        stored, digest = self.store.read(self.job, self.attempt, desc['clip_id'])
        self.assertEqual(stored, raw)
        self.assertEqual(hashlib.sha256(stored).hexdigest(), digest)
        for epoch, code in ((2, 'CLIP_CONFLICT'), (3, 'STALE_EPOCH')):
            with self.assertRaises(Problem) as caught:
                self.publish(self.raw(epoch))
            self.assertEqual(caught.exception.code, code)

    def test_partial_upload_keeps_latest_and_persistence(self):
        self.publish(self.raw(1))
        before = self.store.latest(self.job)
        with self.assertRaises(Problem):
            self.store.publish(self.raw(2)[:-10], self.job, self.attempt, 2)
        self.assertEqual(before, self.store.latest(self.job))
        self.store.close()
        self.store = ClipStore(self.temp.name)
        self.assertEqual(self.store.latest(self.job), before)

    def test_restart_isolates_attempt_and_close_prevents_new_writes(self):
        raw = self.raw(1)
        _, old = self.publish(raw)
        restarted = self.store.restart(self.job, self.attempt)
        self.assertIsNone(restarted['latest'])
        with self.assertRaises(Problem) as caught:
            self.publish(self.raw(2))
        self.assertEqual(caught.exception.code, 'ATTEMPT_CHANGED')
        self.assertEqual(self.store.read(self.job, self.attempt, old['clip_id'])[0], raw)
        new_attempt = restarted['attempt_id']
        finished = self.store.finish(self.job, new_attempt)
        self.assertEqual(finished['stream_status'], 'closed')
        new_raw = encoded(make_clip(self.job, new_attempt, epoch=0))
        with self.assertRaisesRegex(Problem, 'closed'):
            self.store.publish(new_raw, self.job, new_attempt, 0)

    def test_concurrent_writes_cannot_rollback_latest(self):
        errors = []
        def publish(epoch):
            try:
                self.publish(self.raw(epoch))
            except Problem as exc:
                errors.append(exc.code)
        threads = [threading.Thread(target=publish, args=(i,)) for i in range(8)]
        for thread in threads: thread.start()
        for thread in threads: thread.join()
        self.assertEqual(self.store.latest(self.job)['latest']['epoch'], 7)
        self.assertTrue(all(code == 'STALE_EPOCH' for code in errors))

    def test_subscriptions_share_stream(self):
        sub = self.store.subscribe(self.job)
        self.store.subscribe(self.job, sub['subscription_id'])
        self.store.subscribe(self.job)
        self.assertEqual(self.store.subscribers(self.job), 2)

    def test_expired_subscriptions_do_not_keep_sampling_enabled(self):
        sub = self.store.subscribe(self.job)
        with patch('training_console.preview.store.time.time', return_value=10**12):
            self.assertEqual(self.store.subscribers(self.job), 0)
            with self.assertRaises(Problem) as caught:
                self.store.subscribe(self.job, sub['subscription_id'])
            self.assertEqual(caught.exception.code, 'SUBSCRIPTION_EXPIRED')


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.server = create_server(port=0, directory=cls.temp.name)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f'http://127.0.0.1:{cls.server.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()
        cls.temp.cleanup()

    def request(self, path, body=None, method=None, headers=None):
        headers = headers or {}
        if body is not None:
            headers['Content-Type'] = 'application/json'
        request = Request(self.url + path, data=body, method=method, headers=headers)
        return urlopen(request, timeout=5)

    def setUp(self):
        session = self.server.store.session()
        self.server.store.restart(session['job_id'], session['attempt_id'])

    def test_complete_upload_roundtrip_and_invalid_publication_keeps_latest(self):
        session = self.server.store.session()
        job, attempt = session['job_id'], session['attempt_id']
        base = f'/api/integrations/v1/training-jobs/{job}'
        raw = encoded(make_clip(job, attempt, epoch=10))
        path = base + f'/attempts/{attempt}/preview/clips/10'
        with self.request(path, raw, 'PUT') as response:
            self.assertEqual(response.status, 201)
            descriptor = json.load(response)
        with self.request(descriptor['download_url']) as response:
            self.assertEqual(response.read(), raw)
            tag = response.headers['ETag']
        with self.request(path, raw, 'PUT') as response:
            self.assertTrue(json.load(response)['duplicate'])
        with self.assertRaises(HTTPError) as caught:
            self.request(descriptor['download_url'], headers={'If-None-Match': tag})
        self.assertEqual(caught.exception.code, 304)
        caught.exception.close()
        bad = encoded(make_clip(job, attempt, epoch=11))[:-8]
        with self.assertRaises(HTTPError) as caught:
            self.request(base + f'/attempts/{attempt}/preview/clips/11', bad, 'PUT')
        self.assertEqual(caught.exception.code, 422)
        caught.exception.close()
        with self.request(base + '/preview/latest') as response:
            self.assertEqual(json.load(response)['latest']['epoch'], 10)

    def test_complete_episode_http_roundtrip_rejects_partial_without_replacing_latest(self):
        session = self.server.store.session()
        job, attempt = session['job_id'], session['attempt_id']
        base = f'/api/integrations/v1/training-jobs/{job}'
        clip = make_clip(job, attempt, epoch=12, steps=150)
        clip['clip_kind'] = 'episode'
        clip['episode'] = {'episode_id': clip['frames'][0]['episode_id'], 'sequence': 1,
            'complete': True, 'start_iteration': 5, 'end_iteration': 12,
            'rsi_start_frame': 20, 'reference_end_frame': 170, 'end_reason': 'timeout',
            'termination_reasons': [], 'terminated': False, 'truncated': True}
        raw = encoded(clip)
        with self.request(base + f'/attempts/{attempt}/preview/clips/12', raw, 'PUT') as response:
            descriptor = json.load(response)
            self.assertEqual(response.status, 201)
        with self.request(descriptor['download_url']) as response:
            self.assertEqual(response.read(), raw)
        clip['epoch'] = clip['episode']['end_iteration'] = 13
        clip['clip_id'] = str(uuid4()); clip['episode']['complete'] = False
        with self.assertRaises(HTTPError) as caught:
            self.request(base + f'/attempts/{attempt}/preview/clips/13', encoded(clip), 'PUT')
        self.assertEqual(caught.exception.code, 422); caught.exception.close()
        with self.request(base + '/preview/latest') as response:
            self.assertEqual(json.load(response)['latest']['clip_id'], descriptor['clip_id'])

    def test_frontend_and_etag_cover_stream_closure(self):
        with self.request('/') as response:
            self.assertIn('训练动画实验台', response.read().decode())
        with self.request('/api/local/session') as response:
            session = json.load(response)
        base = '/api/integrations/v1/training-jobs/' + session['job_id']
        with self.request(base + '/preview/latest') as response:
            tag = response.headers['ETag']
            self.assertIsNone(json.load(response)['latest'])
        with self.assertRaises(HTTPError) as caught:
            self.request(base + '/preview/latest', headers={'If-None-Match': tag})
        self.assertEqual(caught.exception.code, 304)
        caught.exception.close()
        raw = encoded({'expected_attempt_id': session['attempt_id']})
        with self.request('/api/local/finish', raw, 'POST'):
            pass
        with self.request(base + '/preview/latest', headers={'If-None-Match': tag}) as response:
            self.assertNotEqual(tag, response.headers['ETag'])
            self.assertEqual(json.load(response)['stream_status'], 'closed')

    def test_cross_origin_and_real_training_source_rejected(self):
        with self.request('/api/local/session') as response:
            session = json.load(response)
        raw = encoded({'expected_attempt_id': session['attempt_id']})
        with self.assertRaises(HTTPError) as caught:
            self.request('/api/local/restart', raw, 'POST', {'Origin': 'https://unrelated.example'})
        self.assertEqual(caught.exception.code, 403)
        caught.exception.close()
        clip = make_clip(session['job_id'], session['attempt_id'])
        clip['source'] = 'training'
        path = f'/api/integrations/v1/training-jobs/{session["job_id"]}/attempts/{session["attempt_id"]}/preview/clips/0'
        with self.assertRaises(HTTPError) as caught:
            self.request(path, encoded(clip), 'PUT')
        self.assertEqual(caught.exception.code, 422)
        caught.exception.close()


if __name__ == '__main__':
    unittest.main()
