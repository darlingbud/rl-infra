"""Episode boundaries against a DirectRLEnv-style auto-reset fake, without IsaacLab."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

try:
    import numpy as np
    from jsonschema import Draft202012Validator
except ImportError:
    np = None

from training_console.adapters.epoch_observer import EpochObserver
from training_console.preview.assets import ASSET
from training_console.preview.protocol import Problem, validate


class Tensor(np.ndarray if np is not None else object):
    def detach(self): return self
    def cpu(self): return self


def tensor(value): return np.asarray(value).view(Tensor)


class Environment:
    def __init__(self):
        self.unwrapped = self
        self.collection_observer = None
        self.robot = SimpleNamespace(body_names=ASSET['link_names'], data=SimpleNamespace(
            body_link_pos_w=tensor(np.zeros((1, len(ASSET['link_names']), 3))),
            body_link_quat_w=tensor(np.tile([1., 0., 0., 0.], (1, len(ASSET['link_names']), 1)))))
        self.scene = SimpleNamespace(env_origins=tensor([[10., 0., 0.]]))
        self.rsi_start_frames = np.array([10]); self.frames = np.array([10])
        self.clip_ids = np.array([0]); self.clip_frame_counts = np.array([100])
        self.clip_periodic = np.array([False])
        self._metric_failed = np.array([False]); self._metric_timeout = np.array([False])
        self._termination_reasons = {'fallen': np.array([False])}
        self.end = None; self.steps = 0; self.pose(100)

    def pose(self, x): self.robot.data.body_link_pos_w[0, :, 0] = x + 10

    def _reset_idx(self, ids):
        self.frames[0] = 10; self.rsi_start_frames[0] = 10; self.steps = 0
        # Actual link poses are refreshed AFTER _reset_idx returns.

    def reset(self):
        self._reset_idx(np.array([0])); self.pose(100)

    def step(self, action=None):
        self.steps += 1; self.frames[0] += 1; self.pose(self.steps)
        self._metric_failed[0] = self.end == 'failure'
        self._metric_timeout[0] = self.end in ('timeout', 'motion_end')
        self._termination_reasons['fallen'][0] = self.end == 'failure'
        if self.end == 'motion_end': self.frames[0] = 99
        if self.collection_observer: self.collection_observer.post_physics(self, None, {})
        if self.end:
            self._reset_idx(np.array([0])); self.pose(100)
        self.end = None
        return None


@unittest.skipIf(np is None, 'Episode observer tests require numpy and jsonschema')
class EpisodeObserverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.work = Path(self.temp.name)
        self.clock = patch('training_console.adapters.epoch_observer.time.monotonic', return_value=10.)
        self.clock.start()
        self.watch(True)
        self.env = Environment()
        self.previous = SimpleNamespace(post_physics=lambda *args: None)
        self.env.collection_observer = self.previous
        config = SimpleNamespace(sim=SimpleNamespace(dt=.005, decimation=4))
        self.observer = EpochObserver(self.env, config, self.work, {'job_id':str(uuid4()), 'attempt_id':str(uuid4())})

    def tearDown(self): self.clock.stop(); self.temp.cleanup()

    def watch(self, enabled):
        (self.work/'watch.json').write_text(json.dumps({'watching':enabled, 'expires':1e20}))
        if hasattr(self, 'observer'): self.observer.watch_checked = float('-inf')

    def read(self):
        clip = json.loads((self.work/'epoch.json').read_text())
        validate(clip, ASSET, allowed_sources=('training',))
        schema = json.loads((Path(__file__).resolve().parents[2]/'contracts/epoch-clip.schema.json').read_text())
        Draft202012Validator(schema).validate(clip)
        return clip

    def test_wait_for_observed_rsi_then_cross_rollout_capture_terminal_before_reset(self):
        self.env.step(); self.observer.finish(0)
        self.assertFalse((self.work/'epoch.json').exists())  # Do not publish an in-progress tail.
        self.env.reset()
        for _ in range(2): self.env.step()
        self.observer.finish(1)
        self.assertFalse((self.work/'epoch.json').exists())  # Incomplete episode survives iteration boundary.
        self.env.step(); self.env.end='motion_end'; self.env.step(); self.observer.finish(2)
        clip = self.read()
        self.assertEqual(clip['rollout_steps'], 4); self.assertEqual(clip['duration_s'], .08)
        self.assertEqual([f['positions'][0][0] for f in clip['frames']], [100,1,2,3,4])
        self.assertEqual(clip['reset_frame_indices'], [])
        self.assertEqual(len({f['episode_id'] for f in clip['frames']}), 1)
        self.assertEqual(clip['episode']['start_iteration'], 1)
        self.assertEqual(clip['episode']['end_iteration'], 2)
        self.assertEqual(clip['episode']['rsi_start_frame'], 10)
        self.assertEqual(clip['episode']['reference_end_frame'], 99)
        self.assertEqual(clip['episode']['end_reason'], 'motion_end')

    def test_failure_and_timeout_are_complete_episodes_not_success(self):
        for iteration, reason in enumerate(('failure', 'timeout')):
            with self.subTest(reason=reason):
                self.observer.next_sample = 0
                self.env.reset(); self.env.end=reason; self.env.step(); self.observer.finish(iteration)
                clip = self.read()
                self.assertEqual(clip['episode']['end_reason'], reason)
                self.assertEqual(clip['episode']['terminated'], reason=='failure')
                self.assertEqual(clip['episode']['termination_reasons'], ['fallen'] if reason=='failure' else [])
                self.assertEqual(clip['rollout_steps'], 1)

    def test_viewer_leaves_mid_episode_discard_tail_and_wait_for_next_reset(self):
        self.env.reset(); self.env.step(); self.watch(False); self.env.step(); self.observer.finish(0)
        self.watch(True); self.env.end='failure'; self.env.step(); self.observer.finish(1)
        self.assertFalse((self.work/'epoch.json').exists())
        self.env.end='failure'; self.env.step(); self.observer.finish(2)
        self.assertEqual(self.read()['rollout_steps'],1)

    def test_size_budget_never_publishes_truncated_episode(self):
        self.observer.max_steps=2
        self.env.reset()
        for _ in range(3): self.env.step()
        self.env.end='failure'; self.env.step(); self.observer.finish(0)
        self.assertFalse((self.work/'epoch.json').exists())

    def test_multiple_completed_episodes_in_one_iteration_publish_latest_whole_one(self):
        self.env.reset(); self.env.end='failure'; self.env.step()
        self.observer.next_sample=0
        self.env.step(); self.env.end='timeout'; self.env.step(); self.observer.finish(0)
        clip=self.read()
        self.assertEqual(clip['episode']['sequence'],2)
        self.assertEqual(clip['episode']['end_reason'],'timeout')
        self.assertEqual(clip['rollout_steps'],2)
        self.assertEqual([f['positions'][0][0] for f in clip['frames']],[100,1,2])

    def test_existing_collection_observer_is_preserved(self):
        calls=[]; self.previous.post_physics=lambda *args: calls.append(args)
        self.env.step()
        self.assertEqual(len(calls),1)

    def test_episode_protocol_rejects_partial_joined_or_missing_terminal(self):
        self.env.reset(); self.env.end='failure'; self.env.step(); self.observer.finish(0)
        original=self.read()
        for change in ('partial','join','flags','iteration'):
            clip=json.loads(json.dumps(original))
            if change=='partial': clip['episode']['complete']=False
            elif change=='join': clip['frames'][-1]['episode_id']='next'; clip['reset_frame_indices']=[1]
            elif change=='flags': clip['episode']['terminated']=False; clip['episode']['truncated']=False
            else: clip['episode']['end_iteration']=99
            with self.subTest(change=change),self.assertRaises(Problem): validate(clip,ASSET)


if __name__=='__main__':unittest.main()
