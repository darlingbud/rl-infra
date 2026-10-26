"""Watch one actual RSI episode across rollouts, including its pre-reset terminal state."""
import json
import time
from uuid import uuid4
from ..preview.assets import ASSET


class EpochObserver:
    """Compatibility name; clips now contain complete episodes, never partial rollouts."""
    def __init__(self, env, config, work, assignment, start_iteration=0):
        self.env, self.work, self.assignment = env, work, assignment
        self.target = env.unwrapped
        self.dt = float(config.sim.dt * config.sim.decimation)
        self.max_steps = min(2999, int(60 / self.dt))
        self.iteration = int(start_iteration)
        self.frames = []
        self.completed = None
        self.pending_start = False
        self.sequence = 0
        self.next_sample = 0.
        self.watch_checked = float('-inf')
        self.watching = False
        self.body_ids = [list(self.target.robot.body_names).index(name) for name in ASSET['link_names']]
        previous_observer = self.target.collection_observer
        original_step, original_reset = env.step, self.target._reset_idx

        class ObserverChain:
            def post_physics(_, target, reward, components):
                if previous_observer is not None:
                    previous_observer.post_physics(target, reward, components)
                self.post_physics(target)

        self.target.collection_observer = ObserverChain()

        def reset(env_ids):
            result = original_reset(env_ids)
            if self.watch_enabled() and (env_ids is None or bool((env_ids == 0).any())):
                # Link poses become fresh after DirectRLEnv's reset/forward/update.
                # Capture on the next pre-step, not inside _reset_idx.
                self.frames = []
                self.pending_start = True
            return result

        def step(*args, **kwargs):
            if not self.watch_enabled():
                self.frames = []
                self.pending_start = False
                self.completed = None
            elif self.pending_start:
                self.pending_start = False
                if time.monotonic() >= self.next_sample:
                    self.sequence += 1
                    self.episode_id = 'episode-' + str(uuid4())
                    self.start_iteration = self.iteration
                    self.rsi_start_frame = int(self.target.rsi_start_frames[0].item())
                    self.frames = [self.frame(0)]
            return original_step(*args, **kwargs)

        self.target._reset_idx = reset
        env.step = step

    def watch_enabled(self):
        now = time.monotonic()
        if now - self.watch_checked >= .5:
            self.watch_checked = now
            try:
                watch = json.loads((self.work / 'watch.json').read_text())
                self.watching = watch['watching'] and watch['expires'] > time.time()
            except (OSError, ValueError, KeyError):
                self.watching = False
        return self.watching

    def frame(self, index):
        robot = self.target.robot
        positions = (robot.data.body_link_pos_w[0, self.body_ids] - self.target.scene.env_origins[0]).detach().cpu().tolist()
        quats = robot.data.body_link_quat_w[0, self.body_ids].detach().cpu().tolist()
        return {'t_s': index * self.dt, 'episode_id': self.episode_id, 'positions': positions,
                'quaternions': [[q[1], q[2], q[3], q[0]] for q in quats]}

    def post_physics(self, target):
        """Called after physics/reward, before automatic reset; captures actual terminal poses."""
        if not self.frames:
            return
        if not self.watch_enabled() or len(self.frames) > self.max_steps:
            self.frames = []  # Never publish a truncated episode as complete.
            return
        self.frames.append(self.frame(len(self.frames)))
        failed, timeout = bool(target._metric_failed[0]), bool(target._metric_timeout[0])
        if not (failed or timeout):
            return
        end_frame = int(target.frames[0].item())
        clip_id = int(target.clip_ids[0].item())
        motion_end = (not bool(target.clip_periodic[clip_id])
                      and end_frame >= int(target.clip_frame_counts[clip_id].item()) - 1)
        reasons = [key for key, mask in target._termination_reasons.items() if bool(mask[0])]
        end_reason = 'failure' if failed else ('motion_end' if motion_end else 'timeout')
        self.completed = {'frames': self.frames, 'episode': {
            'episode_id': self.episode_id, 'sequence': self.sequence, 'complete': True,
            'start_iteration': self.start_iteration, 'end_iteration': self.iteration,
            'rsi_start_frame': self.rsi_start_frame, 'reference_end_frame': end_frame,
            'end_reason': end_reason, 'termination_reasons': reasons,
            'terminated': failed, 'truncated': timeout}}
        self.frames = []
        self.next_sample = time.monotonic() + 2

    def finish(self, epoch):
        """Publish latest completed episode once per iteration; keep unfinished episode intact."""
        if self.completed is not None and self.watch_enabled():
            frames, episode = self.completed['frames'], self.completed['episode']
            steps = len(frames) - 1
            clip = {'schema_version': 'epoch_preview.v1', 'clip_kind': 'episode',
                    'clip_id': str(uuid4()), 'job_id': self.assignment['job_id'],
                    'attempt_id': self.assignment['attempt_id'], 'epoch': int(epoch),
                    'source': 'training', 'env_id': 0, 'episode': episode,
                    'robot_asset_id': ASSET['robot_asset_id'], 'robot_asset_sha256': ASSET['sha256'],
                    'coordinate_system': 'right_handed_z_up', 'link_names': ASSET['link_names'],
                    'sample_dt_s': self.dt, 'rollout_steps': steps, 'duration_s': steps * self.dt,
                    'reset_frame_indices': [], 'frames': frames}
            temporary = self.work / 'epoch.tmp'
            temporary.write_text(json.dumps(clip, allow_nan=False))
            temporary.replace(self.work / 'epoch.json')
        self.completed = None
        self.iteration = int(epoch) + 1
