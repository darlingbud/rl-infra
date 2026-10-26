"""Validate complete episodes and legacy rollout clips; preserve saved bytes."""
import json
import math
from uuid import UUID

MAX_BYTES = 32 * 1024 * 1024
SCHEMA_VERSION = 'epoch_preview.v1'


class Problem(Exception):
    def __init__(self, status, code, message, field=None):
        super().__init__(message)
        self.status, self.code, self.message, self.field = status, code, message, field

    def payload(self):
        return {'error': {'code': self.code, 'message': self.message,
                          'fields': [self.field] if self.field else []}}


def require(ok, field, message):
    if not ok:
        raise Problem(422, 'INVALID_CLIP', message, field)


def uuid_string(value, field):
    try:
        require(isinstance(value, str), field, 'Expected a UUID string')
        require(str(UUID(value)) == value, field, 'Expected a canonical UUID')
    except (ValueError, AttributeError):
        require(False, field, 'Expected a canonical UUID')
    return value


def _object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, key, 'Duplicate JSON key')
        result[key] = value
    return result


def decode(raw):
    if len(raw) > MAX_BYTES:
        raise Problem(413, 'CLIP_TOO_LARGE', 'JSON exceeds 32 MiB')
    try:
        value = json.loads(raw, object_pairs_hook=_object,
                           parse_constant=lambda value: require(False, value, 'Non-finite JSON value'))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise Problem(422, 'INVALID_CLIP', 'Invalid UTF-8 JSON document') from exc
    require(isinstance(value, dict), '$', 'Expected a JSON object')
    return value


def finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def integer(value, low=0, high=None):
    return type(value) is int and value >= low and (high is None or value <= high)


def validate(clip, asset, *, job_id=None, attempt_id=None, epoch=None, allowed_sources=None):
    require(clip.get('schema_version') == SCHEMA_VERSION, 'schema_version', 'Unsupported schema')
    for field in ('job_id', 'attempt_id', 'clip_id'):
        uuid_string(clip.get(field), field)
    for field, expected in (('job_id', job_id), ('attempt_id', attempt_id), ('epoch', epoch)):
        if expected is not None:
            require(clip.get(field) == expected, field, 'URL and document identity differ')
    require(integer(clip.get('epoch'), high=2**63-1), 'epoch', 'Expected an integer in 0..2^63-1')
    require(integer(clip.get('env_id'), high=2**31-1), 'env_id', 'Expected a non-negative environment index')
    require(clip.get('source') in (allowed_sources or ('simulation', 'recording', 'training')),
            'source', 'Source is not allowed for this session')
    require(clip.get('coordinate_system') == 'right_handed_z_up', 'coordinate_system', 'Expected Z-up right-handed coordinates')
    require(clip.get('robot_asset_id') == asset['robot_asset_id'], 'robot_asset_id', 'Unknown robot asset')
    require(clip.get('robot_asset_sha256') == asset['sha256'], 'robot_asset_sha256', 'Asset hash mismatch')
    names = clip.get('link_names')
    require(names == asset['link_names'], 'link_names', 'Link order must match the registered model')
    require(0 < len(names) <= 128, 'link_names', 'Invalid link count')
    steps, dt = clip.get('rollout_steps'), clip.get('sample_dt_s')
    require(integer(steps, 1, 2999), 'rollout_steps', 'Expected 1..2999 steps')
    require(finite(dt) and dt > 0, 'sample_dt_s', 'Expected a positive finite control timestep')
    duration = clip.get('duration_s')
    require(finite(duration) and 0 < duration <= 60 and abs(duration - steps * dt) <= 1e-6,
            'duration_s', 'Duration must equal rollout_steps * sample_dt_s and be <= 60 s')
    resets = clip.get('reset_frame_indices')
    require(isinstance(resets, list) and all(integer(i, 1, steps) for i in resets),
            'reset_frame_indices', 'Expected indices of reset frames inside the window')
    require(resets == sorted(set(resets)), 'reset_frame_indices', 'Reset indices must be unique and ordered')
    kind = clip.get('clip_kind', 'rollout')
    require(kind in ('rollout', 'episode'), 'clip_kind', 'Unknown clip kind')
    if kind == 'episode':
        episode = clip.get('episode')
        require(isinstance(episode, dict), 'episode', 'Complete episode metadata required')
        require(episode.get('complete') is True, 'episode.complete', 'Partial episodes cannot be published')
        require(resets == [], 'reset_frame_indices', 'Complete episode must not include an automatic reset')
        require(isinstance(episode.get('episode_id'), str) and 0 < len(episode['episode_id']) <= 128,
                'episode.episode_id', 'Episode identity required')
        require(integer(episode.get('sequence'), 1), 'episode.sequence', 'Positive episode sequence required')
        start, end = episode.get('start_iteration'), episode.get('end_iteration')
        require(integer(start) and integer(end) and start <= end == clip['epoch'],
                'episode.end_iteration', 'Episode iteration range must end at publication epoch')
        for key in ('rsi_start_frame', 'reference_end_frame'):
            require(integer(episode.get(key)), 'episode.' + key, 'Reference frame index required')
        reason = episode.get('end_reason')
        require(reason in ('failure', 'motion_end', 'timeout'), 'episode.end_reason', 'Episode termination required')
        failed, timeout = episode.get('terminated'), episode.get('truncated')
        require(type(failed) is bool and type(timeout) is bool and (failed or timeout),
                'episode.terminated', 'Actual terminal flags required')
        require((reason == 'failure') == failed, 'episode.end_reason', 'Failure reason and flag differ')
        require(isinstance(episode.get('termination_reasons'), list)
                and all(isinstance(r, str) for r in episode['termination_reasons']),
                'episode.termination_reasons', 'Expected termination reason names')
    for key in ('frames', 'reference_frames'):
        if key not in clip and key == 'reference_frames':
            continue
        frames = clip.get(key)
        require(isinstance(frames, list) and len(frames) == steps + 1, key, 'A complete clip requires N+1 state frames')
        changed = []
        for index, frame in enumerate(frames):
            path = f'{key}[{index}]'
            require(isinstance(frame, dict), path, 'Expected a frame object')
            t = frame.get('t_s')
            require(finite(t) and abs(t - index * dt) <= 1e-6, path + '.t_s', 'Missing or irregular control-step timestamp')
            episode = frame.get('episode_id')
            require(isinstance(episode, str) and 0 < len(episode) <= 128, path + '.episode_id', 'Expected an episode identifier')
            if kind == 'episode':
                require(episode == clip['episode']['episode_id'], path + '.episode_id', 'Cannot join different episodes')
            if index and episode != frames[index - 1]['episode_id']:
                changed.append(index)
            for field, width in (('positions', 3), ('quaternions', 4)):
                vectors = frame.get(field)
                require(isinstance(vectors, list) and len(vectors) == len(names), path + '.' + field, 'Link count mismatch')
                for vector in vectors:
                    require(isinstance(vector, list) and len(vector) == width and all(finite(x) for x in vector),
                            path + '.' + field, f'Expected finite vectors of width {width}')
                    if width == 4:
                        norm = math.sqrt(sum(x * x for x in vector))
                        require(abs(norm - 1) <= .01, path + '.quaternions', 'Quaternion must have unit norm within 0.01')
        require(changed == resets, key + '.episode_id', 'Episode boundaries must exactly match reset_frame_indices')
    return clip
