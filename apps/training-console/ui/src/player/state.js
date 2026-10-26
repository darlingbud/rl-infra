export function slerp(a, b, t) {
  const normalize = q => {const n = Math.hypot(...q); return q.map(x => x / n);};
  a = normalize(a); b = normalize(b);
  let dot = a.reduce((sum, x, i) => sum + x * b[i], 0);
  if (dot < 0) {b = b.map(x => -x); dot = -dot;}
  if (dot > .9995) return normalize(a.map((x, i) => x + (b[i] - x) * t));
  const theta = Math.acos(Math.min(1, dot)), sin = Math.sin(theta);
  return a.map((x, i) => (x * Math.sin((1 - t) * theta) + b[i] * Math.sin(t * theta)) / sin);
}

export function clipLabel(clip) {
  return clip?.clip_kind === 'episode'
    ? `episode #${clip.episode.sequence} · 结束迭代 ${clip.epoch}`
    : `rollout ${clip.epoch}`;
}

export function validateClip(clip, asset) {
  const check = (condition, message) => {if (!condition) throw new Error(message);};
  check(clip.schema_version === 'epoch_preview.v1', '不支持的片段版本');
  check(Number.isInteger(clip.epoch) && clip.epoch >= 0, 'epoch 无效');
  check(['simulation', 'recording', 'training'].includes(clip.source), '数据来源无效');
  check(clip.coordinate_system === 'right_handed_z_up', '坐标系无效');
  check(clip.robot_asset_id === asset.robot_asset_id && clip.robot_asset_sha256 === asset.sha256, '机器人资产不匹配');
  check(JSON.stringify(clip.link_names) === JSON.stringify(asset.link_names), '连杆顺序不匹配');
  const n = clip.rollout_steps, dt = clip.sample_dt_s;
  check(Number.isInteger(n) && n > 0 && n <= 2999 && Number.isFinite(dt) && dt > 0, '采样步数或间隔无效');
  check(Number.isFinite(clip.duration_s) && clip.duration_s <= 60 && Math.abs(clip.duration_s - n * dt) <= 1e-6, '片段时长不匹配');
  check(Array.isArray(clip.reset_frame_indices), '重置标记缺失');
  const kind = clip.clip_kind ?? 'rollout';
  check(['rollout', 'episode'].includes(kind), '片段类型无效');
  if (kind === 'episode') {
    const episode = clip.episode;
    check(episode && episode.complete === true, '不接收未结束的 episode');
    check(clip.reset_frame_indices.length === 0, '完整 episode 不能包含下一次重置');
    check(typeof episode.episode_id === 'string' && episode.episode_id.length > 0, 'episode 身份缺失');
    check(Number.isInteger(episode.sequence) && episode.sequence > 0, 'episode 序号无效');
    check(Number.isInteger(episode.start_iteration) && episode.start_iteration >= 0 &&
      Number.isInteger(episode.end_iteration) && episode.start_iteration <= episode.end_iteration &&
      episode.end_iteration === clip.epoch, 'episode 迭代范围无效');
    for (const key of ['rsi_start_frame', 'reference_end_frame'])
      check(Number.isInteger(episode[key]) && episode[key] >= 0, '参考帧索引无效');
    check(['failure', 'motion_end', 'timeout'].includes(episode.end_reason), 'episode 结束原因无效');
    check(typeof episode.terminated === 'boolean' && typeof episode.truncated === 'boolean' &&
      (episode.terminated || episode.truncated), 'episode 未终止');
    check((episode.end_reason === 'failure') === episode.terminated, 'episode 结束标记不一致');
    check(Array.isArray(episode.termination_reasons) && episode.termination_reasons.every(r => typeof r === 'string'), '终止原因无效');
  }
  for (const key of ['frames', 'reference_frames']) {
    if (key === 'reference_frames' && clip[key] === undefined) continue;
    const frames = clip[key], resets = [];
    check(Array.isArray(frames) && frames.length === n + 1, '完整片段必须包含 N+1 帧');
    frames.forEach((frame, i) => {
      check(Number.isFinite(frame.t_s) && Math.abs(frame.t_s - i * dt) <= 1e-6, '帧时间不连续');
      check(typeof frame.episode_id === 'string' && frame.episode_id.length > 0, 'episode_id 缺失');
      if (kind === 'episode') check(frame.episode_id === clip.episode.episode_id, '不能拼接多个 episode');
      if (i && frame.episode_id !== frames[i - 1].episode_id) resets.push(i);
      for (const [field, width] of [['positions', 3], ['quaternions', 4]]) {
        check(Array.isArray(frame[field]) && frame[field].length === asset.link_names.length, '连杆数不匹配');
        for (const v of frame[field]) {
          check(Array.isArray(v) && v.length === width && v.every(Number.isFinite), '姿态数值无效');
          if (width === 4) check(Math.abs(Math.hypot(...v) - 1) <= .01, '四元数未归一化');
        }
      }
    });
    check(JSON.stringify(resets) === JSON.stringify(clip.reset_frame_indices), '重置标记与 episode 不一致');
  }
  return clip;
}

export class EpochPlayer {
  constructor(onEvent = () => {}) {
    this.current = null; this.pending = null; this.time = 0; this.loops = 0;
    this.paused = false; this.speed = 1; this.attempt = null; this.onEvent = onEvent;
  }
  setAttempt(attempt) {
    if (this.attempt === attempt) return;
    this.attempt = attempt; this.current = this.pending = null; this.time = this.loops = 0;
    this.onEvent('attempt', '切换训练 attempt，等待完整片段');
  }
  accept(clip) {
    if (clip.attempt_id !== this.attempt) return false;
    const highest = Math.max(this.current?.epoch ?? -1, this.pending?.epoch ?? -1);
    if (clip.epoch <= highest) return false;
    if (!this.current) this.activate(clip);
    else {this.pending = clip; this.onEvent('buffer', `${clipLabel(clip)} 已完整缓存，等待周期边界`);}
    return true;
  }
  activate(clip) {
    this.current = clip; this.pending = null; this.time = 0;
    this.onEvent('play', `开始循环 ${clipLabel(clip)} · ${clip.frames.length} 帧 · ${clip.duration_s.toFixed(2)} s`);
  }
  playLatest() {if (this.pending) this.activate(this.pending);}
  advance(seconds) {
    if (!this.current || this.paused || !Number.isFinite(seconds) || seconds <= 0) return;
    this.time += seconds * this.speed;
    if (this.time >= this.current.duration_s) {
      if (this.pending) {this.loops++; this.activate(this.pending);}
      else {this.loops += Math.floor(this.time / this.current.duration_s); this.time %= this.current.duration_s;}
    }
  }
  seek(time) {if (this.current) this.time = Math.max(0, Math.min(time, this.current.duration_s));}
  pose(reference = false) {
    if (!this.current) return null;
    const frames = reference ? this.current.reference_frames : this.current.frames;
    if (!frames) return null;
    const index = Math.min(Math.floor(this.time / this.current.sample_dt_s + 1e-9), frames.length - 1);
    const a = frames[index], b = frames[Math.min(index + 1, frames.length - 1)];
    const alpha = a.episode_id !== b.episode_id ? 0 : Math.max(0, Math.min(1, (this.time - a.t_s) / this.current.sample_dt_s));
    return {positions: a.positions.map((v, i) => v.map((x, j) => x + (b.positions[i][j] - x) * alpha)),
      quaternions: a.quaternions.map((v, i) => slerp(v, b.quaternions[i], alpha)),
      reset: this.current.reset_frame_indices.includes(index), frame: index, episode_id: a.episode_id};
  }
}
