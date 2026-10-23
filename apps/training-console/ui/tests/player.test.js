import test from 'node:test';
import assert from 'node:assert/strict';
import {EpochPlayer, slerp, validateClip} from '../src/player/state.js';

const asset={robot_asset_id:'test',sha256:'hash',link_names:['base']};
function clip(epoch=0, attempt='a', steps=24, reset=null) {
  return {schema_version:'epoch_preview.v1',clip_id:`clip-${attempt}-${epoch}`,attempt_id:attempt,
    job_id:'job',epoch,source:'simulation',env_id:0,robot_asset_id:'test',robot_asset_sha256:'hash',
    coordinate_system:'right_handed_z_up',link_names:['base'],sample_dt_s:.02,rollout_steps:steps,
    duration_s:steps*.02,reset_frame_indices:reset===null?[]:[reset],
    frames:Array.from({length:steps+1},(_,i)=>({t_s:i*.02,episode_id:i>=reset&&reset!==null?'second':'first',
      positions:[[i>=reset&&reset!==null?100+i:i,0,0]],quaternions:[[0,0,0,1]]}))};
}
function playerWith(epoch=0, steps=24) {const player=new EpochPlayer();player.setAttempt('a');player.accept(clip(epoch,'a',steps));return player;}

test('complete epochs require N+1 frames and their actual duration',()=>{
  for(const steps of [24,100,250])assert.equal(validateClip(clip(0,'a',steps),asset).frames.length,steps+1);
  const partial=clip();partial.frames.pop();assert.throws(()=>validateClip(partial,asset),/N\+1/);
});
test('without updates a full epoch loops at least ten times',()=>{
  const p=playerWith();p.advance(4.81);assert.equal(p.current.epoch,0);assert.equal(p.loops,10);assert.ok(Math.abs(p.time-.01)<1e-8);
});
test('new complete epoch switches only at cycle boundary, always newest pending',()=>{
  const p=playerWith();p.advance(.2);p.accept(clip(1));p.accept(clip(3));
  assert.equal(p.current.epoch,0);assert.equal(p.pending.epoch,3);
  p.advance(.27);assert.equal(p.current.epoch,0);p.advance(.02);assert.equal(p.current.epoch,3);assert.equal(p.time,0);
});
test('pause keeps reception live, resume continues old cycle, explicit latest jumps',()=>{
  const p=playerWith();p.advance(.1);p.paused=true;p.accept(clip(1));p.advance(5);
  assert.equal(p.time,.1);assert.equal(p.current.epoch,0);p.paused=false;p.advance(.1);assert.equal(p.current.epoch,0);
  p.playLatest();assert.equal(p.current.epoch,1);assert.equal(p.time,0);
});
test('late older epochs and old-attempt requests cannot overwrite playback',()=>{
  const p=playerWith(5);assert.equal(p.accept(clip(3)),false);p.setAttempt('b');assert.equal(p.current,null);
  assert.equal(p.accept(clip(9)),false);assert.equal(p.accept(clip(0,'b')),true);
});
test('episode resets are never interpolated into physical motion',()=>{
  const p=new EpochPlayer();p.setAttempt('a');p.accept(clip(0,'a',24,12));
  p.seek(.23);assert.equal(p.pose().positions[0][0],11); // hold old state until reset at .24
  p.seek(.24);assert.equal(p.pose().positions[0][0],112);assert.equal(p.pose().reset,true);
});
test('ordinary frames interpolate positions and shortest-path quaternions',()=>{
  const p=playerWith();p.seek(.01);assert.equal(p.pose().positions[0][0],.5);
  const result=slerp([0,0,0,1],[0,0,0,-1],.5);assert.deepEqual(result,[0,0,0,1]);
});
test('rendering malformed reset and zero quaternion is rejected',()=>{
  const c=clip(0,'a',24,12);c.reset_frame_indices=[];assert.throws(()=>validateClip(c,asset),/重置/);
  const d=clip();d.frames[0].quaternions[0]=[0,0,0,0];assert.throws(()=>validateClip(d,asset),/四元数/);
});

function episodeClip(epoch=3, sequence=1, steps=150) {
  const c=clip(epoch,'a',steps);c.clip_kind='episode';
  c.episode={episode_id:'first',sequence,complete:true,start_iteration:0,end_iteration:epoch,
    rsi_start_frame:12,reference_end_frame:12+steps,end_reason:'failure',
    termination_reasons:['fallen'],terminated:true,truncated:false};
  return c;
}
test('full episode spans iterations, loops and switches only after its actual end',()=>{
  const p=new EpochPlayer();p.setAttempt('a');
  assert.equal(validateClip(episodeClip(),asset).duration_s,3);
  p.accept(episodeClip());p.advance(1);p.accept(episodeClip(8,2,200));
  p.advance(1.9);assert.equal(p.current.episode.sequence,1);
  p.advance(.2);assert.equal(p.current.episode.sequence,2);assert.equal(p.time,0);
  p.advance(8.1);assert.equal(p.current.episode.sequence,2);assert.ok(Math.abs(p.time-.1)<1e-8);
});
test('episode clips reject reset-spliced frames, partial metadata and nonterminal flags',()=>{
  for (const mutate of [
    c=>{c.episode.complete=false;},
    c=>{c.frames[2].episode_id='next';c.reset_frame_indices=[2,3];},
    c=>{c.episode.terminated=false;},
    c=>{c.episode.end_iteration=100;},
  ]) {const c=episodeClip();mutate(c);assert.throws(()=>validateClip(c,asset));}
});
