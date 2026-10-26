import {request, sha256} from './api/client.js';
import {EpochPlayer, validateClip, clipLabel} from './player/state.js';
import {RobotRenderer, parseGlb} from './player/renderer.js';
import {ServersPage} from './pages/servers.js';

const $ = id => document.getElementById(id);
const player = new EpochPlayer(log);
const renderer = new RobotRenderer($('viewport'));
const serversPage=new ServersPage();
let formalJob=null;
let appMode='local',previewStarted=false,rafId=null;
let session, asset, base, snapshot, tag, subscription, autoTimer, downloading=false;
let candidate=null, selectedRaw=null, pollTimer, renewTimer, generation=0;
let downloadController=null;
let backoff=2000, pollBusy=false, publishing=false;

function log(kind, message, error=false) {
  const list = $('events'); list.querySelector('.event-placeholder')?.remove();
  const row = document.createElement('div'); row.className = 'event-row' + (error?' error':'');
  const time = document.createElement('time'); time.textContent = new Date().toLocaleTimeString('zh-CN', {hour12:false});
  const type = document.createElement('span'); type.className = 'event-kind'; type.textContent=kind.toUpperCase();
  const text = document.createElement('span'); text.textContent=message;
  row.append(time,type,text);list.prepend(row); while (list.children.length>60) list.lastChild.remove();
}
function connection(ok, text) {
  $('connection-dot').className='dot '+(ok?'green':'error'); $('connection').textContent=text;
}
function report(error) {log('error', error.message, true); $('error-banner').textContent=error.message; $('error-banner').hidden=false;}
function stopAuto() {clearInterval(autoTimer);autoTimer=null;$('auto').textContent='每 3 秒自动发布';}
function streamClosedAndLoaded() {
  return snapshot?.stream_status==='closed' && !downloading && !candidate &&
    (!snapshot.latest || [player.current?.clip_id,player.pending?.clip_id].includes(snapshot.latest.clip_id));
}
function schedulePoll() {clearTimeout(pollTimer);if(!$('preview-page').hidden&&!streamClosedAndLoaded()) pollTimer=setTimeout(poll,backoff);}

async function poll() {
  if (pollBusy || !session || $('preview-page').hidden) return;
  pollBusy=true;
  try {
    const {data,etag,notModified}=await request(base+'/preview/latest',{etag:tag});
    connection(true,formalJob?'训练网关已连接':'本地服务已连接'); backoff=2000;
    if (!notModified) {
      tag=etag;
      if (snapshot && data.stream_revision<snapshot.stream_revision) return;
      snapshot=data;
      if (session.attempt_id!==data.attempt_id) {
        generation++;downloadController?.abort();candidate=null;subscription=null;selectedRaw=null;tag=null;
        $('duplicate').disabled=true;$('stale').disabled=true;
        session.attempt_id=data.attempt_id;player.setAttempt(data.attempt_id);
      }
      $('identity').textContent=`JOB ${session.job_id.slice(0,8)} / ATTEMPT ${session.attempt_id.slice(0,8)}`;
      $('training-epoch').textContent=data.training_epoch??'—';
      $('stream-state').textContent=data.stream_status==='closed'?'流已结束 · 保留最后完整缓存':formalJob?'等待完整 episode · 旧片段持续循环':'等待新片段 · 旧片段持续循环';
      if (data.stream_status==='closed') stopAuto();
      if (data.latest && ![player.current?.clip_id,player.pending?.clip_id].includes(data.latest.clip_id)) {
        candidate=data.latest; void downloadLatest();
      }
      const next=(data.training_epoch??-1)+1;
      if (document.activeElement!==$('epoch')) $('epoch').value=next;
    }
  } catch(error) {connection(false,'连接中断 · 缓存继续播放');backoff=Math.min(backoff*2,60000);log('network',error.message,true);}
  finally {pollBusy=false;schedulePoll();}
}

async function downloadLatest() {
  if (downloading || !candidate) return;
  const descriptor=candidate, version=generation;candidate=null;downloading=true;
  downloadController=new AbortController();
  try {
    const response=await fetch(descriptor.download_url,{cache:'no-cache',signal:downloadController.signal});
    if(!response.ok) throw new Error(`片段下载 HTTP ${response.status}`);
    const declared=Number(response.headers.get('Content-Length'));
    if(declared>32*1024*1024) throw new Error('片段超过 32 MiB');
    const raw=await response.arrayBuffer();
    if(raw.byteLength>32*1024*1024 || await sha256(raw)!==descriptor.sha256) throw new Error('片段 SHA256 校验失败，保留旧缓存');
    const clip=validateClip(JSON.parse(new TextDecoder().decode(raw)),asset);
    if(clip.job_id!==session.job_id || clip.attempt_id!==descriptor.attempt_id || clip.clip_id!==descriptor.clip_id || clip.epoch!==descriptor.epoch) throw new Error('片段身份与 latest 描述不一致');
    if(version!==generation || clip.attempt_id!==session.attempt_id) return;
    if(player.accept(clip)) {selectedRaw=new TextDecoder().decode(raw);clip.received_at=descriptor.received_at;$('duplicate').disabled=false;$('stale').disabled=clip.epoch===0;log('cache',`${clipLabel(clip)} · ${raw.byteLength.toLocaleString()} bytes · SHA256 通过`);}
  } catch(error) {if(version===generation) {tag=null;report(error);}}
  finally {
    downloading=false;downloadController=null;
    if(candidate && ![player.current?.clip_id,player.pending?.clip_id].includes(candidate.clip_id)) void downloadLatest();
    else {candidate=null;schedulePoll();}
  }
}

async function renew() {
  clearTimeout(renewTimer);
  try {
    if(snapshot?.stream_status==='closed'||$('preview-page').hidden) return;
    const path=base+'/preview/subscriptions'+(subscription?`/${subscription}/renew`:'');
    const {data}=await request(path,{method:'POST',body:{}}); subscription=data.subscription_id;
  } catch(error) {subscription=null;if(error.status!==409) log('lease',error.message,true);}
  finally {if(snapshot?.stream_status!=='closed'&&!$('preview-page').hidden) renewTimer=setTimeout(renew,10000);}
}

async function mutate(path, body) {
  $('error-banner').hidden=true;
  const result=await request(path,{method:'POST',body:{expected_attempt_id:session.attempt_id,...body}});
  log('http',`POST ${path} → ${result.status} · ${JSON.stringify(result.data)}`);
  tag=null;await poll();return result;
}

async function publish() {
  if(publishing) return;
  publishing=true;$('publish').disabled=true;
  try {
    const epoch=Number($('epoch').value),steps=Number($('steps').value);
    await mutate('/api/local/demo',{epoch,steps,reset_at:$('include-reset').checked?Math.floor(steps/2):null});
  } catch(error) {stopAuto();report(error);}
  finally {publishing=false;$('publish').disabled=false;}
}

async function upload(raw) {
  const clip=JSON.parse(raw);
  const url=`${base}/attempts/${clip.attempt_id}/preview/clips/${clip.epoch}`;
  const {status,data}=await request(url,{method:'PUT',body:raw});
  log('http',`PUT epoch ${clip.epoch} → ${status} · duplicate=${data.duplicate}`);tag=null;await poll();
}

$('publish').onclick=publish;
$('auto').onclick=()=>{if(autoTimer){stopAuto();log('publish','已停止发布，当前缓存继续循环');return;}void publish();autoTimer=setInterval(publish,3000);$('auto').textContent='停止自动发布';};
$('duplicate').onclick=async()=>{try{await upload(selectedRaw);}catch(error){report(error);}};
$('stale').onclick=async()=>{try{const clip=JSON.parse(selectedRaw);clip.epoch=Math.max(0,clip.epoch-1);clip.clip_id=crypto.randomUUID();await upload(JSON.stringify(clip));}catch(error){log('reject',`预期的旧 epoch 拒绝：${error.message}`,true);}};
$('finish').onclick=async()=>{try{stopAuto();await mutate('/api/local/finish',{});}catch(error){report(error);}};
$('restart').onclick=async()=>{try{stopAuto();await mutate('/api/local/restart',{});subscription=null;await renew();}catch(error){report(error);}};
$('import').onchange=async event=>{
  try {
    const file=event.target.files[0];if(!file)return;if(file.size>32*1024*1024)throw new Error('导入文件超过 32 MiB');
    const clip=JSON.parse(await file.text());clip.job_id=session.job_id;clip.attempt_id=session.attempt_id;
    clip.original_epoch=clip.epoch;clip.original_source=clip.source;clip.epoch=Number($('epoch').value);clip.clip_id=crypto.randomUUID();clip.source='recording';
    validateClip(clip,asset);await upload(JSON.stringify(clip));log('import','录制数据绑定到当前 attempt，保留原始姿态和重置标记');
  } catch(error){report(error);}finally{event.target.value='';}
};
$('play').onclick=()=>{player.paused=!player.paused;$('play').textContent=player.paused?'▶':'Ⅱ';$('play').setAttribute('aria-label',player.paused?'继续播放':'暂停播放');};
$('speed').onchange=()=>{player.speed=Number($('speed').value);};
$('latest').onclick=()=>player.playLatest();
$('timeline').oninput=()=>player.seek(Number($('timeline').value));
$('camera-reset').onclick=()=>renderer.resetCamera();
$('clear-events').onclick=()=>{$('events').replaceChildren();};

let previous=performance.now(),lastClip=null;
function animate(now) {
  player.advance((now-previous)/1000);previous=now;
  const clip=player.current, pose=player.pose();
  renderer.draw(pose,$('reference').checked?player.pose(true):null);
  $('empty-state').hidden=!!clip;
  const episode = clip?.clip_kind==='episode' ? clip.episode : null;
  $('playing-epoch').textContent=episode?`#${episode.sequence}`:clip?.epoch??'—';
  $('pending-epoch').textContent=player.pending?.clip_kind==='episode'?`#${player.pending.episode.sequence}`:player.pending?.epoch??'—';
  $('playing-epoch').previousElementSibling.textContent=episode?'正在播放 episode':formalJob?'正在播放旧 rollout':'正在播放片段';
  $('frame-count').textContent=clip?.frames.length??'—';$('loops').textContent=player.loops;
  $('latest').disabled=!player.pending;
  $('source').textContent=clip?({simulation:'模拟数据',recording:'录制数据',training:'真实训练'}[clip.source]):'等待数据';
  $('duration').textContent=clip?`${clip.rollout_steps} 个控制步 · ${clip.duration_s.toFixed(2)} s`:'起始状态 + 全部控制步';
  const reasons={failure:'失败终止',motion_end:'轨迹结束',timeout:'超时'};
  $('playing-note').textContent=episode?`RSI 第 ${episode.rsi_start_frame} 帧 → ${reasons[episode.end_reason]} · 迭代 ${episode.start_iteration}–${episode.end_iteration}`:clip?`ENV ${clip.env_id} · ${(clip.sample_dt_s*1000).toFixed(0)} ms / step${formalJob?' · 旧采集器片段':''}`:'等待完整片段';
  $('time-current').textContent=player.time.toFixed(3)+' s';$('time-total').textContent=clip?clip.duration_s.toFixed(3)+' s':'—';
  $('timeline').max=clip?.duration_s??1;$('timeline').value=player.time;$('timeline').disabled=!clip;
  $('reset-badge').hidden=!pose?.reset;
  if(clip?.clip_id!==lastClip) {
    lastClip=clip?.clip_id;$('reset-markers').replaceChildren();
    for(const index of clip?.reset_frame_indices||[]){const marker=document.createElement('i');marker.style.left=`${index/clip.rollout_steps*100}%`;marker.title=`环境重置 ${(index*clip.sample_dt_s).toFixed(3)}s`;$('reset-markers').append(marker);}
  }
  if(clip?.received_at){const age=Math.max(0,(Date.now()-Date.parse(clip.received_at))/1000);$('received-age').textContent=`${Math.floor(age)} 秒前接收`;}
  else $('received-age').textContent='尚未接收';
  rafId=requestAnimationFrame(animate);
}

async function init() {
  try {
    const status=await request('/api/session');appMode=status.data.mode;
    $('mode-label').textContent=appMode==='gateway'?'FIXED GATEWAY':'LOCAL PROTOTYPE';
    if(!status.data.authenticated){$('preview-page').hidden=true;$('servers-page').hidden=true;$('login-panel').hidden=false;return;}
    $('login-panel').hidden=true;
    $('nav-preview').hidden=appMode==='gateway';
    const page=(appMode==='gateway'||location.hash.startsWith('#servers')||location.pathname==='/servers')?'servers':'preview';
    const jobRoute=location.hash.match(/^#training-jobs\/([0-9a-f-]{36})(?:\/preview)?$/);
    const wantsPreview=location.hash.endsWith('/preview');
    showPage(jobRoute?'servers':page);
    if(jobRoute){if(wantsPreview){const {data}=await request('/api/integrations/v1/training-jobs/'+jobRoute[1]);await openFormalPreview(data);}else await serversPage.openJob(jobRoute[1]);}
  }catch(error){report(error);}
}
async function initPreview() {
  try {
    if(formalJob){session={job_id:formalJob.job_id,attempt_id:formalJob.attempt_id};asset=(await request('/api/integrations/v1/preview-assets/go2-schematic-v1')).data;}else{const {data}=await request('/api/local/session');session=data;asset=data.asset;}
    base=`/api/integrations/v1/training-jobs/${session.job_id}`;player.setAttempt(session.attempt_id);
    const response=await fetch(asset.model_url);if(!response.ok)throw new Error('机器人模型下载失败');
    const model=await response.arrayBuffer();if(await sha256(model)!==asset.sha256)throw new Error('机器人模型摘要不一致');
    renderer.model=parseGlb(model,asset);log('asset',`已加载 ${asset.link_names.length} 个连杆 · Go2 简化 GLB 模型`);
    await poll();await renew();
  } catch(error){connection(false,'初始化失败');report(error);}
}
function showPage(page) {
  $('servers-page').hidden=page!=='servers';$('preview-page').hidden=page!=='preview';
  $('nav-servers').classList.toggle('active',page==='servers');$('nav-preview').classList.toggle('active',page==='preview');
  history.replaceState(null,'',page==='servers'?'#servers':'#preview');
  if(page==='servers'){
    serversPage.start();clearTimeout(pollTimer);clearTimeout(renewTimer);stopAuto();
    if(rafId!==null){cancelAnimationFrame(rafId);rafId=null;}
  }else{
    serversPage.stop();previous=performance.now();if(rafId===null)rafId=requestAnimationFrame(animate);
    if(!previewStarted){previewStarted=true;void initPreview();}else{void poll();void renew();}
  }
}
$('nav-servers').onclick=()=>showPage('servers');
$('nav-preview').onclick=()=>{if(appMode==='local'||formalJob)showPage('preview');};
async function openFormalPreview(job){
  formalJob=job;$('nav-preview').textContent='训练动画';generation++;downloadController?.abort();
  clearTimeout(pollTimer);clearTimeout(renewTimer);tag=snapshot=candidate=subscription=null;previewStarted=false;
  $('nav-preview').hidden=false;$('local-publisher').hidden=true;
  document.querySelector('#preview-page .tag').textContent='真实训练';
  document.querySelector('#preview-page h1').firstChild.textContent='训练 episode 回放';
  document.querySelector('#preview-page .intro').textContent='从真实 RSI 初始化到终止，跨训练 rollout 缓存完整 episode；新片段到达前循环播放旧缓存。';
  document.querySelector('#empty-state h2').textContent='等待首个完整 episode';
  const messages=$('empty-state').querySelectorAll('p');
  messages[0].textContent='观看后等待下一次真实 RSI 重置，再采集到 episode 结束。';
  messages[1].textContent='未结束的 episode 不会发布；旧任务可能仍使用 rollout 采样。';
  $('training-epoch').previousElementSibling.textContent='最近回传结束迭代';
  $('training-epoch').nextElementSibling.textContent='片段结束所在的训练迭代，非 episode 序号';
  $('pending-epoch').previousElementSibling.textContent='待切换片段';
  showPage('preview');history.replaceState(null,'','#training-jobs/'+job.job_id+'/preview');
}
window.addEventListener('open-training-preview',event=>void openFormalPreview(event.detail));
$('login-form').onsubmit=async event=>{event.preventDefault();try{await request('/api/session/login',{method:'POST',body:{token:$('login-token').value}});$('login-token').value='';await init();}catch(error){$('login-error').textContent=error.message;}};
void init();
window.addEventListener('pagehide',()=>{stopAuto();serversPage.stop();clearTimeout(pollTimer);clearTimeout(renewTimer);if(rafId!==null)cancelAnimationFrame(rafId);});
