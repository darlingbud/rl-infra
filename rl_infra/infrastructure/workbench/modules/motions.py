"""轨迹浏览器模块：列出 `assets/motions` 下全部轨迹，按需用 MuJoCo 渲染预览。

由 `tools/motion_browser/server.py` 迁入（原脚本保留为兼容包装），接口路径统一到
`/api/motions/*`，媒体仍走 `/media/*`（支持 Range，便于拖动进度条）。
渲染仍是子进程调用 `scripts/play_motion.sh --video`，用 `SIM2REAL_PYTHON`（默认 m2kdr）。
"""
import json
import os
import queue
import re
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path

SAFE = re.compile(r'^[A-Za-z0-9_./-]+$')
DEFAULT_PLAYER = Path.home() / 'miniconda3/envs/m2kdr/bin/python'

MODULE_CSS = """
/* 轨迹页：复用 design.css 的 .row/.input/.btn/.chip/.card/.empty，
   这里只描述本页结构与 uPlot 之外的特有元素（一律用令牌，不写死颜色/字号）。 */
.motions-page .head { display:flex; flex-direction:column; gap:var(--sp-2);
        padding:var(--sp-3) var(--sp-4); border-bottom:1px solid var(--line); }
.motions-page .head .search { flex:1 1 240px; }
.motions-page .main { padding:var(--sp-4) var(--sp-4) var(--sp-5); }
/* 分组标题：左侧标题、右侧一条细线 */
.motions-page h2 { display:flex; align-items:center; gap:var(--sp-2);
        margin:var(--sp-5) 0 var(--sp-3); font-size:var(--fs-md); font-weight:var(--fw-medium);
        color:var(--fg-muted); }
.motions-page h2:first-child { margin-top:0; }
.motions-page h2::after { content:""; flex:1; height:1px; background:var(--line); }
/* 清单：auto-fill（列数随宽度变化，条目不会被拉宽） */
.motions-page .grid { grid-template-columns:repeat(auto-fill, minmax(280px, 1fr)); }
/* 条目卡片：铺满视频，所以自己控制内边距 */
.motions-page .card { display:flex; flex-direction:column; padding:0; overflow:hidden; }
.motions-page .card.active { border-color:var(--accent); box-shadow:0 0 0 1px var(--accent); }
.motions-page .card .body { padding:var(--sp-3); }
.motions-page .name { font-size:var(--fs-md); word-break:break-all; }
.motions-page .meta { display:flex; flex-wrap:wrap; gap:var(--sp-1); margin-top:var(--sp-2); }
.motions-page .meta span { display:inline-flex; align-items:center; padding:1px var(--sp-2);
        border:1px solid var(--line); border-radius:var(--r-pill); background:var(--surface-2);
        color:var(--fg-muted); font-size:var(--fs-xs); line-height:1.6; }
.motions-page .foot { display:flex; align-items:center; justify-content:space-between;
        gap:var(--sp-2); padding:var(--sp-2) var(--sp-3);
        border-top:1px solid var(--line); background:var(--surface-2); }
.motions-page .status { font-size:var(--fs-sm); color:var(--fg-muted); }
.motions-page .status.ok { color:var(--ok); }
.motions-page .status.busy { color:var(--warn); }
.motions-page .status.bad { color:var(--bad); }
.motions-page video { width:100%; display:block; background:#000; aspect-ratio:4 / 3; }
"""

FRAGMENT = """<div class="motions-page">
  <div class="head">
    <div class="row">
      <span class="chip count">加载中…</span>
      <input type="search" class="input search" placeholder="按名称过滤，例如 yaw / dance_a1 / p140">
      <button class="btn renderAll">渲染当前可见</button>
      <button class="btn refresh">刷新列表</button>
    </div>
    <div class="muted xs">预览由 MuJoCo 离线渲染（<code>play_motion.sh --video</code>，960×720 @50fps），
      首次约 5–8 秒，之后走缓存；交互式窗口播放：<code>./scripts/play_motion.sh &lt;轨迹名&gt;</code></div>
  </div>
  <div class="main"><div class="empty">正在读取轨迹清单…</div></div>
</div>
"""

SCRIPT = r"""
const BASE = '/api/motions';
const state = { motions: [], jobs: {}, cards: new Map(), filter: '', root: null, stopped: false };
const fmt = (v, digits = 2) => (v === null || v === undefined) ? '—' : Number(v).toFixed(digits);

function badge(job, cached) {
  if (job && job.state === 'ready') return ['已就绪', 'ok'];
  if (job && job.state === 'running') return ['渲染中…', 'busy'];
  if (job && job.state === 'queued') return ['排队中', 'busy'];
  if (job && job.state === 'failed') return ['渲染失败', 'bad'];
  if (cached) return ['已缓存', 'ok'];
  return ['未渲染', ''];
}

function card(m) {
  const el = document.createElement('div');
  el.className = 'card';
  el.dataset.name = m.name.toLowerCase();
  const meta = [
    m.frames ? m.frames + ' 帧' : null,
    m.fps ? m.fps + ' fps' : null,
    m.span_s ? fmt(m.span_s) + ' s' : null,
    m.loop ? 'loop=' + m.loop : null,
    m.adapter || null,
  ].filter(Boolean).map(t => '<span>' + t + '</span>').join('');
  el.innerHTML =
    '<div class="body">' +
      '<div class="name">' + m.name + '</div>' +
      '<div class="meta">' + (meta || '<span>无元数据</span>') + '</div>' +
    '</div>' +
    '<div class="foot">' +
      '<span class="status">未渲染</span>' +
      '<button class="play primary">▶ 播放</button>' +
    '</div>';
  el.querySelector('.play').addEventListener('click', () => play(m.name));
  state.cards.set(m.name, el);
  return el;
}

function apply(m, job) {
  const el = state.cards.get(m.name);
  if (!el) return;
  const info = badge(job, m.cached || (job && job.state === 'ready'));
  const status = el.querySelector('.status');
  status.textContent = info[0] + (job && job.ms ? ' · ' + (job.ms / 1000).toFixed(1) + 's' : '');
  status.className = 'status ' + info[1];
  const button = el.querySelector('.play');
  button.disabled = job && (job.state === 'queued' || job.state === 'running');
  el.classList.toggle('active', !!(job && job.state === 'running'));
  const url = (job && job.url) || (m.cached && m.cached.url);
  if (url && el.dataset.url !== url) {
    el.dataset.url = url;
    let video = el.querySelector('video');
    if (!video) {
      video = document.createElement('video');
      video.controls = true; video.loop = true; video.muted = true;
      video.playsInline = true; video.preload = 'metadata';
      el.insertBefore(video, el.querySelector('.foot'));
    }
    video.src = url;
  }
}

async function play(name, autoplay) {
  const el = state.cards.get(name);
  const button = el && el.querySelector('.play');
  if (button) button.disabled = true;
  const response = await fetch(BASE + '/render?name=' + encodeURIComponent(name), {method: 'POST'});
  const payload = await response.json();
  if (!response.ok) { alert(payload.error || '渲染失败'); if (button) button.disabled = false; return; }
  state.jobs[name] = payload;
  apply(state.motions.find(m => m.name === name), payload);
  if (payload.state === 'ready') {
    if (autoplay !== false) { const v = el.querySelector('video'); if (v) v.play(); }
    return;
  }
  const started = Date.now();
  while (!state.stopped) {
    await new Promise(r => setTimeout(r, 600));
    const jobs = await (await fetch(BASE + '/jobs')).json();
    const job = jobs.jobs[name];
    if (!job) continue;
    job.ms = Date.now() - started;
    state.jobs[name] = job;
    apply(state.motions.find(m => m.name === name), job);
    if (job.state === 'ready') {
      if (autoplay !== false) { const v = el.querySelector('video'); if (v) v.play(); }
      break;
    }
    if (job.state === 'failed') { alert('渲染失败：' + job.error); break; }
  }
}

function render() {
  const main = state.root.querySelector('.main');
  main.innerHTML = '';
  const groups = new Map();
  for (const m of state.motions) {
    if (state.filter && !m.name.toLowerCase().includes(state.filter)) continue;
    if (!groups.has(m.group)) groups.set(m.group, []);
    groups.get(m.group).push(m);
  }
  if (!groups.size) { main.innerHTML = '<div class="empty">没有匹配的轨迹</div>'; return; }
  for (const [group, items] of groups) {
    const heading = document.createElement('h2');
    heading.textContent = group + ' · ' + items.length;
    main.appendChild(heading);
    const grid = document.createElement('div');
    grid.className = 'grid';
    for (const m of items) { const el = card(m); grid.appendChild(el); apply(m, state.jobs[m.name]); }
    main.appendChild(grid);
  }
  const filtered = [...groups.values()].reduce((n, v) => n + v.length, 0);
  state.root.querySelector('.count').textContent =
    groups.size + ' 组 / 共 ' + state.motions.length + ' 条' +
    (state.filter ? '（过滤后 ' + filtered + '）' : '');
}

async function load() {
  const data = await (await fetch(BASE + '/motions', {cache: 'no-store'})).json();
  state.motions = data.motions;
  state.cards.clear();
  state.jobs = data.jobs || state.jobs;
  const cached = data.motions.filter(m => m.cached).length;
  state.root.querySelector('.count').textContent =
    Object.keys(data.counts).length + ' 组 / 共 ' + data.motions.length + ' 条 · 已缓存 ' + cached;
  render();
}

export function mount(root) {
  state.root = root;
  state.filter = '';
  root.classList.add('motions-page');
  root.querySelector('.search').addEventListener('input', event => {
    state.filter = event.target.value.trim().toLowerCase();
    render();
  });
  root.querySelector('.refresh').addEventListener('click', load);
  root.querySelector('.renderAll').addEventListener('click', async () => {
    const visible = state.motions.filter(m => !state.filter || m.name.toLowerCase().includes(state.filter));
    const todo = visible.filter(m => !m.cached &&
      !['queued', 'running', 'ready'].includes((state.jobs[m.name] || {}).state));
    if (!todo.length) return;
    if (!confirm('将依次渲染 ' + todo.length + ' 条（每条约 5–8 秒，服务端串行排队），继续？')) return;
    for (const m of todo) play(m.name, false);      // 服务端队列负责串行
  });
  load();
}

export function unmount() {
  state.stopped = true;
}
"""

# Mission Control v2 UI. Keep the backend and API contract unchanged; these
# definitions intentionally supersede the original compact browser above.
MODULE_CSS = """
.motions-page { display:flex; flex-direction:column; gap:18px; }
.motions-page .hero { display:flex; align-items:flex-end; gap:24px; }
.motions-page .hero-copy { flex:1; }
.motions-page .hero-copy p { margin-top:6px; color:var(--fg-muted); font-size:var(--fs-sm); }
.motions-page .summary { display:flex; gap:10px; flex-wrap:wrap; }
.motions-page .summary-item { min-width:112px; padding:10px 13px; border:1px solid var(--line); border-radius:var(--r-sm); background:var(--surface); }
.motions-page .summary-value { font-size:var(--fs-xl); font-weight:700; }
.motions-page .summary-label { color:var(--fg-subtle); font-size:var(--fs-xs); }
.motions-page .filters { display:grid; grid-template-columns:minmax(240px,1fr) repeat(4,minmax(120px,auto)) auto; gap:9px; padding:11px; border:1px solid var(--line); border-radius:var(--r-md); background:var(--surface); }
.motions-page .search-wrap { position:relative; }
.motions-page .search-wrap .input { width:100%; padding-left:34px; }
.motions-page .search-icon { position:absolute; left:12px; top:9px; color:var(--fg-subtle); pointer-events:none; }
.motions-page .library-head { display:flex; align-items:center; gap:12px; }
.motions-page .library-title { font-weight:650; }
.motions-page .motion-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(270px,1fr)); gap:14px; }
.motions-page .motion-card { display:flex; flex-direction:column; min-width:0; padding:0; overflow:hidden; cursor:pointer; transition:transform var(--speed),border-color var(--speed),box-shadow var(--speed); }
.motions-page .motion-card:hover { transform:translateY(-2px); border-color:var(--line-strong); box-shadow:var(--shadow); }
.motions-page .motion-card.active { border-color:var(--warn); }
.motions-page .preview { position:relative; display:grid; place-items:center; aspect-ratio:16/9; overflow:hidden; background:radial-gradient(circle at 50% 35%,var(--surface-3),var(--bg)); border-bottom:1px solid var(--line); }
.motions-page .preview::before { content:""; position:absolute; inset:auto 12% 17%; height:1px; background:linear-gradient(90deg,transparent,var(--line-strong),transparent); box-shadow:0 -28px 0 color-mix(in srgb,var(--line) 55%,transparent),0 -56px 0 color-mix(in srgb,var(--line) 28%,transparent); transform:perspective(90px) rotateX(58deg); }
.motions-page .preview video { width:100%; height:100%; object-fit:cover; background:#05080b; }
.motions-page .preview-mark { position:relative; z-index:1; display:grid; place-items:center; width:46px; height:46px; border:1px solid var(--line-strong); border-radius:50%; background:color-mix(in srgb,var(--surface) 75%,transparent); color:var(--fg-muted); font-size:16px; backdrop-filter:blur(8px); }
.motions-page .preview-badge { position:absolute; top:10px; left:10px; z-index:2; }
.motions-page .motion-body { padding:14px 15px 12px; }
.motions-page .motion-name { min-height:40px; font-weight:650; line-height:1.35; overflow-wrap:anywhere; }
.motions-page .motion-group { margin-bottom:5px; color:var(--accent); font-size:10px; font-weight:700; letter-spacing:.09em; text-transform:uppercase; }
.motions-page .motion-meta { display:flex; gap:12px; margin-top:10px; color:var(--fg-subtle); font-size:var(--fs-xs); }
.motions-page .motion-meta span { display:flex; align-items:center; gap:4px; }
.motions-page .motion-foot { display:flex; align-items:center; gap:8px; margin-top:auto; padding:10px 14px; border-top:1px solid var(--line); background:color-mix(in srgb,var(--surface-2) 55%,var(--surface)); }
.motions-page .status { flex:1; color:var(--fg-muted); font-size:var(--fs-xs); }
.motions-page .status.ok { color:var(--ok); } .motions-page .status.busy { color:var(--warn); } .motions-page .status.bad { color:var(--bad); }
.motions-page .pager { display:flex; align-items:center; justify-content:center; gap:12px; margin-top:20px; }
.motions-page .page-buttons { display:flex; gap:5px; }
.motions-page .page-buttons .btn.on { color:white; background:var(--accent-strong); border-color:var(--accent-strong); }
.motions-page .motion-drawer video { width:100%; aspect-ratio:16/9; background:#05080b; border:1px solid var(--line); border-radius:var(--r-md); }
.motions-page .detail-placeholder { display:grid; place-items:center; aspect-ratio:16/9; border:1px dashed var(--line-strong); border-radius:var(--r-md); background:var(--surface-2); color:var(--fg-muted); }
.motions-page .detail-grid { display:grid; grid-template-columns:repeat(2,1fr); gap:1px; overflow:hidden; border:1px solid var(--line); border-radius:var(--r-md); background:var(--line); }
.motions-page .detail-item { padding:11px 12px; background:var(--surface-2); }
.motions-page .detail-key { color:var(--fg-subtle); font-size:var(--fs-xs); }
.motions-page .detail-value { margin-top:3px; overflow-wrap:anywhere; }
.motions-page .drawer-actions { display:flex; gap:8px; margin-top:16px; }
.motions-page .loading-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:14px; }
.motions-page .loading-grid .skeleton { aspect-ratio:4/3; }
@media(max-width:1280px) { .motions-page .filters { grid-template-columns:minmax(240px,1fr) repeat(2,minmax(120px,auto)); } }
@media(max-width:760px) { .motions-page .hero { align-items:flex-start; flex-direction:column; } .motions-page .filters { grid-template-columns:1fr 1fr; } .motions-page .search-wrap { grid-column:1/-1; } .motions-page .motion-grid { grid-template-columns:1fr; } }
"""

FRAGMENT = """<div class="motions-page">
  <section class="hero">
    <div class="hero-copy"><h1>轨迹素材库</h1><p>浏览、筛选并按需生成 MuJoCo 视频预览；每页只加载有限条目。</p></div>
    <div class="summary">
      <div class="summary-item"><div class="summary-value num total-count">—</div><div class="summary-label">全部轨迹</div></div>
      <div class="summary-item"><div class="summary-value num cached-count">—</div><div class="summary-label">已有预览</div></div>
      <div class="summary-item"><div class="summary-value num group-count">—</div><div class="summary-label">轨迹分组</div></div>
    </div>
  </section>
  <section class="filters">
    <label class="search-wrap"><span class="search-icon">⌕</span><input type="search" class="input search" placeholder="搜索名称，例如 crossstep / dance / yaw"></label>
    <select class="select group-filter" aria-label="分组"><option value="all">全部分组</option></select>
    <select class="select loop-filter" aria-label="循环方式"><option value="all">全部循环</option></select>
    <select class="select adapter-filter" aria-label="适配器"><option value="all">全部适配器</option></select>
    <select class="select cache-filter" aria-label="缓存状态"><option value="all">全部状态</option><option value="cached">已有预览</option><option value="missing">尚未渲染</option><option value="busy">渲染队列</option></select>
    <select class="select sort-filter" aria-label="排序"><option value="name">按名称</option><option value="duration">按时长</option><option value="frames">按帧数</option></select>
  </section>
  <section>
    <div class="library-head"><div class="library-title">轨迹</div><span class="chip count">加载中…</span><span class="spacer"></span><button class="btn renderAll">生成当前筛选的预览</button><button class="btn quiet refresh">↻ 刷新</button></div>
    <div class="main"><div class="loading-grid"><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div></div></div>
    <div class="pager"></div>
  </section>
  <div class="drawer-backdrop motion-backdrop"></div>
  <aside class="drawer motion-drawer" aria-hidden="true">
    <div class="drawer-head"><div><div class="subtle xs">MOTION DETAIL</div><div class="drawer-title">—</div></div><button class="btn quiet icon-btn drawer-close" aria-label="关闭">×</button></div>
    <div class="drawer-media"></div>
    <div class="drawer-actions"><button class="btn primary drawer-play">▶ 播放 / 生成预览</button></div>
    <div class="drawer-section"><h3>轨迹元数据</h3><div class="detail-grid"></div></div>
  </aside>
</div>
"""

SCRIPT = r"""
const BASE = '/api/motions';
const state = {motions:[], jobs:{}, cards:new Map(), root:null, stopped:false, poll:null,
  query:'', group:'all', loop:'all', adapter:'all', cache:'all', sort:'name', page:1, pageSize:24, selected:null};
const fmt = (v, digits=2) => (v === null || v === undefined) ? '—' : Number(v).toFixed(digits);
const esc = value => String(value === null || value === undefined ? '' : value)
  .replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');

function jobState(m) { return state.jobs[m.name] || {state:m.cached ? 'ready' : 'idle', url:m.cached && m.cached.url}; }
function badge(job, cached) {
  if (job && job.state === 'ready') return ['已就绪','ok'];
  if (job && job.state === 'running') return ['渲染中','busy'];
  if (job && job.state === 'queued') return ['排队中','busy'];
  if (job && job.state === 'failed') return ['渲染失败','bad'];
  if (cached) return ['已有预览','ok'];
  return ['尚未渲染',''];
}
function option(select, value, label) { const node=document.createElement('option'); node.value=value; node.textContent=label; select.append(node); }
function fillSelect(selector, values, label) {
  const select=state.root.querySelector(selector); while(select.children.length>1) select.removeChild(select.lastChild);
  values.filter(Boolean).sort().forEach(v => option(select,v,label ? label(v) : v));
}
function filtered() {
  let items=state.motions.filter(m => {
    const job=jobState(m); const busy=['queued','running'].includes(job.state);
    const cacheOk=state.cache==='all' || (state.cache==='cached' && (!!m.cached || job.state==='ready')) ||
      (state.cache==='missing' && !m.cached && job.state!=='ready' && !busy) || (state.cache==='busy' && busy);
    return (!state.query || m.name.toLowerCase().includes(state.query)) &&
      (state.group==='all' || m.group===state.group) && (state.loop==='all' || (m.loop||'未知')===state.loop) &&
      (state.adapter==='all' || (m.adapter||'未知')===state.adapter) && cacheOk;
  });
  items.sort((a,b) => state.sort==='duration' ? (b.span_s||0)-(a.span_s||0) : state.sort==='frames' ?
    (b.frames||0)-(a.frames||0) : a.name.localeCompare(b.name));
  return items;
}
function card(m) {
  const node=document.createElement('article'); node.className='card motion-card'; node.dataset.name=m.name;
  const job=jobState(m); const url=(job&&job.url)||(m.cached&&m.cached.url); const info=badge(job,m.cached);
  node.innerHTML='<div class="preview"><span class="chip preview-badge '+info[1]+'">'+esc(info[0])+'</span>'+
    (url ? '<video muted loop playsinline preload="metadata" src="'+esc(url)+'"></video>' : '<span class="preview-mark">◇</span>')+'</div>'+
    '<div class="motion-body"><div class="motion-group">'+esc(m.group)+'</div><div class="motion-name">'+esc(m.name)+'</div>'+
    '<div class="motion-meta"><span>'+esc(m.frames||'—')+' 帧</span><span>'+fmt(m.span_s)+' 秒</span><span>'+esc(m.fps||'—')+' fps</span></div></div>'+
    '<div class="motion-foot"><span class="status '+info[1]+'">'+esc(info[0])+'</span><button class="btn sm primary play">'+(url?'▶ 播放':'生成预览')+'</button></div>';
  node.onclick=() => openDetail(m);
  node.querySelector('.play').onclick=event => { event.stopPropagation(); if(url){ const video=node.querySelector('video'); if(video) video.play(); } else startRender(m.name,true); };
  state.cards.set(m.name,node); return node;
}
function apply(m) {
  const node=state.cards.get(m.name); if(!node) return;
  const job=jobState(m); const info=badge(job,m.cached); const status=node.querySelector('.status');
  status.textContent=info[0]; status.className='status '+info[1];
  const badgeNode=node.querySelector('.preview-badge'); badgeNode.textContent=info[0]; badgeNode.className='chip preview-badge '+info[1];
  node.classList.toggle('active',['queued','running'].includes(job.state));
  node.querySelector('.play').disabled=['queued','running'].includes(job.state);
}
function renderPager(total) {
  const pager=state.root.querySelector('.pager'); pager.innerHTML=''; const pages=Math.max(1,Math.ceil(total/state.pageSize));
  state.page=Math.min(state.page,pages); if(pages<=1) return;
  const prev=document.createElement('button'); prev.className='btn sm'; prev.textContent='← 上一页'; prev.disabled=state.page===1;
  prev.onclick=()=>{state.page--;render();scrollTo({top:0,behavior:'smooth'});}; pager.append(prev);
  const nums=document.createElement('div'); nums.className='page-buttons';
  const start=Math.max(1,state.page-2), end=Math.min(pages,start+4);
  for(let i=start;i<=end;i++){const b=document.createElement('button');b.className='btn sm'+(i===state.page?' on':'');b.textContent=i;b.onclick=()=>{state.page=i;render();};nums.append(b);} pager.append(nums);
  const next=document.createElement('button'); next.className='btn sm'; next.textContent='下一页 →'; next.disabled=state.page===pages;
  next.onclick=()=>{state.page++;render();scrollTo({top:0,behavior:'smooth'});}; pager.append(next);
}
function render() {
  const items=filtered(), start=(state.page-1)*state.pageSize, shown=items.slice(start,start+state.pageSize);
  const main=state.root.querySelector('.main'); main.innerHTML=''; state.cards.clear();
  if(!shown.length){main.innerHTML='<div class="empty"><strong>没有匹配的轨迹</strong>调整搜索词或筛选条件后再试</div>';}
  else {const grid=document.createElement('div');grid.className='motion-grid';shown.forEach(m=>grid.append(card(m)));main.append(grid);}
  state.root.querySelector('.count').textContent='显示 '+(shown.length?start+1:0)+'–'+Math.min(start+shown.length,items.length)+' / '+items.length;
  renderPager(items.length);
}
function detailItem(key,value){return '<div class="detail-item"><div class="detail-key">'+esc(key)+'</div><div class="detail-value">'+esc(value===null||value===undefined?'—':value)+'</div></div>';}
function openDetail(m) {
  state.selected=m; const drawer=state.root.querySelector('.motion-drawer'), back=state.root.querySelector('.motion-backdrop');
  drawer.querySelector('.drawer-title').textContent=m.name; const job=jobState(m); const url=(job&&job.url)||(m.cached&&m.cached.url);
  drawer.querySelector('.drawer-media').innerHTML=url?'<video controls loop muted playsinline src="'+esc(url)+'"></video>':'<div class="detail-placeholder">尚未生成视频预览</div>';
  drawer.querySelector('.detail-grid').innerHTML=detailItem('分组',m.group)+detailItem('帧数',m.frames)+detailItem('时长',fmt(m.span_s)+' s')+
    detailItem('帧率',m.fps+' fps')+detailItem('循环模式',m.loop)+detailItem('适配器',m.adapter)+detailItem('版本',m.revision)+detailItem('验证状态',m.validation);
  const button=drawer.querySelector('.drawer-play'); button.textContent=url?'▶ 播放预览':'生成视频预览'; button.disabled=['queued','running'].includes(job.state);
  button.onclick=()=>{if(url){const v=drawer.querySelector('video');if(v)v.play();}else startRender(m.name,true);};
  drawer.classList.add('on');back.classList.add('on');drawer.setAttribute('aria-hidden','false');
}
function closeDetail(){const d=state.root.querySelector('.motion-drawer'),b=state.root.querySelector('.motion-backdrop');d.classList.remove('on');b.classList.remove('on');d.setAttribute('aria-hidden','true');}
async function startRender(name,autoplay) {
  const response=await fetch(BASE+'/render?name='+encodeURIComponent(name),{method:'POST'}); const payload=await response.json();
  if(!response.ok){alert(payload.error||'渲染失败');return;} state.jobs[name]=payload; const m=state.motions.find(x=>x.name===name); apply(m);
  if(payload.state==='ready'){await load(false);if(autoplay)openDetail(state.motions.find(x=>x.name===name));return;} startPoll();
}
function startPoll(){if(state.poll)return;state.poll=setInterval(pollJobs,900);}
async function pollJobs(){
  if(state.stopped)return; const data=await(await fetch(BASE+'/jobs',{cache:'no-store'})).json(); state.jobs=data.jobs||{};
  state.motions.forEach(apply); if(state.selected)openDetail(state.motions.find(m=>m.name===state.selected.name)||state.selected);
  if(!Object.values(state.jobs).some(j=>['queued','running'].includes(j.state))){clearInterval(state.poll);state.poll=null;await load(false);}
}
function bindFilters(){
  const bindings=[['.group-filter','group'],['.loop-filter','loop'],['.adapter-filter','adapter'],['.cache-filter','cache'],['.sort-filter','sort']];
  bindings.forEach(([selector,key])=>{state.root.querySelector(selector).onchange=e=>{state[key]=e.target.value;state.page=1;render();};});
  state.root.querySelector('.search').oninput=e=>{state.query=e.target.value.trim().toLowerCase();state.page=1;render();};
}
async function load(reset=true){
  try{const response=await fetch(BASE+'/motions',{cache:'no-store'});if(!response.ok)throw new Error('HTTP '+response.status);const data=await response.json();
    state.motions=data.motions||[];state.jobs=data.jobs||state.jobs;
    const groups=[...new Set(state.motions.map(m=>m.group))],loops=[...new Set(state.motions.map(m=>m.loop||'未知'))],adapters=[...new Set(state.motions.map(m=>m.adapter||'未知'))];
    fillSelect('.group-filter',groups);fillSelect('.loop-filter',loops);fillSelect('.adapter-filter',adapters);
    state.root.querySelector('.total-count').textContent=state.motions.length;state.root.querySelector('.cached-count').textContent=state.motions.filter(m=>m.cached).length;state.root.querySelector('.group-count').textContent=groups.length;
    if(reset)state.page=1;render();
  }catch(error){state.root.querySelector('.main').innerHTML='<div class="empty"><strong>轨迹清单加载失败</strong>'+esc(error)+'</div>';}
}
export function mount(root){
  state.root=root;state.stopped=false;bindFilters();
  root.querySelector('.refresh').onclick=()=>load(true);root.querySelector('.drawer-close').onclick=closeDetail;root.querySelector('.motion-backdrop').onclick=closeDetail;
  root.querySelector('.renderAll').onclick=async()=>{const todo=filtered().filter(m=>!m.cached&&!['queued','running','ready'].includes(jobState(m).state));if(!todo.length)return;
    if(!confirm('将把当前筛选中的 '+todo.length+' 条轨迹加入渲染队列，继续？'))return;for(const m of todo)await startRender(m.name,false);};
  load(true);
}
export function unmount(){state.stopped=true;if(state.poll){clearInterval(state.poll);state.poll=null;}}
"""


class MotionsModule:
    slug = 'motions'
    title = '轨迹浏览器'
    nav_label = '轨迹'

    def __init__(self, root, options=None):
        options = options or {}
        self.root = Path(root)
        self.motions_dir = Path(options.get('motions_dir') or (self.root / 'assets' / 'motions'))
        self.cache_dir = Path(options.get('cache_dir') or (root / 'outputs' / 'web_preview'))
        player = options.get('player') or os.environ.get('SIM2REAL_PYTHON') or str(DEFAULT_PLAYER)
        self.player = Path(player)
        self.jobs = {}
        self.jobs_lock = threading.Lock()
        self.queue = queue.Queue()
        self.worker_started = False

    # ---- 前端 ----
    def html(self):
        return FRAGMENT

    def css(self):
        return MODULE_CSS

    def js(self):
        return SCRIPT

    # ---- 扫描与元数据 ----
    def scan(self):
        """扫描轨迹包：顶层目录 + 一层子目录（dance/、step/）。返回按分组排序的列表。"""
        found = []
        if not self.motions_dir.is_dir():
            return found
        for entry in sorted(self.motions_dir.iterdir()):
            if not entry.is_dir() or entry.name.startswith('.'):
                continue
            if (entry / 'motion.npz').is_file():
                found.append(('顶层', entry.name))
                continue
            for child in sorted(entry.iterdir()):
                if child.is_dir() and (child / 'motion.npz').is_file():
                    found.append((entry.name, f'{entry.name}/{child.name}'))
        order = {'顶层': 0}
        found.sort(key=lambda item: (order.get(item[0], 1), item[0], item[1]))
        return found

    def describe(self, group, name):
        package = self.motions_dir / name
        info = {'name': name, 'group': group, 'frames': None, 'fps': None, 'span_s': None,
                'loop': None, 'adapter': None, 'revision': None, 'motion_id': None,
                'validation': None, 'cached': None}
        try:
            manifest = json.loads((package / 'motion_manifest.json').read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            info['error'] = f'manifest 读取失败: {exc}'
            return info
        sampling = manifest.get('sampling', {})
        info.update(frames=sampling.get('frames'), fps=sampling.get('fps'),
                    span_s=sampling.get('span_s'), loop=(manifest.get('loop') or {}).get('mode'),
                    motion_id=manifest.get('motion_id'), revision=manifest.get('revision'),
                    adapter=((manifest.get('provenance') or {}).get('parameters') or {}).get('adapter'))
        validation = package / 'validation.json'
        if validation.is_file():
            try:
                info['validation'] = json.loads(validation.read_text(encoding='utf-8')).get('status')
            except ValueError:
                info['validation'] = 'unreadable'
        cached = self.cached_path(name)
        if cached is not None:
            info['cached'] = {'url': self.media_url(cached), 'bytes': cached.stat().st_size}
        return info

    # ---- 渲染缓存 ----
    def cache_path(self, name, cycles):
        group = 'root' if '/' not in name else name.split('/', 1)[0]
        return self.cache_dir / group / f'{name.split("/")[-1]}_c{cycles}.mp4'

    def cached_path(self, name):
        group = 'root' if '/' not in name else name.split('/', 1)[0]
        folder = self.cache_dir / group
        if not folder.is_dir():
            return None
        for candidate in sorted(folder.glob(f'{name.split("/")[-1]}_c*.mp4')):
            if candidate.stat().st_size > 0:
                return candidate
        return None

    def media_url(self, path):
        return '/media/' + path.relative_to(self.cache_dir).as_posix()

    def render(self, name, cycles, speed):
        """调仓库既有的播放器渲染 MP4（MuJoCo 离线渲染，含 50 fps 原速）。"""
        target = self.cache_path(name, cycles)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix('.partial.mp4')
        partial.unlink(missing_ok=True)
        command = ['bash', str(self.root / 'scripts' / 'play_motion.sh'), name,
                   '--video', str(partial), '--cycles', str(cycles)]
        if speed != 1.0:
            command += ['--speed', str(speed)]
        env = dict(os.environ, SIM2REAL_PYTHON=str(self.player))
        result = subprocess.run(command, cwd=str(self.root), env=env,
                                capture_output=True, text=True, timeout=900)
        if result.returncode != 0 or not partial.is_file() or partial.stat().st_size == 0:
            partial.unlink(missing_ok=True)
            tail = (result.stderr or result.stdout or '').strip().splitlines()[-1:]
            raise RuntimeError(tail[0] if tail else f'播放器退出码 {result.returncode}')
        partial.replace(target)
        return target

    def _worker(self):
        while True:
            name, cycles, speed = self.queue.get()
            with self.jobs_lock:
                self.jobs[name].update(state='running', started=time.time())
            try:
                path = self.render(name, cycles, speed)
                with self.jobs_lock:
                    self.jobs[name].update(state='ready', url=self.media_url(path),
                                           bytes=path.stat().st_size, finished=time.time())
            except Exception as exc:                        # 状态回报给页面，不让队列线程退出
                with self.jobs_lock:
                    self.jobs[name].update(state='failed', error=str(exc), finished=time.time())
            finally:
                self.queue.task_done()

    def _ensure_worker(self):
        if self.worker_started:
            return
        self.worker_started = True
        threading.Thread(target=self._worker, daemon=True, name='motion-render').start()

    def job_of(self, name):
        with self.jobs_lock:
            return dict(self.jobs.get(name) or {'state': 'idle'})

    # ---- 接口 ----
    def api_get(self, path, query):
        if path in ('', '/', '/motions'):
            self._ensure_worker()
            motions = [self.describe(group, name) for group, name in self.scan()]
            counts = {}
            for item in motions:
                counts[item['group']] = counts.get(item['group'], 0) + 1
            with self.jobs_lock:
                jobs = {name: dict(job) for name, job in self.jobs.items()}
            payload = {'motions': motions, 'counts': counts, 'jobs': jobs}
            return 200, 'application/json; charset=utf-8', json.dumps(payload, ensure_ascii=False)
        if path in ('/jobs', '/jobs/'):
            with self.jobs_lock:
                jobs = {name: dict(job) for name, job in self.jobs.items()}
            return 200, 'application/json; charset=utf-8', json.dumps({'jobs': jobs}, ensure_ascii=False)
        return 404, 'application/json; charset=utf-8', '{"error":"not found"}'

    def api_post(self, path, query):
        if path not in ('/render', '/render/'):
            return 404, 'application/json; charset=utf-8', '{"error":"not found"}'
        name = (query.get('name') or [''])[0]
        parts = name.split('/')
        package = (self.motions_dir / name).resolve()
        if (not SAFE.fullmatch(name) or len(parts) > 2
                or any(not part or part.startswith('.') for part in parts)
                or not package.is_relative_to(self.motions_dir.resolve())
                or not (package / 'motion.npz').is_file()):
            return 400, 'application/json; charset=utf-8', json.dumps(
                {'error': f'未知轨迹: {name}'}, ensure_ascii=False)
        cycles = max(1, min(5, int((query.get('cycles') or ['2'])[0])))
        speed = float((query.get('speed') or ['1'])[0])
        self._ensure_worker()
        existing = self.cached_path(name)
        with self.jobs_lock:
            current = self.jobs.get(name, {}).get('state')
            if existing is not None and current in (None, 'ready'):
                self.jobs[name] = {'state': 'ready', 'url': self.media_url(existing),
                                   'bytes': existing.stat().st_size}
                return 200, 'application/json; charset=utf-8', json.dumps(
                    {'state': 'ready', 'url': self.media_url(existing), 'cached': True})
            if current in ('queued', 'running'):
                return 200, 'application/json; charset=utf-8', json.dumps(
                    {'state': current, 'cached': False})
            self.jobs[name] = {'state': 'queued', 'queued': time.time()}
        self.queue.put((name, cycles, speed))
        return 200, 'application/json; charset=utf-8', json.dumps({'state': 'queued', 'cached': False})

    # ---- 媒体（支持 Range 拖动进度条；直接写响应，返回 None）----
    def media(self, handler, relpath):
        cache_root = self.cache_dir.resolve()
        target = (self.cache_dir / urllib.parse.unquote(relpath)).resolve()
        if not target.is_relative_to(cache_root) or not target.is_file():
            handler.send_response(404)
            handler.send_header('Content-Length', '0')
            handler.end_headers()
            return None
        size = target.stat().st_size
        start, end, status = 0, size - 1, 200
        header = handler.headers.get('Range')
        if header and header.startswith('bytes='):
            spec = header[len('bytes='):].split(',')[0]
            first, _, last = spec.partition('-')
            if first:
                start = int(first)
                end = int(last) if last else size - 1
            else:                                            # bytes=-N 表示最后 N 字节
                start = max(0, size - int(last or 0))
            start, end = max(0, start), min(end, size - 1)
            if start > end:
                handler.send_response(416)
                handler.send_header('Content-Range', f'bytes */{size}')
                handler.send_header('Content-Length', '0')
                handler.end_headers()
                return None
            status = 206
        length = end - start + 1
        handler.send_response(status)
        handler.send_header('Content-Type', 'video/mp4')
        handler.send_header('Accept-Ranges', 'bytes')
        handler.send_header('Content-Length', str(length))
        if status == 206:
            handler.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        handler.end_headers()
        if handler.command == 'HEAD':
            return None
        with target.open('rb') as stream:
            stream.seek(start)
            remaining = length
            while remaining > 0:
                chunk = stream.read(min(65536, remaining))
                if not chunk:
                    break
                handler.wfile.write(chunk)
                remaining -= len(chunk)
        return None
