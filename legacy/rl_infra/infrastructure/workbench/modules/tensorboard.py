"""TensorBoard 工作台模块：管理已有启动脚本，并嵌入原生界面。"""
from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
from pathlib import Path

from rl_infra.infrastructure.servers import load_servers, resolve_server


MODULE_CSS = """
.tensorboard-page { height:calc(100vh - var(--topbar-h)); min-height:560px;
        display:flex; flex-direction:column; background:var(--bg); }
.tensorboard-page .tb-toolbar { display:flex; align-items:center; gap:var(--sp-2);
        padding:var(--sp-3) var(--sp-4); border-bottom:1px solid var(--line);
        background:var(--surface); }
.tensorboard-page .tb-toolbar .select { min-width:180px; }
.tensorboard-page .tb-spacer { flex:1; }
.tensorboard-page .tb-stage { position:relative; flex:1; min-height:0; padding:var(--sp-3); }
.tensorboard-page iframe { width:100%; height:100%; min-height:480px; display:block;
        border:1px solid var(--line); border-radius:var(--r-md); background:var(--surface); }
.tensorboard-page .tb-empty { position:absolute; inset:var(--sp-3); display:grid; place-items:center;
        border:1px dashed var(--line-strong); border-radius:var(--r-md); background:var(--surface); }
.tensorboard-page .tb-empty[hidden], .tensorboard-page iframe[hidden] { display:none; }
.tensorboard-page .tb-empty-copy { max-width:520px; padding:var(--sp-5); text-align:center; }
.tensorboard-page .tb-empty-copy strong { display:block; margin-bottom:var(--sp-2);
        font-size:var(--fs-xl); color:var(--fg); }
.tensorboard-page .tb-detail { margin-top:var(--sp-2); color:var(--fg-muted);
        font-size:var(--fs-sm); white-space:pre-wrap; overflow-wrap:anywhere; }
@media (max-width:720px) {
  .tensorboard-page { height:calc(100vh - 128px); }
  .tensorboard-page .tb-toolbar { align-items:stretch; flex-wrap:wrap; }
  .tensorboard-page .tb-toolbar .select { flex:1; min-width:140px; }
  .tensorboard-page .tb-spacer { display:none; }
}
"""

SCRIPT = r"""
const BASE = '/api/tensorboard';
const state = {root: null, timer: null, server: null, loadedUrl: null, autoAttempted: false};

function elements() {
  return {
    server: state.root.querySelector('.tb-server'), status: state.root.querySelector('.tb-status'),
    connect: state.root.querySelector('.tb-connect'), open: state.root.querySelector('.tb-open'),
    frame: state.root.querySelector('.tb-frame'), empty: state.root.querySelector('.tb-empty'),
    headline: state.root.querySelector('.tb-headline'), detail: state.root.querySelector('.tb-detail')
  };
}

function paint(payload) {
  const el = elements();
  if (!el.server.options.length) {
    for (const server of payload.servers || []) {
      const option = document.createElement('option');
      option.value = server.id; option.textContent = server.label;
      el.server.append(option);
    }
    el.server.value = payload.selected || (payload.servers[0] || {}).id || '';
  }
  const server = (payload.servers || []).find(item => item.id === el.server.value);
  if (!server) return;
  state.server = server;
  const ready = !!server.ready;
  const busy = !!server.starting;
  el.status.textContent = ready ? '已连接' : busy ? '连接中…' : server.error ? '连接失败' : '未连接';
  el.status.className = 'chip tb-status ' + (ready ? 'ok' : busy ? 'warn' : server.error ? 'bad' : '');
  el.connect.disabled = busy;
  el.connect.textContent = busy ? '正在连接…' : ready ? '重新检查' : '启动并连接';
  el.open.disabled = !ready;
  if (ready) {
    el.empty.hidden = true; el.frame.hidden = false;
    if (state.loadedUrl !== server.url) { el.frame.src = server.url; state.loadedUrl = server.url; }
    window.dispatchEvent(new CustomEvent('workbench:health',
      {detail: {text: server.label + ' · TensorBoard 已连接', status: '原生 TensorBoard'}}));
  } else {
    el.frame.hidden = true; el.empty.hidden = false;
    el.headline.textContent = busy ? '正在建立安全隧道' : server.error ? 'TensorBoard 连接失败' : 'TensorBoard 尚未连接';
    el.detail.textContent = server.error || (busy ? '正在启动或复用远端服务，请稍候…' :
      '连接后可查看 Scalars、平滑曲线并对比多个训练 run。');
  }
}

async function refresh() {
  if (!state.root || !document.body.contains(state.root)) return;
  try {
    const selected = elements().server.value;
    const suffix = selected ? '?server=' + encodeURIComponent(selected) : '';
    const response = await fetch(BASE + '/state' + suffix, {cache:'no-store'});
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || '状态读取失败');
    paint(payload);
    if (payload.auto_start && !state.autoAttempted &&
        !payload.servers.find(s => s.id === (selected || payload.selected))?.ready &&
        !payload.servers.find(s => s.id === (selected || payload.selected))?.starting) {
      state.autoAttempted = true; connect();
    }
  } catch (error) {
    const el = elements(); el.status.textContent = '接口异常'; el.status.className = 'chip tb-status bad';
    el.detail.textContent = String(error);
  }
}

async function connect() {
  const el = elements();
  if (!el.server.value) return;
  state.autoAttempted = true;
  el.connect.disabled = true;
  try {
    const response = await fetch(BASE + '/start?server=' + encodeURIComponent(el.server.value), {method:'POST'});
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || '启动失败');
    paint(payload);
  } catch (error) { el.detail.textContent = String(error); }
}

export function mount(root) {
  state.root = root; state.loadedUrl = null; state.autoAttempted = false;
  const el = elements();
  el.server.addEventListener('change', () => { state.loadedUrl = null; state.autoAttempted = false; refresh(); });
  el.connect.addEventListener('click', connect);
  el.open.addEventListener('click', () => { if (state.server?.ready) window.open(state.server.url, '_blank', 'noopener'); });
  refresh(); state.timer = setInterval(refresh, 3000);
}

export function unmount() { if (state.timer) clearInterval(state.timer); state.timer = null; state.root = null; }
"""


class TensorBoardModule:
    slug = 'tensorboard'
    title = 'TensorBoard'
    nav_label = 'TensorBoard'

    def __init__(self, root, options=None):
        self.root = Path(root)
        self.options = options or {}
        self.auto_start = bool(self.options.get('auto_start', False))
        self.servers = load_servers(self.root)
        self._lock = threading.RLock()
        self._jobs = {sid: {'starting': False, 'error': None} for sid in self.servers}

    def html(self):
        return """<div class="tensorboard-page">
  <div class="tb-toolbar">
    <select class="select tb-server" aria-label="训练服务器"></select>
    <span class="chip tb-status">检查中…</span>
    <span class="tb-spacer"></span>
    <button class="btn tb-connect">启动并连接</button>
    <button class="btn primary tb-open" disabled>新窗口打开</button>
  </div>
  <div class="tb-stage">
    <div class="tb-empty"><div class="tb-empty-copy">
      <strong class="tb-headline">正在检查 TensorBoard</strong>
      <div class="tb-detail">正在读取本地隧道状态…</div>
    </div></div>
    <iframe class="tb-frame" title="TensorBoard" hidden></iframe>
  </div>
</div>"""

    def css(self):
        return MODULE_CSS

    def js(self):
        return SCRIPT

    @staticmethod
    def _ready(port):
        try:
            with urllib.request.urlopen(
                    f'http://127.0.0.1:{port}/data/environment', timeout=0.8) as response:
                return response.status == 200
        except Exception:
            return False

    def _server_state(self, sid):
        entry = self.servers[sid]
        port = int(entry['tensorboard_port'])
        with self._lock:
            job = dict(self._jobs[sid])
        return {
            'id': sid,
            'label': f"server{sid}",
            'port': port,
            'url': f'http://127.0.0.1:{port}/',
            'ready': self._ready(port),
            **job,
        }

    def _payload(self, selected=None):
        selected = selected if selected in self.servers else next(iter(self.servers))
        return {'selected': selected, 'auto_start': self.auto_start,
                'servers': [self._server_state(sid) for sid in self.servers]}

    def _run_start(self, sid):
        script = self.root / 'scripts/tensorboard.sh'
        try:
            result = subprocess.run([str(script), sid], cwd=self.root, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    timeout=90, check=False)
            error = None if result.returncode == 0 else (result.stdout.strip() or
                                                         f'启动脚本退出码 {result.returncode}')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        with self._lock:
            self._jobs[sid] = {'starting': False, 'error': error}

    def api_get(self, path, query):
        if path != '/state':
            return 404, 'text/plain; charset=utf-8', 'not found'
        selected = (query.get('server') or [None])[0]
        if selected:
            try:
                selected = resolve_server(selected, self.root)['id']
            except ValueError as exc:
                return 400, 'application/json; charset=utf-8', json.dumps({'error': str(exc)}, ensure_ascii=False)
        return 200, 'application/json; charset=utf-8', json.dumps(self._payload(selected), ensure_ascii=False)

    def api_post(self, path, query):
        if path != '/start':
            return 404, 'text/plain; charset=utf-8', 'not found'
        requested = (query.get('server') or [''])[0]
        try:
            sid = resolve_server(requested, self.root)['id']
        except ValueError as exc:
            return 400, 'application/json; charset=utf-8', json.dumps({'error': str(exc)}, ensure_ascii=False)
        with self._lock:
            if not self._jobs[sid]['starting']:
                self._jobs[sid] = {'starting': True, 'error': None}
                threading.Thread(target=self._run_start, args=(sid,), daemon=True).start()
        return 202, 'application/json; charset=utf-8', json.dumps(self._payload(sid), ensure_ascii=False)
