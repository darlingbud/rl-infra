"""网页工作台：一个页面挂多个功能模块，方便继续扩展。

壳只做三件事：导航、路由、静态片段。

| 路由 | 说明 |
| --- | --- |
| `GET /` | 壳页面（侧边栏/窄屏底部导航 + 按 hash 切换页面） |
| `GET /module/<slug>.html` | 模块的页面片段 |
| `GET /module/<slug>.js` | 模块的前端 ES 模块（导出 `mount(root)`） |
| `GET /module/<slug>.css` | 模块自带的样式（只用 `design.css` 的令牌，不写死颜色） |
| `GET /static/<...>` | 设计令牌与 vendored 前端资源 |
| `GET /api/<slug>/<...>` | 模块自己的 GET 接口 |
| `POST /api/<slug>/<...>` | 模块自己的 POST 接口 |
| `GET /media/<...>` | 模块的媒体（目前只有轨迹预览视频，支持 Range） |

模块接口（见 `rl_infra/infrastructure/workbench/modules/`）：`slug`、`title`、`nav_label`、`html()`、`js()`、
`api_get(path, query)`、`api_post(path, query)`，可选 `media(handler, relpath)`（自己写响应则返回
None）、可选 `unmount()`（切走时清理）。加新功能只改 `modules/`，壳与其它模块不动。

服务器清单一律来自 `configs/infrastructure/servers.yaml`；工作台自己的开关在
`configs/infrastructure/webapp.yaml`。
"""
import json
import shlex
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:                                        # 只有训练页需要读配置；轨迹页在纯标准库下也能跑
    import yaml
except ImportError:                         # pragma: no cover - 取决于运行环境
    yaml = None

from rl_infra.infrastructure.workbench.modules import load as load_module, slugs as module_slugs


def _project_root(root=None):
    """仓库根。

    这里不 import `rl_infra.infrastructure.servers`：它读 `servers.yaml` 需要 PyYAML，
    而轨迹页在纯标准库的 python3 上也要能起来（训练页才需要 yaml）。
    """
    return Path(root) if root else Path(__file__).resolve().parents[3]

CONFIG_RELATIVE = Path('configs/infrastructure/webapp.yaml')

# vendored 前端资源（uPlot 等）根目录；只有这里的文件能被 /static/ 取到。
STATIC_DIR = Path(__file__).resolve().parent / 'static'
CONTENT_TYPES = {'.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
                 '.svg': 'image/svg+xml', '.png': 'image/png', '.json': 'application/json',
                 '.map': 'application/json', '.woff2': 'font/woff2', '.md': 'text/markdown; charset=utf-8'}

# 旧路径兼容：轨迹浏览器原来是 /api/motions、/api/jobs、/api/render。
ALIASES = {'/api/motions': ('motions', ''), '/api/jobs': ('motions', '/jobs'),
           '/api/render': ('motions', '/render')}

SHELL = """<!DOCTYPE html>
<html lang="zh" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark light">
<title>RL Infra · Mission Control</title>
<link rel="stylesheet" href="/static/design.css">
</head>
<body>
<div class="workbench">
  <aside class="sidebar">
    <div class="brand">
      <span class="brand-mark">RL</span>
      <span class="brand-copy"><span class="brand-name">rl-infra</span><span class="brand-sub">Mission Control</span></span>
    </div>
    <div class="nav-label">Workspace</div>
    <nav class="side-nav" id="pages" aria-label="工作台页面"></nav>
    <div class="sidebar-foot">
      <div class="system-state"><span class="pulse"></span><span id="system-label">工作台在线</span></div>
      <div class="health-note" id="health-note">等待训练数据</div>
    </div>
  </aside>
  <section class="workspace">
    <header class="topbar">
      <div class="page-heading">
        <div class="page-eyebrow">Robot Learning Operations</div>
        <div class="page-title" id="page-title">工作台</div>
      </div>
      <div class="topbar-status"><span class="pulse"></span><span id="page-status">本地只读服务</span></div>
      <span class="chip xs" id="hint">__HINT__</span>
      <div class="topbar-actions">
        <button class="btn quiet icon-btn" id="theme" title="切换深浅主题" aria-label="切换深浅主题">◐</button>
      </div>
    </header>
    <main class="page-body">__HOSTS__</main>
  </section>
</div>
<script type="module">
const MODULES = __MODULES__;
const MODULE_LABELS = __LABELS__;
const MODULE_META = {
  training: {title: '训练监控', icon: 'TR'},
  tensorboard: {title: 'TensorBoard', icon: 'TB'},
  motions: {title: '轨迹库', icon: 'MO'}
};
const DEFAULT = __DEFAULT__;
const THEME_KEY = 'rl-infra-theme';
const loaded = new Map();
let current = null;

// 主题：写 <html data-theme>，模块通过 window 上的 themechange 事件刷新图表配色。
function applyTheme(name) {
  document.documentElement.dataset.theme = name;
  try { localStorage.setItem(THEME_KEY, name); } catch (e) { /* 隐私模式忽略 */ }
  window.dispatchEvent(new CustomEvent('themechange', {detail: name}));
}
try {
  // 优先 URL 上的 ?theme=light|dark（截图/分享链接用），否则用上次选择。
  const forced = new URLSearchParams(location.search).get('theme');
  const saved = forced || localStorage.getItem(THEME_KEY);
  if (saved) document.documentElement.dataset.theme = saved;
} catch (e) { /* 忽略 */ }
document.getElementById('theme').onclick = () => {
  applyTheme(document.documentElement.dataset.theme === 'light' ? 'dark' : 'light');
};

document.getElementById('hint').hidden = !document.getElementById('hint').textContent.trim();
for (const slug of MODULES) {
  const label = MODULE_LABELS[slug] || slug;
  const tab = document.createElement('button');
  tab.className = 'tab'; tab.dataset.slug = slug;
  const icon = document.createElement('span'); icon.className = 'nav-icon';
  icon.textContent = (MODULE_META[slug] || {}).icon || slug.slice(0, 2).toUpperCase();
  const text = document.createElement('span'); text.className = 'nav-text'; text.textContent = label;
  tab.append(icon, text);
  tab.onclick = () => show(slug, true);
  document.getElementById('pages').append(tab);
}

async function show(slug, push) {
  if (!MODULES.includes(slug)) slug = DEFAULT;
  const host = document.getElementById('page-' + slug);
  if (!host) return;
  // 先把本页显示出来再挂载模块：模块要在"可见"状态下量宽度画图（隐藏时 clientWidth 是 0）。
  document.querySelectorAll('.page-host').forEach(node => node.classList.remove('on'));
  document.querySelectorAll('#pages .tab').forEach(node => node.classList.remove('on'));
  host.classList.add('on');
  if (!loaded.has(slug)) {
    host.innerHTML = '<div class="empty">加载中…</div>';
    const moduleStyle = document.createElement('link');
    moduleStyle.rel = 'stylesheet';
    moduleStyle.href = '/module/' + slug + '.css';
    document.head.append(moduleStyle);
    host.innerHTML = await (await fetch('/module/' + slug + '.html', {cache: 'no-store'})).text();
    const module = await import('/module/' + slug + '.js?t=' + Date.now());
    loaded.set(slug, module);
    if (module.mount) module.mount(host);
  }
  const tab = document.querySelector('#pages .tab[data-slug="' + slug + '"]');
  if (tab) tab.classList.add('on');
  document.getElementById('page-title').textContent = (MODULE_META[slug] || {}).title || MODULE_LABELS[slug] || slug;
  current = slug;
  if (push) history.replaceState(null, '', '#' + slug);
}

window.addEventListener('workbench:health', event => {
  const detail = event.detail || {};
  const note = document.getElementById('health-note');
  const status = document.getElementById('page-status');
  if (note) note.textContent = detail.text || '训练数据已同步';
  if (status && detail.status) status.textContent = detail.status;
});
window.addEventListener('hashchange', () => show(location.hash.slice(1), false));
show(location.hash.slice(1) || DEFAULT, false);
</script>
</body>
</html>
"""


class Application:
    """壳 + 模块集合；`modules` 已经是实例列表（按 config 的 pages 顺序）。"""

    def __init__(self, modules, config):
        self.modules = {module.slug: module for module in modules}
        self.order = [module.slug for module in modules]
        self.config = config

    # ---- 页面 ----
    def page(self):
        hosts = ''.join(f'<div class="page-host" id="page-{slug}" data-slug="{slug}"></div>'
                        for slug in self.order)
        labels = {slug: self.modules[slug].nav_label for slug in self.order}
        default = self.config.get('default_page') or (self.order[0] if self.order else '')
        hint = self.config.get('hint') or ''
        return (SHELL.replace('__HOSTS__', hosts)
                .replace('__MODULES__', json.dumps(self.order))
                .replace('__LABELS__', json.dumps(labels, ensure_ascii=False))
                .replace('__DEFAULT__', json.dumps(default))
                .replace('__HINT__', hint))

    def initial_page(self):
        return self.config.get('default_page') or (self.order[0] if self.order else '')

    # ---- 路由 ----
    def handle_get(self, path, query, handler=None):
        if path in ('/', '/index.html'):
            return 200, 'text/html; charset=utf-8', self.page()
        if path.startswith('/static/'):
            return self._static(path[len('/static/'):])
        if path.startswith('/module/'):
            slug, _, ext = path[len('/module/'):].partition('.')
            module = self.modules.get(slug)
            if module is None or ext not in ('js', 'html', 'css'):
                return 404, 'text/plain; charset=utf-8', 'not found'
            if ext == 'js':
                return 200, 'text/javascript; charset=utf-8', module.js()
            if ext == 'css':
                # 模块自带样式（只允许用 design.css 的令牌，不要写死颜色）
                return 200, 'text/css; charset=utf-8', getattr(module, 'css', lambda: '')()
            return 200, 'text/html; charset=utf-8', module.html()
        if path.startswith('/media/'):
            for module in self.modules.values():
                if hasattr(module, 'media'):
                    return module.media(handler, path[len('/media/'):])
            return 404, 'text/plain; charset=utf-8', 'not found'
        if path in ALIASES:
            slug, rest = ALIASES[path]
            module = self.modules.get(slug)
            if module is None:
                return 404, 'text/plain; charset=utf-8', 'not found'
            return self._api(module, 'api_get', rest, query)
        if path.startswith('/api/'):
            slug, _, rest = path[len('/api/'):].partition('/')
            module = self.modules.get(slug)
            if module is None:
                return 404, 'text/plain; charset=utf-8', 'not found'
            return self._api(module, 'api_get', f'/{rest}' if rest else '', query)
        return 404, 'text/plain; charset=utf-8', 'not found'

    def handle_post(self, path, query):
        if path in ALIASES:
            slug, rest = ALIASES[path]
            module = self.modules.get(slug)
            if module is None:
                return 404, 'text/plain; charset=utf-8', 'not found'
            return self._api(module, 'api_post', rest, query)
        if path.startswith('/api/'):
            slug, _, rest = path[len('/api/'):].partition('/')
            module = self.modules.get(slug)
            if module is None:
                return 404, 'text/plain; charset=utf-8', 'not found'
            return self._api(module, 'api_post', f'/{rest}' if rest else '', query)
        return 404, 'text/plain; charset=utf-8', 'not found'

    def _api(self, module, name, path, query):
        handler = getattr(module, name, None)
        if handler is None:
            return 404, 'text/plain; charset=utf-8', 'not found'
        return handler(path, query)

    def _static(self, relpath):
        """`/static/<相对路径>`：只允许 `rl_infra/infrastructure/workbench/static/` 里的文件（vendored 前端资源）。"""
        root = STATIC_DIR.resolve()
        target = (root / urllib.parse.unquote(relpath)).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return 404, 'text/plain; charset=utf-8', 'not found'
        return 200, CONTENT_TYPES.get(target.suffix, 'application/octet-stream'), target.read_bytes()


def load_config(root=None, path=None):
    """读工作台配置（缺文件时用内置默认值，直接能跑）。"""
    defaults = {'host': '127.0.0.1', 'port': 8360, 'open_browser': True,
                'default_page': None, 'pages': None, 'options': {}, 'hint': ''}
    target = Path(path).expanduser() if path else _project_root(root) / CONFIG_RELATIVE
    if not target.is_file():
        return {**defaults, 'path': str(target), 'exists': False}
    if yaml is None:
        if path:
            raise ValueError(f'需要 PyYAML 才能读指定的配置文件 {target}')
        # 没装 PyYAML 时不读配置文件：用默认值，页面上限由命令行 --pages 决定。
        return {**defaults, 'path': str(target), 'exists': False,
                'warning': '没有 PyYAML，跳过工作台配置文件，用默认值'}
    raw = yaml.safe_load(target.read_text(encoding='utf-8')) or {}
    config = {**defaults, **raw, 'path': str(target), 'exists': True}
    if config['pages'] is not None:
        config['pages'] = [str(slug) for slug in config['pages']]
    config['options'] = {str(key): dict(value or {}) for key, value in (config.get('options') or {}).items()}
    return config


def build_modules(root, config, overrides=None):
    """按配置实例化模块；`pages` 决定放行哪些、顺序如何。"""
    overrides = overrides or {}
    wanted = config.get('pages')
    if wanted is None:
        wanted = module_slugs()
    elif not wanted:
        # 显式写 `pages: []` 是想关掉全部页面——这是配置错误，不能静默变成"全放行"。
        raise ValueError('webapp.pages 为空，页面没有任何模块')
    if config.get('default_page') not in wanted:
        config['default_page'] = wanted[0]
    modules = []
    for slug in wanted:
        options = {**config['options'].get(slug, {}), **overrides.get(slug, {})}
        modules.append(load_module(slug)(_project_root(root), options))   # 按需导入
    return modules


def make_handler(app):
    """HTTP 处理：把请求交给 Application；模块自己写响应时返回 None。"""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        server_version = 'rl-infra-workbench/1.0'

        def log_message(self, *args):          # 不要每几秒刷一行访问日志
            return

        def _send(self, status, content_type, body):
            payload = body.encode('utf-8') if isinstance(body, str) else body
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            if self.command != 'HEAD':
                try:
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    # 浏览器切页/取消慢请求时客户端会主动断开，不应刷服务端 traceback。
                    return

        def _dispatch(self, method):
            parsed = urllib.parse.urlparse(self.path)
            query = urllib.parse.parse_qs(parsed.query)
            if method == 'POST':
                origin = self.headers.get('Origin')
                if (self.headers.get('Sec-Fetch-Site') == 'cross-site'
                        or (origin and urllib.parse.urlparse(origin).netloc != self.headers.get('Host'))):
                    self._send(403, 'text/plain; charset=utf-8', 'cross-origin request rejected')
                    return
            try:
                result = (app.handle_get(parsed.path, query, handler=self) if method == 'GET'
                          else app.handle_post(parsed.path, query))
            except Exception as exc:            # 单个模块出错不能打死整个服务
                self._send(500, 'text/plain; charset=utf-8', f'{type(exc).__name__}: {exc}')
                return
            if result is None:                  # 模块自己已经写完响应
                return
            self._send(*result)

        def do_GET(self):
            self._dispatch('GET')

        def do_HEAD(self):
            self._dispatch('GET')

        def do_POST(self):
            self._dispatch('POST')

    return Handler


def serve(app, *, host='127.0.0.1', port=8360, open_browser=True, log=None):
    log = log or (lambda message: print(message, flush=True))
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    page = app.initial_page()
    url = f'http://{host}:{port}/' + (f'#{page}' if page else '')
    log(f'网页工作台: {url}')
    log('页面: ' + ', '.join(f'{module.nav_label}({slug})' for slug, module in app.modules.items()))
    if open_browser:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:
            pass
    return httpd


def banner(config):
    if config.get('warning'):
        return config['warning'] + f'（{config["path"]}）'
    return '配置: ' + shlex.quote(config['path']) + ('' if config['exists'] else '（不存在，用默认值）')
