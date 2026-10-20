"""训练看板页面：片段、模块样式与前端 JS（可被网页工作台当作模块挂载）。

- **样式**：只用 `rl_infra/infrastructure/workbench/static/design.css` 的设计令牌与公共组件类
  （见 `docs/网页样式规范.md`），本模块的 `MODULE_CSS` 只描述结构，不写死颜色/字号。
- **曲线**：vendored 的 uPlot（`rl_infra/infrastructure/workbench/static/vendor/uplot/`），配色从令牌读取，
  切主题（`themechange` 事件）会重建图表。
- **两种用法**：工作台里壳按 `/module/training.{html,js,css}` 加载；`--html` 快照则由
  `page(state)` 把设计表、模块样式与 uPlot 一起内联成离线单文件。

状态结构（服务端产出，`infrastructure/workbench/training/state.py`）：

    {"refreshed_at": "10:35:12", "refresh_seconds": 10,
     "views": [{"title": "...", "mode": "panes"|"overlay",
                "panes": [{"label": "server2", "run": "mimic/xxx", "status": "running",
                           "iteration": 123, "error": null,
                           "charts": [{"key": "Disc/loss", "value": 1.88,
                                       "series": [{"label": "server2", "points": [[0, 2.4]]}]}]}]}]}
"""
import json
from pathlib import Path

WEB_STATIC = Path(__file__).resolve().parents[1] / 'static'
DESIGN_CSS = WEB_STATIC / 'design.css'
UPLOT_DIR = WEB_STATIC / 'vendor' / 'uplot'
UPLOT_JS = UPLOT_DIR / 'uPlot.iife.min.js'
UPLOT_CSS = UPLOT_DIR / 'uPlot.min.css'

# 模块自带样式：只描述结构与 uPlot 对齐，颜色/字号一律引用 design.css 的令牌。
MODULE_CSS = """
.training-page { display:flex; flex-direction:column; gap:18px; }
.training-page .hero { display:flex; align-items:flex-end; gap:24px; }
.training-page .hero-copy { flex:1; min-width:260px; }
.training-page .hero-copy p { margin-top:6px; color:var(--fg-muted); font-size:var(--fs-sm); }
.training-page .stamp { color:var(--fg-muted); }
.training-page .kpis { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; }
.training-page .kpi { position:relative; overflow:hidden; min-height:112px; padding:16px 18px; border:1px solid var(--line); border-radius:var(--r-md); background:linear-gradient(145deg,var(--surface),color-mix(in srgb,var(--surface-2) 66%,var(--surface))); }
.training-page .kpi::before { content:""; position:absolute; width:90px; height:90px; right:-35px; top:-35px; border-radius:50%; background:var(--accent-soft); }
.training-page .kpi-label { color:var(--fg-muted); font-size:var(--fs-xs); letter-spacing:.04em; text-transform:uppercase; }
.training-page .kpi-value { margin-top:8px; font-size:var(--fs-2xl); font-weight:700; line-height:1; }
.training-page .kpi-note { margin-top:9px; color:var(--fg-subtle); font-size:var(--fs-xs); }
.training-page .kpi.bad .kpi-value { color:var(--bad); }
.training-page .kpi.good .kpi-value { color:var(--ok); }
.training-page .toolbar { display:flex; align-items:center; gap:10px; flex-wrap:wrap; padding:10px; border:1px solid var(--line); border-radius:var(--r-md); background:var(--surface); }
.training-page .toolbar .metric-search { width:min(300px,100%); }
.training-page .category-tabs { display:flex; gap:4px; overflow:auto; }
.training-page .view-tabs { padding:0 2px; }
.training-page .main { min-height:300px; }
.training-page .main > .grid { align-items:start; }
.training-page .main.layout-2 .cols-tight { grid-template-columns:repeat(2,minmax(0,1fr)); }
.training-page .main.layout-3 .cols-tight { grid-template-columns:repeat(3,minmax(0,1fr)); }
.training-page .main.layout-4 .cols-tight { grid-template-columns:repeat(4,minmax(0,1fr)); }
.training-page .run-card { padding:0; overflow:hidden; }
.training-page .run-card > .card-head { margin:0; padding:14px 16px; border-bottom:1px solid var(--line); background:color-mix(in srgb,var(--surface-2) 55%,var(--surface)); }
.training-page .run-card .run-info { flex:1; min-width:140px; }
.training-page .run-card .run-name { margin-top:2px; max-width:520px; color:var(--fg-muted); font-size:var(--fs-xs); }
.training-page .run-card .charts-wrap { padding:12px; }
.training-page .error-card { min-height:150px; display:flex; flex-direction:column; }
.training-page .error-card .error-actions { margin-top:auto; padding-top:14px; }
.training-page .chart { position:relative; min-width:0; padding:11px; border:1px solid var(--line); border-radius:var(--r-sm); background:var(--surface-2); cursor:pointer; transition:border-color var(--speed),transform var(--speed); }
.training-page .chart:hover { border-color:var(--line-strong); transform:translateY(-1px); }
.training-page .chart-head { display:flex; align-items:flex-start; gap:8px; min-height:34px; margin-bottom:4px; }
.training-page .chart-name { min-width:0; color:var(--fg-muted); font-size:var(--fs-xs); line-height:1.35; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.training-page .chart-val { margin-left:auto; color:var(--fg); font-size:var(--fs-lg); font-weight:650; }
.training-page .favorite { width:20px; flex:0 0 auto; border:0; background:transparent; color:var(--fg-subtle); cursor:pointer; padding:0; }
.training-page .favorite.on { color:var(--warn); }
.training-page .plot { min-height:112px; }
.training-page .legend { display:flex; flex-wrap:wrap; gap:12px; margin-top:6px; color:var(--fg-muted); font-size:var(--fs-xs); }
.training-page .legend .swatch { display:inline-block; width:8px; height:8px; margin-right:4px; border-radius:2px; }
.training-page .chart-drawer-plot { min-height:300px; padding:12px; border:1px solid var(--line); border-radius:var(--r-md); background:var(--surface-2); }
.training-page .chart-drawer .metric-value { font-size:36px; font-weight:700; }
.training-page .loading-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; }
.training-page .loading-grid .skeleton { height:112px; }
.training-page .uplot { font-family:inherit; }
.training-page .u-legend { font-size:var(--fs-xs); color:var(--fg-muted); }
.training-page .u-legend .u-value { color:var(--fg); }
.training-page .u-cursor-x, .training-page .u-cursor-y { border-color:var(--line-strong); }
.training-page .u-select { background:var(--accent-soft); }
@media(max-width:1250px) { .training-page .kpis { grid-template-columns:repeat(2,1fr); } .training-page .main.layout-4 .cols-tight { grid-template-columns:repeat(3,1fr); } }
@media(max-width:760px) { .training-page .hero { align-items:flex-start; flex-direction:column; } .training-page .kpis { grid-template-columns:1fr 1fr; } .training-page .main .cols-tight { grid-template-columns:1fr!important; } }
"""

# Backwards-compatible public name used by snapshot/tests from the original dashboard.
STYLE = MODULE_CSS

FRAGMENT = """<div class="training-page">
  <section class="hero">
    <div class="hero-copy">
      <h1>训练任务态势</h1>
      <p>聚合远端训练状态，优先暴露异常、进度和核心指标。</p>
    </div>
    <span class="stamp">等待首次同步…</span>
    <button class="btn reload">↻ 立即刷新</button>
  </section>
  <section class="kpis" aria-label="训练概览">
    <div class="kpi"><div class="kpi-label">训练任务</div><div class="kpi-value num" data-kpi="runs">—</div><div class="kpi-note">当前配置中的 run</div></div>
    <div class="kpi good"><div class="kpi-label">正常来源</div><div class="kpi-value num" data-kpi="healthy">—</div><div class="kpi-note">可读取训练指标</div></div>
    <div class="kpi bad"><div class="kpi-label">异常来源</div><div class="kpi-value num" data-kpi="errors">—</div><div class="kpi-note">需要关注的连接或数据错误</div></div>
    <div class="kpi"><div class="kpi-label">最高迭代</div><div class="kpi-value num" data-kpi="iteration">—</div><div class="kpi-note">所有来源中的最大 iteration</div></div>
  </section>
  <section class="toolbar">
    <div class="view-tabs tabs"></div>
    <span class="spacer"></span>
    <input class="input metric-search" type="search" placeholder="搜索指标，例如 reward / termination">
    <select class="select metric-category" aria-label="指标分类">
      <option value="all">全部指标</option><option value="core">核心</option><option value="reward">奖励</option>
      <option value="termination">终止</option><option value="performance">性能</option><option value="amp">AMP</option>
      <option value="favorites">收藏</option>
    </select>
    <div class="segmented layout-switch" aria-label="图表列数"><button data-cols="2">2列</button><button data-cols="3" class="on">3列</button><button data-cols="4">4列</button></div>
  </div>
  <div class="main layout-3"><div class="loading-grid"><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div></div></div>
  <div class="drawer-backdrop chart-backdrop"></div>
  <aside class="drawer chart-drawer" aria-hidden="true">
    <div class="drawer-head"><div><div class="subtle xs">METRIC DETAIL</div><div class="drawer-title mono">—</div></div><button class="btn quiet icon-btn drawer-close" aria-label="关闭">×</button></div>
    <div class="metric-value num">—</div><div class="muted sm drawer-series"></div>
    <div class="drawer-section"><h3>完整趋势</h3><div class="chart-drawer-plot"></div></div>
  </aside>
</div>
"""

# 前端逻辑：ES 模块，导出 mount(root)。配色/网格色全部从 design.css 令牌读取。
SCRIPT = r"""
const FALLBACK_PALETTE = ['#4c9ef0','#3fb950','#d29922','#f778ba','#a371f7','#39c5cf','#ff7b72','#7ee787'];
let current = 0;
let state = null;
let timer = null;
let lib = null;
let activeRoot = null;
let metricQuery = '';
let metricCategory = 'all';
let layoutColumns = 3;
let drawerPlot = null;
let favorites = new Set();
try { favorites = new Set(JSON.parse(localStorage.getItem('rl-infra-metric-favorites') || '[]')); } catch (e) { /* offline/node */ }
const viewCache = new Map();     // viewIndex -> {sig, element, plots: [{u, host, paneIndex, key}]}
let resizeBound = false;
let themeBound = false;

function token(name, fallback) {
  try {
    const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return value || fallback;
  } catch (e) { return fallback; }
}

function palette() {
  return FALLBACK_PALETTE.map(function (fallback, i) { return token('--chart-' + (i + 1), fallback); });
}

function gridStyle() {
  return {grid: token('--chart-grid', '#232b35'), tick: token('--chart-tick', '#39424e'),
          label: token('--fg-subtle', '#6e7d8c')};
}

function fmt(v) {
  if (v === null || v === undefined) return '—';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e5 || a < 1e-3) return v.toExponential(1);
  if (a >= 100) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  return v.toFixed(4);
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function loadAsset(tag, attrs) {
  return new Promise(function (resolve, reject) {
    const node = document.createElement(tag);
    Object.keys(attrs).forEach(function (key) { node[key] = attrs[key]; });
    node.onload = resolve;
    node.onerror = function () { reject(new Error('加载失败: ' + (attrs.href || attrs.src))); };
    document.head.append(node);
  });
}

async function ensureLib() {
  if (lib) return lib;
  if (!window.uPlot) {
    await loadAsset('link', {rel: 'stylesheet', href: '/static/vendor/uplot/uPlot.min.css'});
    await loadAsset('script', {src: '/static/vendor/uplot/uPlot.iife.min.js'});
  }
  lib = window.uPlot;
  return lib;
}

function seriesData(points) {
  const xs = [], ys = [];
  (points || []).forEach(function (p) {
    // uPlot 不接受非有限值（缺 iteration 的点也一样），先在客户端滤掉。
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) return;
    xs.push(p[0]); ys.push(p[1]);
  });
  return [xs, ys];
}

// uPlot 用 canvas 的 font 串量刻度文字，必须是合法的 canvas 字体（不能写 inherit/var()），
// 否则量出的刻度高度为 0，画布高度也算成 0 —— 页面就只剩空框。
const AXIS_FONT = '11px -apple-system, "Segoe UI", Roboto, "Noto Sans CJK SC", sans-serif';

function axisX(style) {
  return {stroke: style.label, grid: {stroke: style.grid, width: 1},
          ticks: {stroke: style.tick, width: 1}, font: AXIS_FONT, size: 22,
          values: function (u, vals) {
            return vals.map(function (v) { return String(Math.round(v)); }); }};
}

function axisY(style) {
  return {stroke: style.label, grid: {stroke: style.grid, width: 1},
          ticks: {stroke: style.tick, width: 1}, font: AXIS_FONT, size: 46,
          values: function (u, vals) { return vals.map(fmt); }};
}

function gradient(color, fallbackHeight) {
  return function (u) {
    // fill 在布局完成前就会被调用，那时 u.height 还没赋值（浏览器里就是报
    // "createLinearGradient ... non-finite" 的原因）；u.bbox 是绘图区几何，
    // 画之前就已经就绪，位置与单位都是 CSS 像素。
    const box = (u && u.bbox) || {};
    const top = Number.isFinite(box.top) ? box.top : 0;
    const bottom = Number.isFinite(box.height) ? top + box.height : (fallbackHeight || 96);
    const g = u.ctx.createLinearGradient(0, top, 0, bottom);
    g.addColorStop(0, color + '4d');
    g.addColorStop(1, color + '00');
    return g;
  };
}

function makeChart(host, labels, colors, options) {
  options = options || {};
  const width = Math.max(160, host.clientWidth || 200);
  // 先把高度取出来：在 opts 的初始化表达式里引用 opts 会踩暂时性死区（TDZ）报错。
  const height = Number.isFinite(options.height) ? options.height : 96;
  const style = gridStyle();
  const opts = {
    width: width, height: height, padding: [6, 4, 0, 0],
    cursor: {show: true, x: true, y: false, points: {show: false}},
    // 小图不显示 uPlot 自带图例（标题行已经给出最新值，省下的高度留给曲线）；
    // 叠加页需要对照多台，才打开图例。
    legend: {show: !!options.legend, live: true},
    scales: {x: {time: false}, y: {auto: true}},
    axes: [axisX(style), axisY(style)],
    series: [{}].concat(labels.map(function (label, i) {
      return {label: label, stroke: colors[i], width: 1.8, points: {show: false},
              fill: options.fill ? gradient(colors[i], height) : undefined};
    })),
  };
  return new lib(opts, [[], ...labels.map(function () { return []; })], host);
}

function viewSignature(view) {
  return metricCategory + '|' + metricQuery + '|' + layoutColumns + '|' + view.mode + '|' + view.panes.map(function (pane) {
    return [pane.label, pane.run, pane.error ? 'err' : '', (pane.charts || []).map(function (c) {
      return c.key; }).join(',')].join('~');
  }).join(';');
}

function statusChip(pane) {
  const names = {running:'运行中', done:'已完成', error:'异常', stale:'停滞'};
  const chip = el('span', 'chip ' + (pane.status || 'stale'), names[pane.status] || pane.status || '未知');
  chip.append(el('span', 'dot'));
  return chip;
}

function categoryOf(key) {
  const text = String(key || '').toLowerCase();
  if (text.includes('termination') || text.includes('failure')) return 'termination';
  if (text.includes('reward') || text.includes('score')) return 'reward';
  if (text.includes('disc/') || text.includes('amp')) return 'amp';
  if (text.includes('fps') || text.includes('time') || text.includes('loss') || text.includes('noise') || text.includes('learning')) return 'performance';
  return 'core';
}

function chartVisible(chart) {
  const key = String(chart.key || '');
  if (metricQuery && !key.toLowerCase().includes(metricQuery)) return false;
  if (metricCategory === 'favorites') return favorites.has(key);
  return metricCategory === 'all' || categoryOf(key) === metricCategory;
}

function filteredView(view) {
  return {...view, panes:(view.panes || []).map(function (pane) {
    return {...pane, charts:(pane.charts || []).filter(chartVisible)};
  })};
}

function saveFavorites() {
  try { localStorage.setItem('rl-infra-metric-favorites', JSON.stringify(Array.from(favorites))); } catch (e) { /* ignore */ }
}

function rebuildCurrent() {
  dropCharts(current);
  if (state && activeRoot) render(activeRoot, state);
}

function updateKpis(root, payload) {
  const panes = (payload.views || []).reduce(function (all, view) {
    (view.panes || []).forEach(function (pane) {
      if (!all.some(function (item) { return item.label === pane.label && item.run === pane.run; })) all.push(pane);
    });
    return all;
  }, []);
  const errors = panes.filter(function (pane) { return !!pane.error || pane.status === 'error'; }).length;
  const healthy = panes.filter(function (pane) { return pane.status === 'running' || pane.status === 'done'; }).length;
  const iteration = panes.reduce(function (value, pane) {
    return Number.isFinite(pane.iteration) ? Math.max(value, pane.iteration) : value;
  }, 0);
  const values = {runs:panes.length, healthy:healthy, errors:errors, iteration:iteration || '—'};
  Object.keys(values).forEach(function (key) {
    const node = root.querySelector('[data-kpi="' + key + '"]'); if (node) node.textContent = values[key];
  });
  try { window.dispatchEvent(new CustomEvent('workbench:health', {detail:{
    text:errors ? errors + ' 个来源异常' : healthy + ' 个来源正常', status:'最近同步 ' + (payload.refreshed_at || '—')
  }})); } catch (e) { /* static harness */ }
}

function paneCard(pane) {
  const card = el('div', 'card run-card' + (pane.error ? ' error-card' : ''));
  const head = el('div', 'card-head');
  const info = el('div', 'run-info');
  info.append(el('div', 'card-title', pane.label), el('div', 'run-name mono truncate', pane.run || '未选择 run'));
  head.append(info);
  if (pane.status) head.append(statusChip(pane));
  if (pane.iteration !== undefined && pane.iteration !== null) {
    head.append(el('span', 'chip num', 'it ' + pane.iteration));
  }
  if (pane.note) head.append(el('span', 'chip warn xs', pane.note));
  card.append(head);
  if (pane.error) {
    const body = el('div', 'charts-wrap');
    body.append(el('div', 'error-text', pane.error));
    const actions = el('div', 'error-actions row');
    const retry = el('button', 'btn sm', '↻ 重试连接');
    retry.onclick = async function () { try { await fetch('/api/training/refresh', {method:'POST'}); } catch (e) {} load(activeRoot); };
    actions.append(retry); body.append(actions); card.append(body); return card;
  }
  if (!pane.charts || !pane.charts.length) { card.append(el('div', 'empty', '当前筛选下没有指标')); return card; }
  const charts = el('div', 'grid cols-tight');
  pane.charts.forEach(function (chart) {
    const box = el('div', 'chart');
    box.title = chart.key;
    const title = el('div', 'chart-head');
    const star = el('button', 'favorite' + (favorites.has(chart.key) ? ' on' : ''), favorites.has(chart.key) ? '★' : '☆');
    star.title = '收藏指标';
    star.onclick = function (event) {
      if (event && event.stopPropagation) event.stopPropagation();
      if (favorites.has(chart.key)) favorites.delete(chart.key); else favorites.add(chart.key);
      saveFavorites(); rebuildCurrent();
    };
    title.append(star, el('span', 'chart-name mono truncate', chart.key), el('span', 'chart-val num', fmt(chart.value)));
    const plot = el('div', 'plot');
    box.append(title, plot);
    box.onclick = function () { openMetric(chart, pane.label); };
    charts.append(box);
    chart.__plot = plot;
  });
  const wrap = el('div', 'charts-wrap'); wrap.append(charts); card.append(wrap);
  return card;
}

function openMetric(chart, source) {
  if (!activeRoot) return;
  const drawer = activeRoot.querySelector('.chart-drawer');
  const backdrop = activeRoot.querySelector('.chart-backdrop');
  drawer.querySelector('.drawer-title').textContent = chart.key;
  drawer.querySelector('.metric-value').textContent = fmt(chart.value);
  drawer.querySelector('.drawer-series').textContent = '来源：' + source + ' · ' + categoryOf(chart.key);
  drawer.classList.add('on'); backdrop.classList.add('on');
  if (drawer.setAttribute) drawer.setAttribute('aria-hidden','false');
  const host = drawer.querySelector('.chart-drawer-plot');
  if (drawerPlot) drawerPlot.destroy(); host.innerHTML = '';
  drawerPlot = makeChart(host, [source], palette(), {height:300, fill:true, legend:true});
  drawerPlot.setData(seriesData(chart.series && chart.series[0] ? chart.series[0].points : []));
}

function closeMetric() {
  if (!activeRoot) return;
  const drawer = activeRoot.querySelector('.chart-drawer');
  const backdrop = activeRoot.querySelector('.chart-backdrop');
  drawer.classList.remove('on'); backdrop.classList.remove('on');
  if (drawer.setAttribute) drawer.setAttribute('aria-hidden','true');
}

function overlayCard(key, panes) {
  const card = el('div', 'card');
  const head = el('div', 'card-head');
  head.append(el('span', 'card-title mono', key));
  const plot = el('div', 'plot');
  const legend = el('div', 'legend');
  card.append(head, plot, legend);
  return {card: card, plot: plot, legend: legend};
}

function buildView(view) {
  const element = el('div', 'grid cols-auto');
  const plots = [];
  if (view.mode === 'overlay') {
    const keys = [];
    view.panes.forEach(function (pane) {
      (pane.charts || []).forEach(function (c) { if (keys.indexOf(c.key) < 0) keys.push(c.key); });
    });
    if (!keys.length) element.append(el('div', 'card empty', '这一页还没有数据'));
    keys.forEach(function (key) {
      const made = overlayCard(key, view.panes);
      element.append(made.card);
      plots.push({kind: 'overlay', key: key, host: made.plot, legend: made.legend});
    });
  } else {
    view.panes.forEach(function (pane, paneIndex) {
      const card = paneCard(pane);
      element.append(card);
      (pane.charts || []).forEach(function (chart) {
        if (chart.__plot) plots.push({kind: 'pane', paneIndex: paneIndex, key: chart.key,
                                      host: chart.__plot, label: pane.label});
      });
    });
  }
  return {element: element, plots: plots};
}

function fillLegend(node, entries) {
  node.innerHTML = '';
  entries.forEach(function (entry) {
    const item = el('span');
    const swatch = el('span', 'swatch');
    swatch.style.background = entry.color;
    item.append(swatch, document.createTextNode(entry.label + ' ' + fmt(entry.value)));
    node.append(item);
  });
}

function fitCharts() {
  // uPlot 在构造时按 opts 尺寸算一次画布；拿不到真实宽高（容器刚插入/刚显示）会留下
  // 0 高的画布，这里在布局完成后按实际宽度再校正一次，顺便处理窗口变化。
  viewCache.forEach(function (entry) {
    entry.plots.forEach(function (plot) {
      const width = plot.host.clientWidth;
      if (!plot.u || !width) return;
      plot.u.setSize({width: Math.max(160, width), height: plot.u.height || 96});
    });
  });
}

function scheduleFit() {
  // 两帧之后：第一帧完成布局，第二帧尺寸稳定。
  requestAnimationFrame(function () { requestAnimationFrame(fitCharts); });
}

function updateView(entry, view) {
  if (!entry.plots.length) return;
  const colors = palette();
  if (view.mode === 'overlay') {
    const labels = view.panes.map(function (pane) { return pane.label; });
    entry.plots.forEach(function (plot) {
      const perPane = view.panes.map(function (pane) {
        const chart = (pane.charts || []).find(function (c) { return c.key === plot.key; });
        return chart || {series: [{points: []}], value: null};
      });
      const data = [seriesData(perPane[0].series[0] ? perPane[0].series[0].points : [])[0]];
      perPane.forEach(function (chart) {
        data.push(seriesData(chart.series[0] ? chart.series[0].points : [])[1]);
      });
      if (!plot.u) plot.u = makeChart(plot.host, labels, colors, {height: 150, legend: true});
      plot.u.setData(data);
      fillLegend(plot.legend, view.panes.map(function (pane, i) {
        const chart = (pane.charts || []).find(function (c) { return c.key === plot.key; });
        return {label: pane.label, value: chart ? chart.value : null,
                color: colors[i % colors.length]};
      }));
    });
    return;
  }
  entry.plots.forEach(function (plot) {
    const pane = view.panes[plot.paneIndex];
    const chart = (pane.charts || []).find(function (c) { return c.key === plot.key; });
    const points = chart && chart.series[0] ? chart.series[0].points : [];
    // 结构没变就复用实例（只 setData），宽度变了才重建。
    if (!plot.u) plot.u = makeChart(plot.host, [plot.key], colors, {fill: true});
    plot.u.setData(seriesData(points));
  });
}

function renderTabs(root, views) {
  const tabs = root.querySelector('.view-tabs');
  const titles = views.map(function (view) {
    return view.title + (view.mode === 'overlay' ? ' ⇄' : ''); }).join('|');
  if (tabs.dataset.sig === titles) {
    Array.prototype.forEach.call(tabs.children, function (node, i) {
      node.className = 'tab' + (i === current ? ' on' : '');
    });
    return;
  }
  tabs.dataset.sig = titles;
  tabs.innerHTML = '';
  views.forEach(function (view, i) {
    const tab = el('button', 'tab' + (i === current ? ' on' : ''),
                   view.title + (view.mode === 'overlay' ? ' ⇄' : ''));
    tab.onclick = function () { current = i; render(root, state); };
    tabs.append(tab);
  });
}

function dropCharts(viewIndex) {
  const entry = viewCache.get(viewIndex);
  if (!entry) return;
  entry.plots.forEach(function (plot) { if (plot.u) plot.u.destroy(); });
  entry.element.remove();
  viewCache.delete(viewIndex);
}

function render(root, payload) {
  state = payload;
  if (!payload.views || !payload.views.length) return;
  updateKpis(root, payload);
  renderTabs(root, payload.views);
  current = Math.min(current, payload.views.length - 1);
  const view = filteredView(payload.views[current]);
  const main = root.querySelector('.main');
  main.className = 'main layout-' + layoutColumns;
  let entry = viewCache.get(current);
  const signature = viewSignature(view);
  if (!entry || entry.sig !== signature) {
    if (entry) dropCharts(current);
    const made = buildView(view);
    entry = {sig: signature, element: made.element, plots: made.plots};
    viewCache.set(current, entry);
    main.innerHTML = '';
    main.append(entry.element);
    requestAnimationFrame(function () { updateView(entry, view); scheduleFit(); });
  } else {
    // 结构没变：只更新数据（实例复用，刷新不闪）。
    main.innerHTML = '';
    main.append(entry.element);
    updateView(entry, view);
  }
  const stamp = root.querySelector('.stamp');
  stamp.textContent = '服务端最后取数 ' + (payload.refreshed_at || '—') +
    (payload.refresh_seconds ? '（每 ' + payload.refresh_seconds + 's 拉一次）' : '');
}

function setStamp(root, text) {
  const stamp = root.querySelector('.stamp');
  if (stamp) stamp.textContent = text;
}

async function load(root) {
  let payload;
  try {
    const res = await fetch('/api/training/state', {cache: 'no-store'});
    payload = await res.json();
  } catch (e) {
    setStamp(root, '连接服务失败：' + e);
    return;
  }
  try {
    await ensureLib();
    render(root, payload);
  } catch (e) {
    // 渲染出错要和网络错误区分开，否则一个绘图 bug 会被误报成"连接失败"。
    console.error('训练看板渲染失败', e);
    setStamp(root, '渲染失败：' + e);
  }
}

export async function mount(root) {
  activeRoot = root;
  const snapshotNode = root.querySelector('script.training-snapshot');
  if (snapshotNode) {                       // 静态快照：渲染一次（uPlot 已内联，不再请求）
    await ensureLib();
    render(root, JSON.parse(snapshotNode.textContent));
    const button = root.querySelector('.reload');
    if (button) button.onclick = function () { location.reload(); };
    return;
  }
  const button = root.querySelector('.reload');
  if (button) {
    button.onclick = async function () {
      try { await fetch('/api/training/refresh', {method: 'POST'}); } catch (e) { /* 照常拉状态 */ }
      load(root);
    };
  }
  const search = root.querySelector('.metric-search');
  if (search) search.oninput = function () { metricQuery = search.value.trim().toLowerCase(); rebuildCurrent(); };
  const category = root.querySelector('.metric-category');
  if (category) category.onchange = function () { metricCategory = category.value; rebuildCurrent(); };
  const layout = root.querySelector('.layout-switch');
  if (layout) Array.prototype.forEach.call(layout.children, function (node) {
    node.onclick = function () {
      layoutColumns = Number(node.dataset.cols || 3);
      Array.prototype.forEach.call(layout.children, function (other) { other.className = other === node ? 'on' : ''; });
      rebuildCurrent();
    };
  });
  const close = root.querySelector('.drawer-close'); if (close) close.onclick = closeMetric;
  const backdrop = root.querySelector('.chart-backdrop'); if (backdrop) backdrop.onclick = closeMetric;
  if (!resizeBound) {
    resizeBound = true;
    window.addEventListener('resize', fitCharts);
    if (typeof ResizeObserver !== 'undefined') {
      // 容器从隐藏变可见、或换页/改窗口宽度时，补一次尺寸（创建时宽高可能是 0）。
      new ResizeObserver(fitCharts).observe(root);
    }
  }
  if (!themeBound) {
    // 图表配色在构造时读取令牌，切主题要重建当前页的图表。
    themeBound = true;
    window.addEventListener('themechange', function () {
      const index = current;
      dropCharts(index);
      if (state) render(root, state);
    });
  }
  await load(root);
  timer = setInterval(function () { load(root); }, 3000);
}

export function unmount() {
  if (timer) { clearInterval(timer); timer = null; }
}
"""


def css():
    """模块样式（工作台按 `/module/training.css` 加载）。"""
    return MODULE_CSS


def _vendored(path):
    try:
        return path.read_text(encoding='utf-8')
    except OSError:
        return ''


def fragment(state=None):
    """页面片段（工作台直接插入）；`state` 非空时内嵌快照，用于离线单文件。"""
    markup = FRAGMENT
    if state is not None and not isinstance(state, str):
        blob = json.dumps(state, ensure_ascii=False, allow_nan=False)
        markup += f'<script type="application/json" class="training-snapshot">{blob}</script>'
    return markup


def page(state=None):
    """自包含单文件（`--html` 快照用）：设计令牌 + 模块样式 + uPlot 全部内联，离线可看。"""
    return f"""<!DOCTYPE html>
<html lang="zh" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>训练看板</title>
<style>
{_vendored(DESIGN_CSS)}
{MODULE_CSS}
{_vendored(UPLOT_CSS)}
.training-page .head {{ border-bottom:1px solid var(--line); }}
</style>
</head>
<body>
{fragment(state)}
<script>{_vendored(UPLOT_JS)}</script>
<script type="module">
{SCRIPT}
mount(document.querySelector('.training-page'));
</script>
</body>
</html>
"""
