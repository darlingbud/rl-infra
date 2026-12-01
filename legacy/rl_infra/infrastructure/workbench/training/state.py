"""训练看板的状态：把各栏的数据源聚合成页面要的结构。

HTTP 路由与页面挂载在网页工作台（`rl_infra/infrastructure/workbench/`），这里只负责"取数 + 组装"。
"""
import time
from concurrent.futures import ThreadPoolExecutor

from rl_infra.infrastructure.workbench.training import series
from rl_infra.infrastructure.workbench.training.sources import RunSource


class DashboardState:
    """所有栏的数据源 + 最近一次快照；取数并发、单栏失败不影响整页。"""

    def __init__(self, config, *, sources=None, shell=None):
        self.config = config
        if sources is not None:
            self.sources = sources
        else:
            # 同一个 run 出现在多页/多栏（例如"并列"与"叠加"两页）时共用同一个数据源：
            # 既省一半 SSH，也避免两个源操作同一份缓存互相覆盖（偏移错乱会让点数翻倍）。
            registry = {}
            self.sources = []
            for view in config['views']:
                row = []
                for pane in view['panes']:
                    key = (pane['server']['id'], pane['run'], pane.get('groups') and tuple(pane['groups']))
                    if key not in registry:
                        registry[key] = RunSource(pane, config['cache_dir'], shell=shell)
                    row.append(registry[key])
                self.sources.append(row)
        self.refreshed_at = None
        self.refresh_errors = []

    def refresh(self):
        """并发刷新每个栏（一次 ssh 往返/栏），返回错误列表（可能为空）。"""
        pairs = [(view_index, pane_index, source)
                 for view_index, sources in enumerate(self.sources)
                 for pane_index, source in enumerate(sources)]
        errors = []
        if pairs:
            with ThreadPoolExecutor(max_workers=max(1, min(8, len(pairs)))) as pool:
                futures = [(pool.submit(source.refresh), (view_index, pane_index, source))
                           for view_index, pane_index, source in pairs]
                for future, (view_index, pane_index, source) in futures:
                    try:
                        future.result()
                    except Exception as exc:  # 单栏取数失败也要让其余栏照常显示
                        message = f'{type(exc).__name__}: {exc}'
                        errors.append({'view': view_index, 'pane': pane_index,
                                       'label': source.label, 'message': message})
                        # 把错误挂回该栏，页面/终端能直接看到原因，而不是显示上一轮的旧数据。
                        source.last = {**(getattr(source, 'last', {}) or {}),
                                       'status': 'error', 'error': message}
        self.refresh_errors = errors
        self.refreshed_at = time.strftime('%H:%M:%S')
        return errors

    def payload(self):
        """页面状态：分页 → 分栏 → 每栏的指标小图与最近值。"""
        views = []
        for view, sources in zip(self.config['views'], self.sources):
            views.append({'title': view['title'], 'mode': view['mode'],
                          'panes': [self._pane_state(view, pane, source)
                                    for pane, source in zip(view['panes'], sources)]})
        return {'refreshed_at': self.refreshed_at,
                'refresh_seconds': self.config['refresh_seconds'],
                'errors': self.refresh_errors,
                'views': views}

    def _pane_state(self, view, pane, source):
        last = getattr(source, 'last', {}) or {}
        # 标签用栏自己的：同一个 run 可能被多栏共用（标签各不相同）。
        state = {'label': pane.get('label') or source.label, 'server': source.server_id,
                 'run': last.get('run'), 'status': last.get('status', 'stale'),
                 'error': last.get('error'), 'charts': []}
        rows = series.parse_lines(source.cached_text())
        summary = series.summarize(rows)
        state['iteration'] = summary['last_iteration']
        groups = pane.get('groups') or view.get('groups') or self.config['groups']
        console = series.console_metrics(source.resolved_config())
        present = set(series.numeric_keys(rows))
        keys = series.keys_for(rows, console_metrics=console, groups=groups,
                               limit=int(self.config.get('max_keys', 24)))
        # 老 run 没有日志档位的控制台键清单时只能自动挑前几项，明说一句，免得看着像"少了指标"。
        if not keys:
            state['note'] = None
        elif (not groups or [str(g) for g in groups] == ['auto']) and not [k for k in console if k in present]:
            state['note'] = f'该 run 没有日志档位清单，自动显示前 {len(keys)} 项'
        else:
            state['note'] = None
        window = int(self.config['window'])
        values = series.latest(rows, keys)
        curves = series.to_series(rows, keys, window)
        state['charts'] = [{'key': key, 'value': values.get(key),
                            'series': [{'label': source.label, 'points': curves[key]}]}
                           for key in keys]
        return state
