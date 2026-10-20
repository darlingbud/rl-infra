"""本地看板配置：读 `configs/infrastructure/dashboard.yaml`。

与实验配置完全无关（不参与 Hydra 组合、不影响训练），只用 PyYAML 解析，
因此任意带 PyYAML 的 python3 都能跑。服务器名字统一走 `rl_infra.infrastructure.servers`，
不在本文件里重复维护主机名或远端路径。
"""
from pathlib import Path

import yaml

from rl_infra.infrastructure.servers import load_servers, project_root, resolve_server
from rl_infra.infrastructure.logging import groups as metric_groups

CONFIG_RELATIVE = Path('configs/infrastructure/dashboard.yaml')
MODES = ('panes', 'overlay')
LOCAL = 'local'
SAFE_RUN = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-')


class DashboardConfigError(ValueError):
    """看板配置不合法；消息里带字段路径，便于直接改 yaml。"""


def _positive(value, path, *, allow_zero=False):
    if not isinstance(value, int) or isinstance(value, bool) or value < (0 if allow_zero else 1):
        raise DashboardConfigError(f'{path}: 需要{"非负" if allow_zero else "正"}整数，收到 {value!r}')
    return value


def _run_name(value, path):
    """run 可写：latest（最新）/ <run 名>（在任意实验档下找）/ <实验档>/<run 名>。

    输出目录是 `runs/<实验档>/<run>`（train.py 用 config.name 建目录，改名后不再是 runs/default）。
    """
    name = str(value or '').strip().strip('/')
    parts = name.split('/')
    safe = (name and len(parts) <= 2
            and all(part and part not in ('.', '..') and set(part) <= SAFE_RUN for part in parts))
    if name == 'latest' or safe:
        return name
    raise DashboardConfigError(
        f'{path}: run 只能是 latest、run 名、或 <实验档>/<run 名>（[A-Za-z0-9._-]，不能含 .. 或多层路径），'
        f'收到 {value!r}')


def _groups(values, path):
    groups = [str(item).strip() for item in (values or [])]
    if not groups:
        raise DashboardConfigError(f'{path}: 至少给一个组名（auto 或 metric_groups.GROUPS 里的组）')
    known = set(metric_groups.GROUPS) | {metric_groups.ALL, 'auto'}
    unknown = [name for name in groups if name not in known]
    if unknown:
        raise DashboardConfigError(
            f'{path}: 未知指标组 {unknown}；可用 auto / all / ' + ', '.join(metric_groups.GROUPS))
    return groups


def load_dashboard(root=None, path=None):
    """读看板配置并校验，返回 dict（server 已解析成 servers.yaml 的条目）。

    条目里的 pane 已经带好 `ssh` / `runs_root` / `label`，取数层不再碰配置文件。
    """
    root = project_root(root)
    target = Path(path).expanduser() if path else root / CONFIG_RELATIVE
    if not target.is_file():
        raise DashboardConfigError(f'缺少看板配置: {target}')
    raw = yaml.safe_load(target.read_text(encoding='utf-8')) or {}
    servers = load_servers(root)

    views = raw.get('views') or []
    if not views:
        raise DashboardConfigError(f'{target}: views 段为空（至少一页、一栏）')
    parsed = []
    for index, view in enumerate(views):
        where = f'views[{index}]'
        title = str(view.get('title') or f'第 {index + 1} 页').strip()
        mode = str(view.get('mode') or 'panes').strip()
        if mode not in MODES:
            raise DashboardConfigError(f'{where}.mode: 只能是 {MODES}，收到 {mode!r}')
        groups = _groups(view['groups'], f'{where}.groups') if view.get('groups') else None
        panes = []
        for pane_index, pane in enumerate(view.get('panes') or []):
            panes.append(_pane(pane, f'{where}.panes[{pane_index}]', root))
        if not panes:
            raise DashboardConfigError(f'{where}.panes: 至少一栏')
        if mode == 'overlay' and len(panes) < 2:
            raise DashboardConfigError(f'{where}.panes: overlay 模式需要至少两栏才能对比')
        parsed.append({'title': title, 'mode': mode, 'groups': groups, 'panes': panes})

    cache_dir = Path(raw.get('cache_dir') or 'outputs/workbench/training').expanduser()
    if not cache_dir.is_absolute():
        cache_dir = root / cache_dir
    return {
        'path': str(target),
        'refresh_seconds': _positive(raw.get('refresh_seconds', 10), 'refresh_seconds'),
        'window': _positive(raw.get('window', 600), 'window', allow_zero=True),
        'max_keys': _positive(raw.get('max_keys', 24), 'max_keys'),
        'cache_dir': str(cache_dir),
        'groups': _groups(raw.get('groups', ['auto']), 'groups'),
        'views': parsed,
    }


def _pane(raw, where, root):
    if not isinstance(raw, dict):
        raise DashboardConfigError(f'{where}: 需要 {{server: ..., run: ...}} 形式')
    name = str(raw.get('server') or '').strip()
    if not name:
        raise DashboardConfigError(f'{where}.server: 必填（servers.yaml 的 id 或别名，或 local）')
    run = _run_name(raw.get('run', 'latest'), f'{where}.run')
    if name == LOCAL:
        entry = {'ssh': None, 'runs_root': str(root / 'runs'), 'id': LOCAL, 'user': None,
                 'remote_root': str(root)}
    else:
        try:
            entry = dict(resolve_server(name, root))
        except ValueError as exc:
            raise DashboardConfigError(f'{where}.server: {exc}') from exc
    label = str(raw.get('label') or (entry['id'] if name == LOCAL else entry.get('ssh') or entry['id']))
    groups = _groups(raw['groups'], f'{where}.groups') if raw.get('groups') else None
    return {'server': entry, 'run': run, 'label': label, 'groups': groups}
