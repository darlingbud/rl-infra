"""`metrics.jsonl` → 曲线序列与指标选择。

只做纯数据处理（json/yaml 级别），不依赖 torch，也不依赖训练环境：
看板要能在任意带 PyYAML 的 python3 上跑。组过滤复用
`rl_infra.infrastructure.logging.groups`，与训练时的日志分组规则是同一套。
"""
import json
import math

from rl_infra.infrastructure.logging import groups as metric_groups


def _number(value):
    """有限数值才算数：NaN/Inf 既不能进 JSON（allow_nan=False），也会让前端绘图报错。"""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def parse_lines(text):
    """逐行解析 JSONL；解析不了的行（训练正在写最后一行）直接跳过。"""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def console_metrics(resolved):
    """该 run 的日志档位里"控制台精选键"（`logging.console.metrics`）。"""
    logging = (resolved or {}).get('logging') or {}
    return [str(key) for key in ((logging.get('console') or {}).get('metrics') or [])]


def numeric_keys(rows):
    """出现过的数值键，按首次出现顺序（`iteration` 是横轴，不算指标）。"""
    seen = []
    for row in rows:
        for key, value in row.items():
            if key == 'iteration' or not _number(value):
                continue
            if key not in seen:
                seen.append(key)
    return seen


def keys_for(rows, *, console_metrics=(), groups=None, limit=None):
    """选要画的键。

    `groups` 为 None 或 ['auto']：用该 run 档位的控制台精选键（训练侧已经按任务分家，
    AMP 档位自动带 `Disc/*`）；老 run 没有这份清单时退化为"出现过的全部键"，此时用
    `limit` 截断，避免一页画出上百张图。
    否则按组过滤实际出现过的键，`all` 表示不过滤（显式选择不截断）。
    """
    present = numeric_keys(rows)
    if not groups or [str(g) for g in groups] == ['auto']:
        keys = [key for key in console_metrics if key in present]
        if keys:
            return keys
        return present[:limit] if limit else present
    allowed = {str(name) for name in groups}
    if metric_groups.ALL in allowed:
        return present
    return [key for key in present if metric_groups.group_of(key) in allowed]


def to_series(rows, keys, window=0):
    """{键: [[iteration, 值], ...]}；`window` 为正时只保留最后 window 个点。"""
    series = {key: [] for key in keys}
    for row in rows:
        iteration = row.get('iteration')
        for key in keys:
            value = row.get(key)
            if _number(value) and _number(iteration):
                series[key].append([iteration, float(value)])
    if window:
        for key, points in series.items():
            series[key] = points[-window:]
    return series


def latest(rows, keys):
    """每个键最近一次的数值。

    只认能画出来的点（横轴也有限），这样栏头显示的数字与曲线终点永远一致。
    """
    out = {}
    for key in keys:
        for row in reversed(rows):
            value = row.get(key)
            if _number(value) and _number(row.get('iteration')):
                out[key] = float(value)
                break
    return out


def summarize(rows):
    return {'lines': len(rows),
            'first_iteration': rows[0].get('iteration') if rows else None,
            'last_iteration': rows[-1].get('iteration') if rows else None}
