"""训练服务器清单的读取入口（configs/infrastructure/servers.yaml）。

主机名、账号、远端路径、转发端口的**唯一来源**：需要 SSH 的工具都从这里取，
不要在脚本里再写死。

Python 侧：

    from rl_infra.infrastructure.servers import load_servers, resolve_server
    entry = resolve_server('server3')      # 别名 -> 清单条目
    entry['ssh'], entry['runs_root'], entry['remote_python']

shell 侧走 scripts/servers.sh（同一个解析器，避免两套别名规则）：

    bash scripts/servers.sh --get 3 ssh
    eval "$(bash scripts/servers.sh --shell 3)"     # server=/local_port=/logdir=/remote_python=
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

CONFIG_RELATIVE = Path('configs/infrastructure/servers.yaml')
# 远端地址与密钥留在 ~/.ssh/config，本文件不复制；这些是在仓库内解析所必需的字段。
REQUIRED = ('ssh', 'user', 'remote_root', 'remote_python')
# 历史拼写：tensorboard.sh / download.py 都曾接受 sever<N>，保留兼容，避免旧命令失效。
LEGACY_PREFIX = 'sever'


def project_root(start=None):
    if start is not None:
        return Path(start).resolve()
    # 本文件位于 <root>/rl_infra/infrastructure/servers.py
    return Path(__file__).resolve().parents[2]


def config_file(root=None):
    return project_root(root) / CONFIG_RELATIVE


def load_servers(root=None):
    """读取清单并做自洽校验，返回 {id: entry}。

    entry 除原始字段外还带 id 与派生字段 runs_root（remote_root + '/runs'），
    后者是 download / latest_run / tensorboard 都要用的"远端 runs 目录"。
    """
    path = config_file(root)
    if not path.is_file():
        raise FileNotFoundError(f'缺少服务器清单: {path}')
    raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    defaults = dict(raw.get('defaults') or {})
    declared = raw.get('servers') or {}
    if not declared:
        raise ValueError(f'{path}: servers 段为空')
    servers = {}
    for key, value in declared.items():
        sid = str(key).strip()
        entry = {**defaults, **dict(value or {})}
        entry['id'] = sid
        missing = [name for name in REQUIRED if not str(entry.get(name) or '').strip()]
        if missing:
            raise ValueError(f'{path}: 服务器 {sid} 缺字段 {missing}')
        entry['remote_root'] = str(entry['remote_root']).rstrip('/')
        entry['runs_root'] = entry['remote_root'] + '/runs'
        servers[sid] = entry
    for field in ('ssh', 'tensorboard_port'):
        _check_unique(path, servers, field)
    return servers


def _check_unique(path, servers, field):
    seen = {}
    for sid, entry in servers.items():
        value = entry.get(field)
        if value in (None, ''):
            continue
        if value in seen:
            raise ValueError(
                f'{path}: 服务器 {seen[value]} 与 {sid} 的 {field} 重复（{value}）')
        seen[value] = sid


def aliases(entry):
    """一台服务器可接受的写法：id、补零、server<N>、sever<N>（历史拼写）、ssh 别名。"""
    sid = str(entry['id'])
    names = {sid, sid.zfill(2), f'server{sid}', f'{LEGACY_PREFIX}{sid}'}
    ssh = str(entry.get('ssh') or '').strip()
    if ssh:
        names.add(ssh)
    return {name for name in names if name}


def resolve_server(name, root=None):
    """把任意别名解析成清单条目；未知名字抛 ValueError 并列出可用写法。"""
    servers = load_servers(root)
    for entry in servers.values():
        if str(name) in aliases(entry):
            return entry
    valid = sorted({alias for entry in servers.values() for alias in aliases(entry)})
    raise ValueError(f'未知服务器 {name!r}；可用: {", ".join(valid)}')


def server_ids(root=None):
    """清单里的 id，按自然顺序（1, 2, 10）。"""
    return sorted(load_servers(root), key=lambda sid: (len(sid), sid))


def shell_lines(entry):
    """给 bash 的 KEY=VALUE，键名与既有脚本变量一致，可直接 eval。"""
    return [
        f'id={entry["id"]}',
        f'server={entry.get("ssh", "")}',
        f'user={entry["user"]}',
        f'remote_root={entry["remote_root"]}',
        f'runs_root={entry["runs_root"]}',
        f'logdir={entry["runs_root"]}',
        f'local_port={entry.get("tensorboard_port", "")}',
        f'remote_python={entry["remote_python"]}',
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='读取 configs/infrastructure/servers.yaml（唯一数据源）')
    parser.add_argument('--root', help='仓库根目录（默认按本文件位置推断）')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--ids', action='store_true', help='全部 id，空格分隔')
    group.add_argument('--usage', action='store_true', help='用法串，如 1|2|3')
    group.add_argument('--aliases', action='store_true', help='全部可接受的写法')
    group.add_argument('--resolve', metavar='NAME', help='别名 -> id')
    group.add_argument('--get', nargs=2, metavar=('NAME', 'FIELD'), help='取字段')
    group.add_argument('--shell', metavar='NAME', help='可 eval 的 KEY=VALUE')
    group.add_argument('--json', action='store_true', help='完整清单 JSON')
    args = parser.parse_args(argv)
    try:
        if args.ids:
            print(' '.join(server_ids(args.root)))
        elif args.usage:
            print('|'.join(server_ids(args.root)))
        elif args.aliases:
            print(' '.join(sorted({alias for entry in load_servers(args.root).values()
                                   for alias in aliases(entry)})))
        elif args.resolve:
            print(resolve_server(args.resolve, args.root)['id'])
        elif args.get:
            name, field = args.get
            entry = resolve_server(name, args.root)
            if field not in entry:
                raise ValueError(f'字段 {field!r} 不存在；可用: {sorted(entry)}')
            value = entry[field]
            print('' if value is None else value)
        elif args.shell:
            print('\n'.join(shell_lines(resolve_server(args.shell, args.root))))
        elif args.json:
            print(json.dumps(load_servers(args.root), ensure_ascii=False, indent=2))
    except (ValueError, FileNotFoundError) as exc:
        print(f'servers: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':  # pragma: no cover - CLI 入口
    raise SystemExit(main())
