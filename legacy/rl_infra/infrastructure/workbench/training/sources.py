"""一个栏的数据源：本地目录或 SSH，按字节偏移增量拉取 `metrics.jsonl`。

设计要点：

- **每次刷新一次往返**：解析 run、取大小/时间戳、拉增量、取 resolved_config 合并成一条命令；
- **只追加**：`metrics.jsonl` 只会在尾部增长，所以本地记 offset，远端 `tail -c +offset+1`；
- **只吃完整行**：正在写的半行不落缓存，下次刷新会重新取到，不会丢也不会重复；
- **对不上就重拉**：远端被截断/重建（本地偏移大于远端大小或正文对不上）时整份重拉；
- **缓存可离线看**：jsonl 落在 cache_dir，重启后曲线还在，超出上限自动裁掉最旧的字节。
"""
import json
import shlex
import subprocess
import threading
from pathlib import Path

import yaml

# 远端/本地执行的一段 shell：输出 KEY=VALUE 头 + CONFIG / DATA 两个正文段。
# 用 cd 到 runs_root 后一切相对路径，避免拼接绝对路径出错。
REMOTE_SCRIPT = r'''
set -u
cd {runs_root} 2>/dev/null || {{ echo "ERROR=runs 目录不存在: {runs_root}"; exit 0; }}
run={run}
if [ "$run" = "latest" ]; then
  run=$(ls -1t */*/metrics.jsonl */*/resolved_config.yaml 2>/dev/null | head -1 | xargs -r dirname)
elif [ "${{run#*/}}" = "$run" ]; then
  # 只给了 run 名：在任意实验档目录下按名字找（改名后不再假设 runs/default）。
  # 保留"实验档/run"两段，后面的相对路径都以它为准。
  run=$(ls -1td */"$run" 2>/dev/null | head -1)
  run=${{run%/}}
fi
if [ -z "$run" ]; then echo "ERROR=没找到 run（{runs_root}/*/*/）"; exit 0; fi
echo "RUN=$run"
f="$run/metrics.jsonl"
size=0
mtime=0
if [ -f "$f" ]; then
  size=$(wc -c < "$f")
  mtime=$(stat -c %Y "$f")
fi
echo "SIZE=$size"
echo "MTIME=$mtime"
echo "NOW=$(date +%s)"
if [ -f "$run/training_result.json" ]; then echo "DONE=1"; else echo "DONE=0"; fi
echo "CONFIG_BEGIN"
cat "$run/resolved_config.yaml" 2>/dev/null
echo "CONFIG_END"
off={offset}
# 数据段带字节数：调用方按长度切，不靠结束标记，半行也能精确续传。
if [ "$off" -lt "$size" ]; then
  echo "DATA_BEGIN $((size - off))"
  tail -c +$((off+1)) "$f"
  echo
fi
'''

STALE_SECONDS = 300
MAX_CACHE_BYTES = 8 * 1024 * 1024


class SourceError(RuntimeError):
    """取数失败，消息直接面向使用者（含服务器与命令摘要）。"""


class Shell:
    """ssh / 本地 bash 执行器；测试可注入假实现。"""

    def __init__(self, timeout=25, attempts=2):
        self.timeout = timeout
        self.attempts = attempts

    def run(self, host, command, cwd=None):
        if host:
            argv = ['ssh', '-o', 'ConnectTimeout=10', '-o', 'BatchMode=yes', host, command]
        else:
            argv = ['bash', '-c', command]
        error = '未知错误'
        for _ in range(self.attempts):
            try:
                result = subprocess.run(argv, capture_output=True, text=True,
                                        timeout=self.timeout, cwd=str(cwd) if cwd else None)
            except subprocess.TimeoutExpired:
                error = f'执行超时（{self.timeout}s）'
                continue
            except FileNotFoundError as exc:
                raise SourceError(f'找不到可执行文件: {exc.filename}') from exc
            if result.returncode == 0:
                return result.stdout
            error = (result.stderr or result.stdout).strip() or f'退出码 {result.returncode}'
        raise SourceError(f'{host or "本机"}: {error}')


class RunSource:
    """一个栏（server + run）的数据源；`run='latest'` 时每次刷新重新解析最新 run。"""

    def __init__(self, pane, cache_dir, *, shell=None, runs_root=None):
        self.label = pane['label']
        entry = pane['server']
        self.server_id = str(entry['id'])
        self.host = entry.get('ssh') or None
        self.runs_root = str(runs_root or entry['runs_root'])
        self.requested_run = pane['run']
        self.groups = pane.get('groups')
        self._shell = shell or Shell()
        self._root = Path(cache_dir).expanduser() / self.server_id / (self.requested_run or 'latest')
        self._state_path = self._root / 'state.json'
        self.last = {}
        # 页面接口与后台线程都会触发刷新：加锁，否则两个并发刷新会各自从同一偏移拉一遍，
        # 把同一段行追加两次（曲线点数翻倍）。
        self._lock = threading.Lock()

    # ---- 缓存状态：远端 run 名 + 已消费字节 ----
    def _state(self):
        try:
            return json.loads(self._state_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            return {'run': None, 'offset': 0}

    def _write_state(self, run, offset):
        self._root.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(json.dumps({'run': run, 'offset': int(offset)}),
                                    encoding='utf-8')

    @property
    def cache_file(self):
        return self._root / 'metrics.jsonl'

    def cached_text(self):
        try:
            return self.cache_file.read_text(encoding='utf-8', errors='replace')
        except OSError:
            return ''

    # ---- 取数 ----
    def refresh(self):
        """拉一次增量并返回本次状态 dict（供页面/终端渲染）；同一数据源串行刷新。"""
        with self._lock:
            return self._refresh_locked()

    def _refresh_locked(self):
        state = self._state()
        # `latest` 必须在每次刷新时都交给远端重新解析。缓存里的 state.run 只用于
        # 判断是否换了任务、决定能否沿用 offset；若直接拿它发请求，看板会永久钉在
        # 第一次解析出的旧 run 上。
        run = (self.requested_run if self.requested_run == 'latest'
               else state.get('run') or self.requested_run)
        offset = int(state.get('offset') or 0)
        payload = self._fetch(run, offset)
        reset = bool(payload['reset'])
        if payload.get('run') and payload['run'] != (state.get('run') or self.requested_run):
            # latest 解析到了另一个 run：旧数据不能混进来。
            reset = True
        if reset and offset:
            # 远端文件变小或换了 run：清空缓存整份重拉，否则新旧内容会拼在一起。
            offset = 0
            self._truncate_cache()
            payload = self._fetch(payload.get('run') or run, 0)
        chunk = payload.get('data') or ''
        if chunk:
            head = chunk[:chunk.rfind('\n') + 1] if '\n' in chunk else ''
            if head:
                self._root.mkdir(parents=True, exist_ok=True)
                with self.cache_file.open('a', encoding='utf-8') as stream:
                    stream.write(head)
                offset += len(head.encode('utf-8'))
                self._trim_cache()
        resolved = payload.get('run') or (run if run != 'latest' else None)
        if resolved:
            self._write_state(resolved, offset)
            if payload.get('resolved'):
                (self._root / 'resolved_config.yaml').write_text(payload['resolved'],
                                                                 encoding='utf-8')
        self.last = {'label': self.label, 'server': self.server_id, 'run': resolved or run,
                     'requested_run': self.requested_run, 'status': self._status(payload),
                     'error': payload.get('error'), 'groups': self.groups}
        return self.last

    def _truncate_cache(self):
        self.cache_file.unlink(missing_ok=True)

    def _fetch(self, run, offset):
        command = REMOTE_SCRIPT.format(runs_root=shlex.quote(self.runs_root),
                                       run=shlex.quote(run or 'latest'), offset=int(offset))
        text = self._shell.run(self.host, command)
        return _parse_payload(text, expected_offset=int(offset))

    def _status(self, payload):
        if payload.get('error'):
            return 'error'
        if payload.get('done'):
            return 'done'
        age = max(0, int(payload.get('now') or 0) - int(payload.get('mtime') or 0))
        if payload.get('mtime') and age <= STALE_SECONDS:
            return 'running'
        return 'stale'

    def _trim_cache(self):
        try:
            size = self.cache_file.stat().st_size
        except OSError:
            return
        if size <= MAX_CACHE_BYTES:
            return
        data = self.cache_file.read_bytes()[-MAX_CACHE_BYTES:]
        data = data[data.find(b'\n') + 1:]
        self.cache_file.write_bytes(data)

    def resolved_config(self):
        try:
            return yaml.safe_load((self._root / 'resolved_config.yaml').read_text(encoding='utf-8')) or {}
        except (OSError, yaml.YAMLError):
            return {}


LIST_SCRIPT = r'''
set -u
cd {runs_root} 2>/dev/null || {{ echo "ERROR=runs 目录不存在: {runs_root}"; exit 0; }}
ls -1t */*/resolved_config.yaml */*/metrics.jsonl 2>/dev/null | head -{limit} | while read -r path; do
  printf '%s\t%s\n' "$(stat -c %Y "$path" 2>/dev/null || echo 0)" "$(dirname "$path")"
done
'''


def list_runs(entry, limit=10, shell=None, runs_root=None):
    """列出一台服务器最近的 run：自动识别实验档目录（不再假设 runs/default）。

    返回 [{server, run, experiment, name, mtime}]，按时间倒序。
    """
    shell = shell or Shell()
    root = str(runs_root or entry['runs_root'])
    text = shell.run(entry.get('ssh') or None,
                     LIST_SCRIPT.format(runs_root=shlex.quote(root), limit=int(limit)))
    found, seen = [], set()
    for line in text.splitlines():
        mtime, _, path = line.partition('\t')
        path = path.strip().strip('/')
        if not path or path in seen:
            continue
        seen.add(path)
        parts = path.split('/')
        found.append({'server': str(entry['id']), 'run': path,
                      'experiment': parts[0] if len(parts) > 1 else '',
                      'name': parts[-1], 'mtime': int(mtime or 0)})
    return sorted(found, key=lambda item: item['mtime'], reverse=True)


def _parse_payload(text, *, expected_offset):
    """解析 shell 输出：KEY=VALUE 头 + CONFIG / DATA 两个正文段。"""
    payload = {'run': None, 'size': 0, 'mtime': 0, 'now': 0, 'done': False,
               'resolved': None, 'data': None, 'error': None, 'reset': False}
    for line in text.splitlines():
        if line.startswith(('RUN=', 'SIZE=', 'MTIME=', 'NOW=', 'DONE=', 'ERROR=')):
            key, _, value = line.partition('=')
            key = key.lower()
            if key == 'run':
                payload['run'] = value.strip() or None
            elif key == 'error':
                payload['error'] = value.strip()
            elif key == 'done':
                payload['done'] = value.strip() == '1'
            else:
                payload[key] = int(value or 0)
            continue
        if line.strip() in ('CONFIG_BEGIN', 'DATA_BEGIN'):
            break
    payload['resolved'] = _between(text, 'CONFIG_BEGIN', 'CONFIG_END') or None
    payload['data'] = _counted(text, 'DATA_BEGIN ')
    if payload['size'] and expected_offset > payload['size']:
        payload['reset'] = True
    return payload


def _counted(text, marker):
    """取 `MARKER <字节数>\\n` 之后恰好这么多字节；用于数据段（避免靠结束标记猜边界）。"""
    head = text.find(marker)
    if head < 0:
        return None
    line_end = text.find('\n', head)
    if line_end < 0:
        return None
    try:
        size = int(text[head + len(marker):line_end].strip())
    except ValueError:
        return None
    start = line_end + 1
    return text[start:start + size]


def _between(text, start, end):
    head = text.find(start)
    if head < 0:
        return None
    head = text.find('\n', head)
    tail = text.find('\n' + end, head if head >= 0 else 0)
    if head < 0 or tail < 0:
        return None
    return text[head + 1:tail + 1]
