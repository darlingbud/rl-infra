"""轨迹浏览器的后端：列出 `assets/motions` 下全部轨迹，并按需用 MuJoCo 渲染预览。

只依赖标准库（渲染走子进程调用 `scripts/play_motion.sh`），因此任意 python3 都能起服务；
真正渲染用 `SIM2REAL_PYTHON`（默认为带 MuJoCo 的 m2kdr 环境）。

    python3 tools/motion_browser/server.py --port 8321
    # 浏览器打开 http://127.0.0.1:8321

接口：
    GET  /                     单页界面
    GET  /api/motions          轨迹清单（含分组、帧数、时长、循环模式、缓存状态）
    POST /api/render?name=<轨迹名>&cycles=<轮数>   入队渲染，返回作业状态
    GET  /api/jobs             全部作业状态（前端轮询用）
    GET  /media/<相对缓存路径>  预览 MP4（支持 Range，便于拖动进度条）
"""
import argparse
import json
import queue
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
MOTIONS = ROOT / 'assets' / 'motions'
CACHE = ROOT / 'outputs' / 'web_preview'
DEFAULT_PLAYER = Path.home() / 'miniconda3/envs/m2kdr/bin/python'
SAFE = re.compile(r'^[A-Za-z0-9_./-]+$')

JOBS = {}                 # 轨迹名 -> 作业状态
JOBS_LOCK = threading.Lock()
QUEUE = queue.Queue()


def scan_motions():
    """扫描轨迹包：顶层目录 + 一层子目录（dance/、step/）。返回按分组排序的列表。"""
    found = []
    if not MOTIONS.is_dir():
        return found
    for entry in sorted(MOTIONS.iterdir()):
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


def describe(group, name):
    """读 bundle 的 manifest 与 validation，给出前端需要的元数据。"""
    package = MOTIONS / name
    info = {'name': name, 'group': group, 'frames': None, 'fps': None, 'span_s': None,
            'loop': None, 'adapter': None, 'revision': None, 'motion_id': None,
            'validation': None, 'cached': None}
    try:
        manifest = json.loads((package / 'motion_manifest.json').read_text())
    except (OSError, ValueError) as exc:
        info['error'] = f'manifest 读取失败: {exc}'
        return info
    sampling = manifest.get('sampling', {})
    info.update(frames=sampling.get('frames'), fps=sampling.get('fps'), span_s=sampling.get('span_s'),
                loop=(manifest.get('loop') or {}).get('mode'), motion_id=manifest.get('motion_id'),
                revision=manifest.get('revision'),
                adapter=((manifest.get('provenance') or {}).get('parameters') or {}).get('adapter'))
    validation = package / 'validation.json'
    if validation.is_file():
        try:
            info['validation'] = json.loads(validation.read_text()).get('status')
        except ValueError:
            info['validation'] = 'unreadable'
    cached = cached_path(name)
    if cached is not None:
        info['cached'] = {'url': media_url(cached), 'bytes': cached.stat().st_size}
    return info


def cache_path(name, cycles):
    group = 'root' if '/' not in name else name.split('/', 1)[0]
    return CACHE / group / f'{name.split("/")[-1]}_c{cycles}.mp4'


def cached_path(name):
    """任意 cycles 的既有缓存都算命中（前端只关心"有没有现成的能播"）。"""
    group = 'root' if '/' not in name else name.split('/', 1)[0]
    folder = CACHE / group
    if not folder.is_dir():
        return None
    for candidate in sorted(folder.glob(f'{name.split("/")[-1]}_c*.mp4')):
        if candidate.stat().st_size > 0:
            return candidate
    return None


def media_url(path):
    return '/media/' + path.relative_to(CACHE).as_posix()


def render(name, cycles, speed, player):
    """调仓库既有的播放器渲染 MP4（MuJoCo 离线渲染，含 50 fps 原速）。"""
    target = cache_path(name, cycles)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix('.partial.mp4')
    partial.unlink(missing_ok=True)
    command = ['bash', str(ROOT / 'scripts' / 'play_motion.sh'), name,
               '--video', str(partial), '--cycles', str(cycles)]
    if speed != 1.0:
        command += ['--speed', str(speed)]
    env = dict(os.environ, SIM2REAL_PYTHON=str(player))
    result = subprocess.run(command, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=900)
    if result.returncode != 0 or not partial.is_file() or partial.stat().st_size == 0:
        partial.unlink(missing_ok=True)
        tail = (result.stderr or result.stdout or '').strip().splitlines()[-1:]
        raise RuntimeError(tail[0] if tail else f'播放器退出码 {result.returncode}')
    partial.replace(target)
    return target


def worker(player):
    while True:
        name, cycles, speed = QUEUE.get()
        with JOBS_LOCK:
            JOBS[name].update(state='running', started=time.time())
        try:
            path = render(name, cycles, speed, player)
            with JOBS_LOCK:
                JOBS[name].update(state='ready', url=media_url(path), bytes=path.stat().st_size,
                                  finished=time.time())
        except Exception as exc:                                    # noqa: BLE001 - 状态回报给页面
            with JOBS_LOCK:
                JOBS[name].update(state='failed', error=str(exc), finished=time.time())
        finally:
            QUEUE.task_done()


def job_of(name):
    with JOBS_LOCK:
        return dict(JOBS.get(name) or {'state': 'idle'})


class Handler(BaseHTTPRequestHandler):
    server_version = 'motion-browser/1.0'
    player = DEFAULT_PLAYER

    def log_message(self, fmt, *args):                              # 静默访问日志
        pass

    def _send(self, status, body, content_type, extra=None):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def _json(self, payload, status=200):
        self._send(status, json.dumps(payload, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path, query = parsed.path, urllib.parse.parse_qs(parsed.query)
        if path in ('/', '/index.html'):
            return self._send(200, (Path(__file__).parent / 'index.html').read_bytes(),
                              'text/html; charset=utf-8')
        if path == '/api/motions':
            motions = [describe(group, name) for group, name in scan_motions()]
            counts = {}
            for item in motions:
                counts[item['group']] = counts.get(item['group'], 0) + 1
            return self._json({'motions': motions, 'counts': counts, 'root': str(ROOT),
                               'cache': str(CACHE)})
        if path == '/api/jobs':
            with JOBS_LOCK:
                return self._json({'jobs': {name: dict(state) for name, state in JOBS.items()}})
        if path.startswith('/media/'):
            return self.serve_media(path[len('/media/'):])
        self._json({'error': 'not found'}, 404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        if parsed.path != '/api/render':
            return self._json({'error': 'not found'}, 404)
        name = (query.get('name') or [''])[0]
        if not SAFE.match(name) or not (MOTIONS / name / 'motion.npz').is_file():
            return self._json({'error': f'未知轨迹: {name}'}, 400)
        cycles = max(1, min(5, int((query.get('cycles') or ['2'])[0])))
        speed = float((query.get('speed') or ['1'])[0])
        existing = cached_path(name)
        with JOBS_LOCK:
            current = JOBS.get(name, {}).get('state')
            if existing is not None and current in (None, 'ready'):
                JOBS[name] = {'state': 'ready', 'url': media_url(existing), 'bytes': existing.stat().st_size}
                return self._json({'state': 'ready', 'url': media_url(existing), 'cached': True})
            if current in ('queued', 'running'):
                return self._json({'state': current, 'cached': False})
            JOBS[name] = {'state': 'queued', 'queued': time.time()}
        QUEUE.put((name, cycles, speed))
        return self._json({'state': 'queued', 'cached': False})

    def serve_media(self, relpath):
        target = (CACHE / relpath).resolve()
        if not str(target).startswith(str(CACHE.resolve())) or not target.is_file():
            return self._json({'error': 'not found'}, 404)
        size = target.stat().st_size
        start, end = 0, size - 1
        header = self.headers.get('Range')
        status = 200
        if header and header.startswith('bytes='):
            spec = header[len('bytes='):].split(',')[0]
            first, _, last = spec.partition('-')
            if first:
                start = int(first)
                end = int(last) if last else size - 1
            else:                                                   # bytes=-N 表示最后 N 字节
                start = max(0, size - int(last or 0))
            start, end = max(0, start), min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.end_headers()
                return
            status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(length))
        if status == 206:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        with target.open('rb') as stream:
            stream.seek(start)
            remaining = length
            while remaining > 0:
                chunk = stream.read(min(65536, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', type=int, default=8321)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--player', type=Path,
                        default=Path(os.environ.get('SIM2REAL_PYTHON', DEFAULT_PLAYER)),
                        help='渲染用的解释器（需带 MuJoCo，默认 m2kdr）')
    parser.add_argument('--clean', action='store_true', help='启动前清空预览缓存')
    args = parser.parse_args(argv)
    if not args.player.is_file():
        print(f'找不到渲染解释器: {args.player}（用 --player 指定）', file=sys.stderr)
        return 2
    if args.clean and CACHE.is_dir():
        shutil.rmtree(CACHE)
    Handler.player = args.player
    threading.Thread(target=worker, args=(args.player,), daemon=True).start()
    total = len(scan_motions())
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'轨迹浏览器: http://{args.host}:{args.port}  （{total} 条轨迹，缓存 {CACHE}）')
    print(f'渲染解释器: {args.player}')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n已停止')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
