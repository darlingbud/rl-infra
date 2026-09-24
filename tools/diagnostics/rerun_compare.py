"""Show two existing remote Rerun receivers side by side, without changing training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socket
import subprocess
import time
from urllib.parse import urlencode
from urllib.request import ProxyHandler, build_opener
import webbrowser

from sim2real.infra.servers import load_servers


# Existing receiver ports: HTTP 19090, WebSocket 19877.
# ssh 目标与本机转发端口来自 configs/infrastructure/servers.yaml；未配置 rerun 端口的机器
# 不进候选，避免在这里凭空发明端口。
SERVERS = {sid: (entry['ssh'], entry['rerun_http'], entry['rerun_ws'])
           for sid, entry in load_servers().items()
           if entry.get('rerun_http') and entry.get('rerun_ws')}


def viewer_url(server):
    _, http, ws = SERVERS[server]
    return f'http://127.0.0.1:{http}/?'+urlencode({'url': f'ws://127.0.0.1:{ws}'})


def page(servers):
    panes = []
    for server in servers:
        url = escape(viewer_url(server), quote=True)
        panes.append(f'''<section><header>服务器 {server}
<span>独立时间轴 · 选择当前 recording 并点击实时播放</span>
<button onclick="document.getElementById('view{server}').src='{url}'">重连</button>
<a href="{url}" target="_blank" rel="noopener">单独打开</a></header>
<iframe id="view{server}" title="服务器 {server} Rerun" src="{url}"
allow="fullscreen; cross-origin-isolated" allowfullscreen></iframe></section>''')
    return ('''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rerun 双服务器监控</title><style>
*{box-sizing:border-box}body{margin:0;background:#11151b;color:#e7ecf3;font:14px system-ui}
main{display:grid;grid-template-columns:1fr 1fr;height:100vh;gap:4px}
section{display:flex;flex-direction:column;min-width:0;min-height:0}
header{display:flex;align-items:center;gap:12px;padding:10px;background:#202938;flex-wrap:wrap}
header span{font-size:12px;color:#b7c3d5;flex:1}a{color:#9ac8ff}
button{background:#354966;border:0;border-radius:4px;color:white;padding:5px 10px;cursor:pointer}
iframe{flex:1;width:100%;border:0;background:#15191f}
@media(max-width:850px){main{grid-template-columns:1fr;grid-template-rows:1fr 1fr}}
</style><main>'''+''.join(panes)+'</main></html>').encode('utf-8')


def healthy(server):
    host, http, ws = SERVERS[server]
    try:
        with build_opener(ProxyHandler({})).open(f'http://127.0.0.1:{http}/', timeout=2) as response:
            if response.status != 200 or b'rerun' not in response.read(65536).lower():
                return False
        with socket.create_connection(('127.0.0.1', ws), timeout=2):
            return True
    except OSError:
        return False


def connect(server):
    if healthy(server):
        print(f'Server {server}: reusing existing Rerun forwarding.', flush=True)
        return None
    host, http, ws = SERVERS[server]
    proc = subprocess.Popen(['ssh', '-N', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
        '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=15',
        '-o', 'ServerAliveCountMax=2', '-L', f'127.0.0.1:{http}:127.0.0.1:19090',
        '-L', f'127.0.0.1:{ws}:127.0.0.1:19877', host])
    for _ in range(20):
        if proc.poll() is not None or healthy(server):
            break
        time.sleep(.25)
    if not healthy(server):
        print(f'WARNING server {server}: unavailable. Check SSH/network and remote Rerun '
              '19090/19877; existing listeners were not stopped. Other pane remains usable.', flush=True)
    return proc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('servers', nargs=2, choices=SERVERS, metavar='SERVER')
    parser.add_argument('--no-open', action='store_true', help='Print URL without opening the browser')
    parser.add_argument('--no-tunnel', action='store_true', help='Use existing forwarding only')
    args = parser.parse_args(argv)
    if len(set(args.servers)) != 2:
        parser.error('Choose two different servers, e.g. 1 9')
    content = page(args.servers)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != '/':
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(content)
        def log_message(self, *args):
            pass
    processes = []
    try:
        if not args.no_tunnel:
            with ThreadPoolExecutor(max_workers=2) as pool:
                processes = list(pool.map(connect, args.servers))
        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as http:
            url = f'http://127.0.0.1:{http.server_port}/'
            print(f'Rerun comparison: {url}\nKeep this terminal open. Ctrl+C stops only this '
                  'page and tunnels created by this script; training is not stopped.', flush=True)
            if not args.no_open:
                webbrowser.open(url)
            http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for proc in processes:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == '__main__':
    main()
