import argparse
import json
from pathlib import Path
import time
import os
from urllib.request import Request, urlopen

from .app import create_server
from .preview.demo import make_clip
from .settings import Settings


def main():
    parser = argparse.ArgumentParser(description='Local complete-epoch preview prototype')
    commands = parser.add_subparsers(dest='command', required=True)
    serve = commands.add_parser('serve')
    serve.add_argument('--host', default='127.0.0.1')
    serve.add_argument('--port', type=int, default=8370)
    serve.add_argument('--data-dir', type=Path)
    serve.add_argument('--config', type=Path, help='Gateway JSON configuration; tokens are read from environment')
    worker = commands.add_parser('worker', help='Outbound node registration and heartbeat agent; training execution disabled')
    worker.add_argument('--gateway-url', required=True)
    worker.add_argument('--name', required=True)
    worker.add_argument('--state-dir', type=Path, required=True)
    worker.add_argument('--enrollment-token-env', default='TRAINING_CONSOLE_ENROLLMENT_TOKEN')
    worker.add_argument('--once', action='store_true')
    worker.add_argument('--executor-config', type=Path, help='Trusted local executor deployment settings')
    demo = commands.add_parser('demo', help='Publish synthetic complete epochs over the public clip API')
    demo.add_argument('--url', default='http://127.0.0.1:8370')
    demo.add_argument('--epoch', type=int, default=0)
    demo.add_argument('--steps', type=int, default=24)
    demo.add_argument('--count', type=int, default=1)
    demo.add_argument('--interval', type=float, default=3)
    demo.add_argument('--reset-at', type=int)
    demo.add_argument('--save', type=Path, help='Save the last exact JSON upload for import/retry')
    args = parser.parse_args()
    if args.command == 'worker':
        from .worker import run_agent
        from .executor import stop_all
        import signal
        def stop(signum,frame):raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,stop)
        try:
            run_agent(args.gateway_url, args.name, args.state_dir, os.environ.get(args.enrollment_token_env, ''), once=args.once,
                      executor_config=json.loads(args.executor_config.read_text()) if args.executor_config else None)
        except KeyboardInterrupt:
            pass
        finally:
            stop_all()
        return
    if args.command == 'serve':
        settings = Settings.load(args.config) if args.config else None
        host, port = (settings.host, settings.port) if settings else (args.host, args.port)
        server = create_server(port=port, host=host, directory=args.data_dir, settings=settings)
        args.host = host
        address = f'[{args.host}]' if ':' in args.host else args.host
        public = server.settings.public_url if server.settings.mode == 'gateway' else f'http://{address}:{server.server_port}'
        print(f'Training Console: {public}/', flush=True)
        print(f'Mode: {server.settings.mode} · registry and API job queue · training executor disabled', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return
    if args.count < 1 or args.interval < 0:
        parser.error('count must be positive and interval must be non-negative')
    with urlopen(args.url + '/api/local/session', timeout=10) as response:
        session = json.load(response)
    for index in range(args.count):
        epoch = args.epoch + index
        clip = make_clip(session['job_id'], session['attempt_id'], epoch=epoch, steps=args.steps, reset_at=args.reset_at)
        raw = json.dumps(clip, separators=(',', ':'), allow_nan=False).encode()
        url = f'{args.url}/api/integrations/v1/training-jobs/{session["job_id"]}/attempts/{session["attempt_id"]}/preview/clips/{epoch}'
        request = Request(url, data=raw, method='PUT', headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=10) as response:
            print(json.dumps(json.load(response)), flush=True)
        if args.save:
            args.save.write_bytes(raw)
        if index + 1 < args.count:
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
