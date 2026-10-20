"""网页工作台入口：一个页面挂多个功能模块（训练看板、轨迹浏览器…），方便继续扩展。

    ./scripts/webapp.sh serve                       # 打开 http://127.0.0.1:8360/
    ./scripts/webapp.sh serve --page motions        # 直接定位到轨迹页
    ./scripts/webapp.sh serve --port 8321          # 指定本地端口
    ./scripts/webapp.sh pages                       # 列出可用模块与当前放行的页面

加新功能见 `rl_infra/infrastructure/workbench/modules/__init__.py`。
"""
import argparse
import sys

from rl_infra.infrastructure.workbench import app as web_app

SUBCOMMANDS = ('serve', 'pages')


def build_parser():
    parser = argparse.ArgumentParser(prog='webapp', description=__doc__.splitlines()[0])
    parser.add_argument('--config', default=None, help='工作台配置（默认 configs/infrastructure/webapp.yaml）')
    subparsers = parser.add_subparsers(dest='command', required=True)

    serve = subparsers.add_parser('serve', help='启动工作台')
    serve.add_argument('--config', default=argparse.SUPPRESS, help='工作台配置路径')
    serve.add_argument('--host', default=None)
    serve.add_argument('--port', type=int, default=None)
    serve.add_argument('--page', default=None, help='打开哪个页面（slug，默认取配置 default_page）')
    serve.add_argument('--pages', default=None, help='逗号分隔的模块顺序（覆盖配置 pages）')
    serve.add_argument('--no-open', action='store_true', help='不要自动打开浏览器')
    serve.add_argument('--motions-player', default=None, help='轨迹渲染解释器（需带 MuJoCo）')
    serve.add_argument('--dashboard-config', default=None, help='训练看板配置（默认 dashboard.yaml）')
    serve.set_defaults(func=cmd_serve)

    pages = subparsers.add_parser('pages', help='列出可用模块与当前放行的页面')
    pages.add_argument('--config', default=argparse.SUPPRESS, help='工作台配置路径')
    pages.set_defaults(func=cmd_pages)
    return parser


def cmd_pages(args):
    config = web_app.load_config(path=args.config)
    slugs = web_app.module_slugs()
    enabled = config.get('pages') or slugs
    default = config.get('default_page') or (enabled[0] if enabled else None)
    print('配置: ' + config['path'] + ('' if config['exists'] else '（不存在，用默认值）'))
    for slug in slugs:
        mark = '启用' if slug in enabled else '关闭'
        try:
            title = web_app.load_module(slug).title
        except ValueError as exc:                  # 依赖缺失也要能列出来，便于排查
            title = f'（加载失败：{exc}）'
        print(f'  [{mark}] {slug:<10} {title}' + (' ← 默认打开' if slug == default else ''))
    return 0


def cmd_serve(args):
    config = web_app.load_config(path=args.config)
    if args.host:
        config['host'] = args.host
    if args.port:
        config['port'] = args.port
    if args.pages:
        config['pages'] = [slug.strip() for slug in args.pages.split(',') if slug.strip()]
    if args.page:
        if args.page not in (config.get('pages') or web_app.module_slugs()):
            raise SystemExit(f'页面未启用: {args.page}')
        config['default_page'] = args.page

    overrides = {}
    if args.motions_player:
        overrides['motions'] = {'player': args.motions_player}
    if args.dashboard_config:
        overrides.setdefault('training', {})['dashboard_config'] = args.dashboard_config

    try:
        modules = web_app.build_modules(None, config, overrides)
    except ValueError as exc:
        raise SystemExit(f'工作台配置有问题: {exc}')
    app = web_app.Application(modules, config)
    print(web_app.banner(config), flush=True)
    httpd = web_app.serve(app, host=config['host'], port=config['port'],
                          open_browser=not args.no_open and bool(config.get('open_browser', True)))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\n已停止')
    finally:
        httpd.server_close()
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # 允许省略 serve：./scripts/webapp.sh [--port 8360]
    if not argv or not any(value in SUBCOMMANDS for value in argv):
        argv = ['serve'] + argv
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    raise SystemExit(main())
