"""Workbench integration checks without opening sockets, SSH or a robot."""
import json
from pathlib import Path

import pytest
import yaml

from rl_infra.cli.webapp import build_parser
from rl_infra.infrastructure.workbench import app
from rl_infra.infrastructure.workbench.modules.motions import MotionsModule
from rl_infra.infrastructure.workbench.modules.tensorboard import TensorBoardModule
from rl_infra.infrastructure.workbench.training.config import load_dashboard
from rl_infra.infrastructure.workbench.training.state import DashboardState

ROOT = Path(__file__).resolve().parents[2]


def test_current_shell_assets_and_module_pages():
    config = app.load_config(ROOT)
    config['pages'] = ['motions', 'tensorboard']
    application = app.Application(app.build_modules(ROOT, config), config)
    assert application.initial_page() == 'motions'
    assert not application.modules['tensorboard'].auto_start
    for path in ('/', '/module/motions.html', '/module/motions.css', '/module/motions.js',
                 '/module/tensorboard.html', '/static/design.css',
                 '/static/vendor/uplot/uPlot.iife.min.js', '/static/vendor/uplot/uPlot.min.css'):
        code, _, body = application.handle_get(path, {})
        assert code == 200 and body, path


def test_disabled_module_alias_returns_404():
    application = app.Application([], {})
    assert application.handle_get('/api/motions', {})[0] == 404
    assert application.handle_post('/api/render', {})[0] == 404


def test_static_cannot_escape_to_prefix_sibling(tmp_path, monkeypatch):
    static = tmp_path / 'static'
    static.mkdir()
    secret = tmp_path / 'static-secret'
    secret.mkdir()
    (secret / 'private.txt').write_text('not a public asset')
    monkeypatch.setattr(app, 'STATIC_DIR', static)
    application = app.Application([], {})
    assert application.handle_get('/static/../static-secret/private.txt', {})[0] == 404


def test_request_specific_media_handler():
    class Media:
        slug = 'motions'
        def media(self, handler, path):
            assert path == 'test.mp4'
            return handler
    application = app.Application([Media()], {})
    first, second = object(), object()
    assert application.handle_get('/media/test.mp4', {}, handler=first) is first
    assert application.handle_get('/media/test.mp4', {}, handler=second) is second


def test_cross_origin_post_is_rejected_before_module_action():
    class FakeApp:
        def handle_post(self, *_):
            pytest.fail('Cross-origin request reached an action')
    handler_type = app.make_handler(FakeApp())
    handler = object.__new__(handler_type)
    handler.path = '/api/tensorboard/start?server=3'
    handler.headers = {'Origin': 'http://other.example', 'Host': '127.0.0.1:8360'}
    result = []
    handler._send = lambda *args: result.append(args)
    handler._dispatch('POST')
    assert result[0][0] == 403


def test_dashboard_cache_is_root_relative(tmp_path):
    config_path = tmp_path / 'dashboard.yaml'
    config_path.write_text(yaml.safe_dump({'cache_dir': 'outputs/test-cache',
                          'views': [{'panes': [{'server': 'local', 'run': 'latest'}]}]}))
    config = load_dashboard(ROOT, config_path)
    assert config['cache_dir'] == str(ROOT / 'outputs/test-cache')


def test_local_training_metrics_are_incremental(tmp_path):
    run = tmp_path / 'runs/mimic/demo'
    run.mkdir(parents=True)
    (run / 'resolved_config.yaml').write_text(yaml.safe_dump({
        'logging': {'console': {'metrics': ['Tracking/test']}}}))
    metrics = run / 'metrics.jsonl'
    metrics.write_text(json.dumps({'iteration': 1, 'Tracking/test': .2}) + '\n')
    pane = {'server': {'id': 'local', 'ssh': None, 'runs_root': str(tmp_path / 'runs')},
            'run': 'latest', 'label': 'local'}
    config = {'cache_dir': str(tmp_path / 'cache'), 'refresh_seconds': 10,
              'window': 600, 'max_keys': 24, 'groups': ['auto'],
              'views': [{'title': 'test', 'mode': 'panes', 'panes': [pane]}]}
    state = DashboardState(config)
    assert not state.refresh()
    with metrics.open('a') as stream:
        stream.write(json.dumps({'iteration': 2, 'Tracking/test': .1}) + '\n')
    assert not state.refresh()
    result = state.payload()['views'][0]['panes'][0]
    assert result['iteration'] == 2
    assert result['charts'][0]['series'][0]['points'] == [[1, .2], [2, .1]]


def test_motion_scan_and_config_parser():
    motions = MotionsModule(ROOT)
    assert any(name == 'go2_stand_10s' for _, name in motions.scan())
    args = build_parser().parse_args(['serve', '--config', 'custom.yaml', '--no-open'])
    assert args.config == 'custom.yaml' and args.no_open
    assert TensorBoardModule(ROOT).auto_start is False


def test_render_rejects_path_traversal():
    motions = MotionsModule(ROOT)
    assert motions.api_post('/render', {'name': ['../../outside']})[0] == 400


def test_media_cannot_escape_cache_prefix_sibling(tmp_path):
    class Handler:
        headers = {}
        def send_response(self, code):
            self.code = code
        def send_header(self, *_):
            pass
        def end_headers(self):
            pass
    motions = MotionsModule(tmp_path)
    sibling = motions.cache_dir.parent / (motions.cache_dir.name + '-secret')
    sibling.mkdir(parents=True)
    (sibling / 'private.mp4').write_bytes(b'private')
    handler = Handler()
    motions.media(handler, '../' + sibling.name + '/private.mp4')
    assert handler.code == 404
