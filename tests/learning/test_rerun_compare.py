import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from rl_infra.infra.servers import load_servers

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('rerun_compare',
    ROOT/'tools/diagnostics/rerun_compare.py')
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


class CompareTests(unittest.TestCase):
    def test_two_distinct_iframes(self):
        html = compare.page(['1', '3']).decode()
        self.assertEqual(html.count('<iframe '), 2)
        self.assertIn('服务器 1', html)
        self.assertIn('服务器 3', html)
        self.assertIn('grid-template-columns:1fr 1fr', html)

    def test_ports_and_ws_query(self):
        # 端口表来自 configs/infrastructure/servers.yaml，测试不再自带一份，
        # 换机器或改端口时不必同步改测试。
        entries = [e for e in load_servers(ROOT).values()
                   if e.get('rerun_http') and e.get('rerun_ws')]
        self.assertTrue(entries, '清单里至少要有一台配置了 rerun 端口的服务器')
        for entry in entries:
            url = urlparse(compare.viewer_url(entry['id']))
            self.assertEqual(url.port, entry['rerun_http'])
            self.assertEqual(parse_qs(url.query)['url'],
                             [f"ws://127.0.0.1:{entry['rerun_ws']}"])

    def test_reuse_does_not_spawn_or_stop_tunnel(self):
        with patch.object(compare,'healthy',return_value=True), patch.object(compare.subprocess,'Popen') as popen:
            self.assertIsNone(compare.connect('1'))
            popen.assert_not_called()

    def test_duplicate_server_rejected(self):
        with self.assertRaises(SystemExit):
            compare.main(['1','1','--no-open'])
