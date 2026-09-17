import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

spec = importlib.util.spec_from_file_location('rerun_compare',
    Path(__file__).resolve().parents[2]/'tools/diagnostics/rerun_compare.py')
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


class CompareTests(unittest.TestCase):
    def test_two_distinct_iframes(self):
        html = compare.page(['1', '9']).decode()
        self.assertEqual(html.count('<iframe '), 2)
        self.assertIn('服务器 1', html)
        self.assertIn('服务器 9', html)
        self.assertIn('grid-template-columns:1fr 1fr', html)

    def test_ports_and_ws_query(self):
        for server, http, ws in [('1',30090,30877),('9',29090,29877),('15',35090,35877)]:
            url = urlparse(compare.viewer_url(server))
            self.assertEqual(url.port,http)
            self.assertEqual(parse_qs(url.query)['url'],[f'ws://127.0.0.1:{ws}'])

    def test_reuse_does_not_spawn_or_stop_tunnel(self):
        with patch.object(compare,'healthy',return_value=True), patch.object(compare.subprocess,'Popen') as popen:
            self.assertIsNone(compare.connect('1'))
            popen.assert_not_called()

    def test_duplicate_server_rejected(self):
        with self.assertRaises(SystemExit):
            compare.main(['9','9','--no-open'])
