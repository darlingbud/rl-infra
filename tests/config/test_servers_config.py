"""服务器清单（configs/infrastructure/servers.yaml）的自洽性与"唯一数据源"回归。

清单是所有 SSH 工具的唯一数据源，所以这里既查它自身是否写错，也查脚本/源码里
是否又出现了写死的主机路径或端口 —— 后者正是这次重构要消除的问题。
"""
import tempfile
import unittest
from pathlib import Path

import yaml

from rl_infra.cli.download import server_choices
from rl_infra.infra.servers import aliases, load_servers, resolve_server, shell_lines

ROOT = Path(__file__).resolve().parents[2]
# 这些字符串一旦出现在脚本或源码里，就说明有人绕过了清单（文档不受此约束）。
FORBIDDEN = ('/home/xiaoyang/work', '/home/ubuntu/work', 'vm-48-', '16001', '16002', '16003')


class ServersConfigTests(unittest.TestCase):
    def test_inventory_is_self_consistent(self):
        servers = load_servers(ROOT)
        self.assertTrue(servers, '清单为空')
        for sid, entry in servers.items():
            with self.subTest(server=sid):
                for field in ('ssh', 'user', 'remote_root', 'remote_python'):
                    self.assertTrue(str(entry[field]).strip(), f'{sid} 缺 {field}')
                self.assertTrue(str(entry['remote_root']).startswith('/'), 'remote_root 应为绝对路径')
                self.assertNotIn('//', entry['runs_root'])
                self.assertEqual(entry['runs_root'], entry['remote_root'].rstrip('/') + '/runs')
        # 同一台机器不能被登记两次，端口也不能撞车（否则脚本会指向同一处）。
        self.assertEqual(len(servers), len({e['ssh'] for e in servers.values()}))
        ports = [e['tensorboard_port'] for e in servers.values() if e.get('tensorboard_port')]
        self.assertEqual(len(ports), len(set(ports)))

    def test_aliases_resolve_to_the_same_server(self):
        reference = resolve_server('3', ROOT)
        for alias in ('3', '03', 'server3', 'sever3'):
            with self.subTest(alias=alias):
                self.assertEqual(resolve_server(alias, ROOT)['ssh'], reference['ssh'])

    def test_unknown_server_lists_valid_names(self):
        with self.assertRaises(ValueError) as ctx:
            resolve_server('9', ROOT)
        self.assertIn('server1', str(ctx.exception), '报错里应列出可用写法')

    def test_duplicate_ssh_is_rejected(self):
        """复制一台已经存在的服务器到新 id，load_servers 必须拒绝（ssh 别名重复）。"""
        data = yaml.safe_load(
            (ROOT / 'configs/infrastructure/servers.yaml').read_text(encoding='utf-8'))
        entries = list(data['servers'].values())
        if len(entries) < 2:
            self.skipTest('清单只有一台服务器，重复检测无意义')
        data['servers']['99'] = dict(entries[0])  # 与第一台完全重复
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'configs/infrastructure').mkdir(parents=True)
            (root / 'configs/infrastructure/servers.yaml').write_text(
                yaml.safe_dump(data, allow_unicode=True), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_servers(root)

    def test_download_choices_come_from_config(self):
        expected = sorted({alias for entry in load_servers(ROOT).values()
                           for alias in aliases(entry)})
        self.assertEqual(server_choices(ROOT), expected)
        self.assertIn('server3', expected)

    def test_shell_lines_are_eval_ready(self):
        lines = shell_lines(resolve_server('2', ROOT))
        keys = set()
        for line in lines:
            self.assertIn('=', line)
            key, _, value = line.partition('=')
            self.assertRegex(key, r'^[a-z_]+$')
            self.assertTrue(value.strip(), f'{key} 为空会让 bash 侧变量失效')
            keys.add(key)
        self.assertLessEqual({'id', 'server', 'logdir', 'local_port', 'remote_python'}, keys)

    def test_scripts_do_not_hardcode_servers(self):
        """唯一数据源回归：脚本与源码里不应再出现写死的主机路径或转发端口。"""
        offenders = []
        for folder in ('scripts', 'rl_infra', 'tools'):
            for path in sorted((ROOT / folder).rglob('*')):
                if not path.is_file() or path.suffix not in ('.sh', '.py'):
                    continue
                text = path.read_text(encoding='utf-8', errors='ignore')
                for pattern in FORBIDDEN:
                    if pattern in text:
                        offenders.append(f'{path.relative_to(ROOT)}: {pattern}')
        self.assertEqual(offenders, [], '这些位置应改为读 configs/infrastructure/servers.yaml')


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
