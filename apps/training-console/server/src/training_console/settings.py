"""Deployment settings. Secrets are read from the environment, never serialized."""
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from urllib.parse import urlsplit


@dataclass
class Settings:
    mode: str = 'local'
    host: str = '127.0.0.1'
    port: int = 8370
    public_url: str = 'http://127.0.0.1:8370'
    allowed_hosts: list = field(default_factory=lambda: ['127.0.0.1', 'localhost', '::1'])
    gateway_name: str = '常驻网关'
    source_id: str = 'trajectory-board'
    heartbeat_timeout_s: int = 30
    converter_python: str = 'python3'
    allowed_asset_hosts: list = field(default_factory=list)
    repository_root: str | None = None
    admin_token: str = field(default='', repr=False)
    integration_token: str = field(default='', repr=False)
    enrollment_token: str = field(default='', repr=False)

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text())
        for name in ('admin', 'integration', 'enrollment'):
            raw[name + '_token'] = os.environ.get(raw.pop(name + '_token_env', f'TRAINING_CONSOLE_{name.upper()}_TOKEN'), '')
        result = cls(**raw)
        result.validate()
        return result

    def validate(self):
        if self.mode not in ('local', 'gateway'):
            raise ValueError('mode must be local or gateway')
        if not 0 <= self.port <= 65535 or not 10 <= self.heartbeat_timeout_s <= 3600:
            raise ValueError('Invalid port or heartbeat timeout')
        url = urlsplit(self.public_url)
        if url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password or url.query or url.fragment or url.path not in ('', '/'):
            raise ValueError('public_url must be an HTTP(S) origin without credentials')
        if self.mode == 'gateway':
            secrets = [self.admin_token, self.integration_token, self.enrollment_token]
            if any(len(token) < 32 for token in secrets) or len(set(secrets)) != 3:
                raise ValueError('Gateway needs three distinct environment tokens of at least 32 characters')
            if not self.allowed_hosts or '*' in self.allowed_hosts:
                raise ValueError('Gateway needs explicit allowed_hosts')
