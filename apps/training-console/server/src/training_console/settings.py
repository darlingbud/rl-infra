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
    motion_assets_dir: str | None = None
    executor_enabled: bool = False
    callback_url: str | None = None
    callback_token: str = field(default='', repr=False)
    admin_token: str = field(default='', repr=False)
    integration_token: str = field(default='', repr=False)
    enrollment_token: str = field(default='', repr=False)

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text())
        raw['callback_token'] = os.environ.get(raw.pop('callback_token_env','TRAINING_CONSOLE_CALLBACK_TOKEN'),'')
        for name in ('admin', 'integration', 'enrollment'):
            raw[name + '_token'] = os.environ.get(raw.pop(name + '_token_env', f'TRAINING_CONSOLE_{name.upper()}_TOKEN'), '')
        result = cls(**raw)
        result.validate()
        return result

    def validate(self):
        if self.motion_assets_dir is not None and not Path(self.motion_assets_dir).is_absolute():
            raise ValueError('motion_assets_dir must be an absolute path')
        if type(self.executor_enabled) is not bool:
            raise ValueError('executor_enabled must be boolean')
        if self.callback_url:
            callback=urlsplit(self.callback_url)
            if callback.scheme not in ('http','https') or not callback.hostname or callback.username or callback.password or len(self.callback_token)<32 or self.callback_token in (self.admin_token,self.integration_token,self.enrollment_token):
                raise ValueError('Callback needs an explicit HTTP(S) destination and independent credential')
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
