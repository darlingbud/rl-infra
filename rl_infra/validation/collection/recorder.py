"""Public recording API backed by bounded in-memory buffers.

Recording does not initialize a simulator, transport, or policy.
"""
import hashlib
from pathlib import Path

from rl_infra.validation.collection.memory_recorder import MemoryRecorder as Recorder

__all__ = ['Recorder', 'sha256']


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()
