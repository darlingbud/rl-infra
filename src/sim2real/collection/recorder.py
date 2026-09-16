"""Shared recording API: memory default; legacy async writer for diagnostics.

No simulator, transport, or policy imports: recording must not initialize a robot.
Each table has a fixed schema; schema drift fails loudly instead of losing data.
"""
import csv
import hashlib
import json
import math
import queue
import platform
from importlib import metadata as package_metadata
from pathlib import Path
import threading
import time

import numpy as np


def flatten(values):
    """Flatten arrays with deterministic numeric suffixes; preserve scalar names."""
    row = {}
    for name, value in values.items():
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        if value is None:
            row[name] = math.nan
        elif isinstance(value, (str, int, float, bool, np.generic)):
            row[name] = value.item() if isinstance(value, np.generic) else value
        else:
            array = np.asarray(value)
            for index in np.ndindex(array.shape):
                row[name + '_' + '_'.join(map(str, index))] = array[index].item()
    return row


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


class AsyncRecorder:
    """One fresh directory; bounded queue; overload fails rather than dropping silently."""

    def __init__(self, directory, metadata):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.lock = threading.RLock()
        self.tables = {}
        self.schemas = {}
        self.closed = False
        self.started = time.monotonic()
        self.write_seconds = 0.
        self.max_write_seconds = 0.
        self.queue = queue.Queue(maxsize=8192)
        self.queue_peak = self.queue_overflow = 0
        self.writer_error = None
        self.writer_discarded = 0
        self.benchmark_discarded = {}
        self.metadata = dict(metadata, schema_version='1.0',
                             recording_mode='bounded asynchronous queue; immutable snapshots; flush every 64 rows and on close',
                             queue_capacity=8192)
        installed = {'python':platform.python_version()}
        for package in ('numpy', 'torch', 'onnxruntime', 'isaacsim', 'isaaclab', 'unitree_sdk2py', 'mujoco'):
            try:
                installed[package] = package_metadata.version(package)
            except package_metadata.PackageNotFoundError:
                installed[package] = None
        self.metadata['installed_runtime_versions'] = installed
        self._json('metadata.json', self.metadata)
        self.worker = threading.Thread(target=self._worker, name='collection_csv_writer', daemon=True)
        self.worker.start()

    def _json(self, name, value):
        with (self.directory / name).open('w') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')

    def write(self, table, values):
        if not table.isidentifier():
            raise ValueError('Invalid table name')
        if self.metadata.get('benchmark_discard') and table != 'timing':
            # Explicit instrumentation-only baseline, never a valid collection.
            with self.lock:
                self.benchmark_discarded[table] = self.benchmark_discarded.get(table, 0)+1
            return
        started = time.monotonic()
        # Snapshot before returning to a mutable simulator/DDS/policy buffer.
        row = {}
        for key, value in values.items():
            if hasattr(value, 'detach'):
                value = value.detach().cpu().numpy()
            row[key] = value.copy() if isinstance(value, np.ndarray) else np.array(value, copy=True) if isinstance(value, (list, tuple)) else value
        schema = {key:np.shape(value) for key, value in row.items()}
        with self.lock:
            if self.closed:
                raise RuntimeError('Recorder is closed')
            if self.writer_error is not None:
                raise RuntimeError('CSV writer failed: '+self.writer_error)
            if table in self.schemas and schema != self.schemas[table]:
                raise ValueError(f'{table}: field schema changed')
            self.schemas[table] = schema
            try:
                self.queue.put_nowait((table, row))
            except queue.Full as exc:
                self.queue_overflow += 1
                raise RuntimeError('CSV queue full; stop acquisition, no silent drops') from exc
            self.queue_peak = max(self.queue_peak, self.queue.qsize())
            elapsed = time.monotonic() - started
            self.write_seconds += elapsed
            self.max_write_seconds = max(self.max_write_seconds, elapsed)

    def _worker(self):
        while True:
            item = self.queue.get()
            if item is None:
                break
            if self.writer_error is not None:
                self.writer_discarded += 1
                continue
            try:
                table, values = item
                row = flatten(values)
                if table not in self.tables:
                    stream = (self.directory/(table+'.csv')).open('x', newline='')
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                    self.tables[table] = [stream, writer, 0]
                entry = self.tables[table]
                entry[1].writerow(row)
                entry[2] += 1
                if entry[2] % 64 == 0:
                    entry[0].flush()
            except Exception as exc:
                self.writer_error = repr(exc)
                self.writer_discarded += 1

    def close(self, status='completed', **details):
        with self.lock:
            if self.closed:
                return
            self.closed = True
        self.queue.put(None)
        self.worker.join()
        with self.lock:
            for stream, _, _ in self.tables.values():
                stream.close()
            self._json('result.json', dict(
                status='error' if self.writer_error or self.queue_overflow else status, wall_seconds=time.monotonic()-self.started,
                table_rows={k: v[2] for k, v in self.tables.items()},
                write_seconds=self.write_seconds, max_write_seconds=self.max_write_seconds,
                queue_peak=self.queue_peak, queue_overflow=self.queue_overflow,
                benchmark_discarded=self.benchmark_discarded,
                writer_error=self.writer_error,
                queue_dropped_samples=self.queue_overflow+self.writer_discarded, **details))
        if self.writer_error:
            raise RuntimeError('CSV writer failed: '+self.writer_error)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        self.close('completed' if kind is None else 'interrupted' if kind is KeyboardInterrupt else 'error',
                   error=None if error is None else str(error))


# Retain the previous writer only for explicit diagnostic comparisons.
from sim2real.collection.memory_recorder import MemoryRecorder as Recorder
