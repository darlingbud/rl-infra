"""Bounded numeric memory buffers; raw persistence precedes deferred CSV export."""
import csv
import json
import math
import os
from pathlib import Path
import platform
import signal
from importlib import metadata as package_metadata
import threading
import time

import numpy as np


def termination_interrupt(signum, frame):
    """Let the existing try/finally safety path handle a normal SIGTERM."""
    raise KeyboardInterrupt('SIGTERM requested controlled shutdown')


def save_json(path, value):
    temporary = path.with_suffix(path.suffix+'.partial')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def convert_raw(directory):
    """Retryable conversion of saved arrays; never requires a simulator or robot."""
    directory = Path(directory)
    manifest = json.loads((directory/'raw_manifest.json').read_text())
    for name, info in manifest['tables'].items():
        if not name.isidentifier() or info['file'] != name+'.npy':
            raise ValueError('Invalid raw table path')
        array = np.load(directory/'raw'/info['file'], mmap_mode='r', allow_pickle=False)
        if len(array) != info['rows']:
            raise ValueError('Raw row count mismatch')
        columns = []
        for field in array.dtype.names:
            shape = array.dtype[field].shape
            for index in np.ndindex(shape):
                label = field + ''.join('_'+str(i) for i in index)
                columns.append((label, field, index))
        temporary = directory/(name+'.csv.partial')
        # A failed previous conversion may leave this one recoverable temporary.
        with temporary.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow([label for label, _, _ in columns])
            for row in array:
                output = []
                for _, field, index in columns:
                    value = row[field][index] if index else row[field]
                    if field in info['strings']:
                        value = info['strings'][field][int(value)]
                    output.append(value)
                writer.writerow(output)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(directory/(name+'.csv'))


class MemoryRecorder:
    """One fixed-size structured array per stream, allocated on its first sample.

    No CSV conversion, queue or writer thread runs during acquisition. Producers
    must be stopped before close(); rejected/partial rows are never committed.
    """
    def __init__(self, directory, metadata):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.lock = threading.RLock()
        self.tables = {}
        self.closed = False
        self.started = time.monotonic()
        self.write_seconds = self.max_write_seconds = 0.
        self.allocated_bytes = self.memory_overflow = 0
        self.recording_error = None
        self.benchmark_discarded = {}
        self.duration = float(metadata.get('requested_duration_s', 60.))
        self.dt = float(metadata.get('control_dt', .02))
        options = metadata.get('memory_recording', metadata.get('resolved_config', {}).get('collection', {}).get('memory_recording', {}))
        self.max_bytes = int(options.get('max_bytes', 512*1024*1024))
        self.row_limits = options.get('table_capacity_rows', {})
        if not math.isfinite(self.duration) or self.duration <= 0 or not math.isfinite(self.dt) or self.dt <= 0 or self.max_bytes <= 0:
            raise ValueError('Invalid memory recording limits')
        self.metadata = dict(metadata, schema_version='1.0', recording_mode='bounded memory arrays; raw save then CSV on close',
                             memory_max_bytes=self.max_bytes, queue_capacity=0,
                             allocation='fixed per-table arrays on first sample; no growth',
                             crash_limit='Unsaved RAM is lost on SIGKILL, native crash or power loss')
        installed = {'python':platform.python_version()}
        for package in ('numpy', 'torch', 'onnxruntime', 'isaacsim', 'isaaclab', 'unitree_sdk2py', 'mujoco'):
            try:
                installed[package] = package_metadata.version(package)
            except package_metadata.PackageNotFoundError:
                installed[package] = None
        self.metadata['installed_runtime_versions'] = installed
        save_json(self.directory/'metadata.json', self.metadata)

    def _capacity(self, table):
        if table in self.row_limits:
            capacity = int(self.row_limits[table])
        else:
            # Native streams: room for 1000 Hz plus 25% margin and 60s setup.
            # Control streams: room for requested policy steps plus 25% margin.
            native = table in ('feedback', 'commands', 'imu_site_state')
            rate = 1000. if native else 1./self.dt
            seconds = self.duration + (60. if native else 3.)
            capacity = math.ceil(seconds*rate*1.25)+256
        if capacity <= 0:
            raise ValueError('Invalid table capacity')
        return capacity

    def _allocate(self, values, table):
        fields, strings, shapes = [], {}, {}
        for key, value in values.items():
            if hasattr(value, 'detach'):
                value = value.detach().cpu().numpy()
            if not key.isidentifier():
                raise ValueError('Invalid field name')
            if isinstance(value, str):
                fields.append((key, np.int32))
                strings[key] = {}
                shapes[key] = ()
            else:
                array = np.asarray(np.nan if value is None else value)
                if array.dtype.kind not in 'biuf':
                    raise ValueError('Only numeric arrays and scalar strings are supported')
                # Uniform float64 avoids silent precision loss if later samples
                # use a wider floating dtype. Integer counters stay exact int64.
                dtype = np.float64 if array.dtype.kind == 'f' else np.bool_ if array.dtype.kind == 'b' else np.int64
                fields.append((key, dtype, array.shape))
                shapes[key] = array.shape
        dtype = np.dtype(fields)
        columns = [key + ''.join('_'+str(i) for i in index)
                   for key, shape in shapes.items() for index in np.ndindex(shape)]
        if len(columns) != len(set(columns)):
            raise ValueError('Flattened column schema has duplicate names')
        capacity = self._capacity(table)
        size = dtype.itemsize*capacity
        if self.allocated_bytes+size > self.max_bytes:
            self.memory_overflow += 1
            raise RuntimeError('Memory recording byte limit exceeded; stop acquisition')
        array = np.empty(capacity, dtype=dtype)
        # Touch allocated pages before admitting rows rather than progressively
        # faulting them in during the full trajectory.
        array.view(np.uint8).fill(0)
        self.allocated_bytes += size
        return dict(array=array, rows=0, shapes=shapes, strings=strings)

    def write(self, table, values):
        if not table.isidentifier():
            raise ValueError('Invalid table name')
        started = time.monotonic()
        with self.lock:
            if self.closed:
                raise RuntimeError('Recorder is closed')
            if self.recording_error:
                raise RuntimeError(self.recording_error)
            if self.metadata.get('benchmark_discard') and table != 'timing':
                self.benchmark_discarded[table] = self.benchmark_discarded.get(table, 0)+1
                return
            try:
                if table not in self.tables:
                    self.tables[table] = self._allocate(values, table)
                entry = self.tables[table]
                if values.keys() != entry['shapes'].keys():
                    raise ValueError('Field schema changed')
                index = entry['rows']
                if index == len(entry['array']):
                    self.memory_overflow += 1
                    raise RuntimeError('Memory recording table full; stop acquisition')
                row = entry['array'][index]
                for key, value in values.items():
                    if hasattr(value, 'detach'):
                        value = value.detach().cpu().numpy()
                    if key in entry['strings']:
                        if not isinstance(value, str):
                            raise ValueError('String schema changed')
                        codes = entry['strings'][key]
                        if value not in codes:
                            if len(codes) >= 256 or len(value) > 4096:
                                raise ValueError('String dictionary capacity exceeded')
                            codes[value] = len(codes)
                        row[key] = codes[value]
                    else:
                        value = np.nan if value is None else value
                        if np.shape(value) != entry['shapes'][key]:
                            raise ValueError('Array schema changed')
                        dtype = np.asarray(value).dtype
                        target = entry['array'].dtype[key].base
                        if dtype.kind not in 'biuf' or not np.can_cast(dtype, target, casting='safe'):
                            raise ValueError('Numeric schema changed')
                        row[key] = value
                entry['rows'] += 1
                if table == 'timing' and index == 63:
                    print('[collection] 64 control samples buffered', flush=True)
            except Exception as exc:
                self.recording_error = str(exc)
                raise
            finally:
                elapsed = time.monotonic()-started
                self.write_seconds += elapsed
                self.max_write_seconds = max(self.max_write_seconds, elapsed)

    def _save_raw(self):
        raw = self.directory/'raw'
        raw.mkdir(exist_ok=True)
        manifest = {'format':'numpy structured arrays, no pickle, string dictionary indices', 'tables':{}}
        for name, entry in self.tables.items():
            path = raw/(name+'.npy')
            temporary = raw/(name+'.npy.partial')
            with temporary.open('xb') as stream:
                np.save(stream, entry['array'][:entry['rows']], allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
            manifest['tables'][name] = dict(file=path.name, rows=entry['rows'],
                capacity_rows=len(entry['array']), strings={key:list(codes) for key, codes in entry['strings'].items()})
            # Each completed table is recoverable even if a later save fails.
            save_json(self.directory/'raw_manifest.json', manifest)
        if not self.tables:
            save_json(self.directory/'raw_manifest.json', manifest)

    def close(self, status='completed', **details):
        with self.lock:
            if self.closed:
                return
            self.closed = True
        acquisition_seconds = time.monotonic()-self.started
        error = None
        raw_saved = csv_saved = False
        started = time.monotonic()
        try:
            self._save_raw()
            raw_saved = True
            convert_raw(self.directory)
            csv_saved = True
        except BaseException as exc:
            error = repr(exc)
        save_json(self.directory/'result.json', dict(
            **details, status='error' if error or self.recording_error else status,
            wall_seconds=time.monotonic()-self.started, acquisition_wall_seconds=acquisition_seconds,
            finalize_seconds=time.monotonic()-started,
            table_rows={name:entry['rows'] for name, entry in self.tables.items()},
            write_seconds=self.write_seconds, max_write_seconds=self.max_write_seconds,
            allocated_bytes=self.allocated_bytes, memory_overflow=self.memory_overflow,
            recording_error=self.recording_error, raw_saved=raw_saved, csv_saved=csv_saved,
            queue_peak=0, queue_overflow=0, queue_dropped_samples=0,
            benchmark_discarded=self.benchmark_discarded, writer_error=error))
        if error:
            raise RuntimeError('Recording finalization failed; inspect raw_manifest.json: '+error)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        self.close('completed' if kind is None else 'interrupted' if kind is KeyboardInterrupt else 'error',
                   error=None if error is None else str(error))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Convert saved raw arrays to CSV without robot access')
    parser.add_argument('directory', type=Path)
    convert_raw(parser.parse_args().directory)
