import csv
import json
import threading
import queue

import numpy as np
import pytest

from sim2real.collection.recorder import Recorder, AsyncRecorder, flatten


def test_flatten_units_and_missing():
    row = flatten({'q': np.array([1., 2.]), 'foot': np.arange(6).reshape(2, 3), 'missing': None})
    assert row['q_1'] == 2
    assert row['foot_1_2'] == 5
    assert np.isnan(row['missing'])


def test_roundtrip_and_interrupt(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        with Recorder(tmp_path/'record', {'backend': 'test'}) as recorder:
            recorder.write('control', {'step': 0, 'obs': [1.25, -2.], 'unknown': None})
            raise KeyboardInterrupt()
    with (tmp_path/'record/control.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert float(rows[0]['obs_1']) == -2
    assert np.isnan(float(rows[0]['unknown']))
    result = json.loads((tmp_path/'record/result.json').read_text())
    assert result['status'] == 'interrupted'
    assert result['table_rows'] == {'control': 1}
    with pytest.raises(FileExistsError):
        Recorder(tmp_path/'record', {})


def test_schema_drift_and_closed(tmp_path):
    recorder = Recorder(tmp_path/'record', {})
    recorder.write('feedback', {'seq': 0})
    with pytest.raises(ValueError, match='schema'):
        recorder.write('feedback', {'seq': 1, 'new': 3})
    recorder.close()
    with pytest.raises(RuntimeError):
        recorder.write('feedback', {'seq': 2})


def test_native_threads_no_silent_loss(tmp_path):
    with Recorder(tmp_path/'record', {}) as recorder:
        def worker():
            for i in range(50):
                recorder.write('feedback', {'seq': i})
        threads = [threading.Thread(target=worker) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    result = json.loads((tmp_path/'record/result.json').read_text())
    assert result['table_rows']['feedback'] == 150


def test_async_snapshot_is_immutable(tmp_path):
    with Recorder(tmp_path/'record', {}) as recorder:
        value = np.array([1., 2.])
        recorder.write('control', {'q':value})
        value[:] = 999
    with (tmp_path/'record/control.csv').open() as stream:
        row = next(csv.DictReader(stream))
    assert float(row['q_0']) == 1.


def test_queue_overload_is_explicit(tmp_path, monkeypatch):
    Recorder = AsyncRecorder
    release = threading.Event()
    worker = Recorder._worker
    def delayed(self):
        release.wait()
        worker(self)
    monkeypatch.setattr(Recorder, '_worker', delayed)
    recorder = Recorder(tmp_path/'record', {})
    recorder.queue = queue.Queue(maxsize=1)
    try:
        recorder.write('feedback', {'seq':0})
        with pytest.raises(RuntimeError, match='queue full'):
            recorder.write('feedback', {'seq':1})
    finally:
        release.set()
        recorder.close()
    result = json.loads((tmp_path/'record/result.json').read_text())
    assert result['status'] == 'error'
    assert result['queue_dropped_samples'] == 1
    assert result['table_rows']['feedback'] == 1


def test_background_write_failure_is_reported(tmp_path, monkeypatch):
    Recorder = AsyncRecorder
    import sim2real.collection.recorder as module
    def fail(values):
        raise OSError('mock disk failure')
    monkeypatch.setattr(module, 'flatten', fail)
    recorder = Recorder(tmp_path/'record', {})
    recorder.write('feedback', {'seq':0})
    with pytest.raises(RuntimeError, match='CSV writer failed'):
        recorder.close()
    result = json.loads((tmp_path/'record/result.json').read_text())
    assert result['status'] == 'error'
    assert 'mock disk failure' in result['writer_error']
    assert result['queue_dropped_samples'] == 1
