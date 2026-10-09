import csv
import json

import numpy as np
import pytest

from rl_infra.collection.memory_recorder import MemoryRecorder, convert_raw


def test_no_csv_or_worker_during_capture_and_raw_roundtrip(tmp_path):
    r = MemoryRecorder(tmp_path/'record', {})
    assert not hasattr(r, 'worker')
    data = np.arange(6).reshape(2, 3).astype(float)
    r.write('control', dict(step=2**54+1, q=data, phase='pre', missing=None))
    data[:] = 999
    r.write('control', dict(step=2**54+2, q=data, phase='a much longer phase', missing=None))
    assert not list(r.directory.glob('*.csv'))
    assert not (r.directory/'raw').exists()
    r.close()
    raw = np.load(r.directory/'raw/control.npy', allow_pickle=False)
    assert raw['step'][0] == 2**54+1
    np.testing.assert_array_equal(raw['q'][0], np.arange(6).reshape(2, 3))
    with (r.directory/'control.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]['phase'] == 'a much longer phase'
    assert float(rows[0]['q_1_2']) == 5
    assert np.isnan(float(rows[0]['missing']))


def test_buffer_full_saves_committed_rows(tmp_path):
    r = MemoryRecorder(tmp_path/'record', {'memory_recording':{'table_capacity_rows':{'feedback':1}}})
    r.write('feedback', {'seq':0})
    with pytest.raises(RuntimeError, match='table full'):
        r.write('feedback', {'seq':1})
    r.close()
    result = json.loads((r.directory/'result.json').read_text())
    assert result['status'] == 'error' and result['memory_overflow'] == 1
    assert result['raw_saved'] and result['csv_saved']
    assert result['table_rows'] == {'feedback':1}


def test_byte_cap_and_partial_row_not_committed(tmp_path):
    r = MemoryRecorder(tmp_path/'tiny', {'memory_recording':{'max_bytes':1}})
    with pytest.raises(RuntimeError, match='byte limit'):
        r.write('control', {'q':np.zeros(12)})
    r.close()
    r = MemoryRecorder(tmp_path/'partial', {})
    r.write('control', {'step':0, 'q':np.zeros(2)})
    with pytest.raises(ValueError, match='schema'):
        r.write('control', {'step':1, 'q':np.zeros(3)})
    r.close()
    assert len(np.load(r.directory/'raw/control.npy')) == 1


def test_conversion_failure_keeps_raw_and_can_retry(tmp_path, monkeypatch):
    import rl_infra.collection.memory_recorder as module
    r = MemoryRecorder(tmp_path/'record', {})
    r.write('control', {'q':np.arange(12.)})
    with monkeypatch.context() as m:
        m.setattr(module, 'convert_raw', lambda _: (_ for _ in ()).throw(OSError('mock CSV error')))
        with pytest.raises(RuntimeError, match='finalization'):
            r.close()
    result = json.loads((r.directory/'result.json').read_text())
    assert result['raw_saved'] and not result['csv_saved']
    assert (r.directory/'raw/control.npy').exists()
    convert_raw(r.directory)
    assert (r.directory/'control.csv').exists()


def test_catchable_error_saves_and_preserves_original_exception(tmp_path):
    with pytest.raises(RuntimeError, match='simulation failure'):
        with MemoryRecorder(tmp_path/'record', {}) as r:
            r.write('control', {'step':0, 'valid':True})
            raise RuntimeError('simulation failure')
    result = json.loads((r.directory/'result.json').read_text())
    assert result['status'] == 'error' and result['raw_saved'] and result['csv_saved']


def test_partial_disk_failure_manifest_keeps_completed_tables(tmp_path, monkeypatch):
    r = MemoryRecorder(tmp_path/'record', {})
    r.write('control', {'step':0})
    r.write('feedback', {'seq':1})
    original = np.save
    def save(stream, *args, **kwargs):
        if str(stream.name).endswith('feedback.npy.partial'):
            raise OSError('mock raw disk full')
        return original(stream, *args, **kwargs)
    monkeypatch.setattr(np, 'save', save)
    with pytest.raises(RuntimeError, match='raw disk full'):
        r.close()
    manifest = json.loads((r.directory/'raw_manifest.json').read_text())
    assert list(manifest['tables']) == ['control']
    convert_raw(r.directory)
    assert (r.directory/'control.csv').exists()


def test_duplicate_flattened_columns_rejected_before_commit(tmp_path):
    r = MemoryRecorder(tmp_path/'record', {})
    with pytest.raises(ValueError, match='duplicate'):
        r.write('control', {'q':np.zeros(1), 'q_0':0.})
    r.close()
    assert not r.tables
