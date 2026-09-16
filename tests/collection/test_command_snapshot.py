"""Exercise the actual nested simulation send/publish functions without DDS."""
import ast
import inspect
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sim2real.cli import collect_sdk


@pytest.mark.parametrize('blocked_phase', ['crc', 'write'])
def test_target_update_does_not_wait_for_transport(blocked_phase):
    tree = ast.parse(inspect.getsource(collect_sdk.run))
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                 and node.name in ('send', 'publish')]
    entered, release, updated, stop = (threading.Event() for _ in range(4))
    sent, records, faults = [], [], []
    command = NS(motor_cmd=[NS() for _ in range(12)])

    def block():
        entered.set()
        assert release.wait(3)

    def crc(value):
        if blocked_phase == 'crc':
            block()
        return 123

    def write(value):
        if blocked_phase == 'write':
            block()
        sent.append(tuple(m.q for m in value.motor_cmd))
        stop.set()

    scope = dict(np=np, time=time, command_lock=threading.Lock(), pending_command=[None],
                 to_sdk=np.arange(11, -1, -1), from_sdk=np.arange(11, -1, -1),
                 c={'kp': 20., 'kd': .5}, command=command, stop=stop, faults=faults, publish_seq=[0],
                 state=lambda: {'feedback_seq': 7}, crc=NS(Crc=crc), publisher=NS(Write=write),
                 recorder=NS(write=lambda table, row: records.append(row)))
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<actual nested functions>', 'exec'), scope)
    initial = np.arange(12, dtype=float)
    scope['send'](initial, 10)
    initial[:] = 999  # The submitted snapshot must not alias the caller.
    publisher = threading.Thread(target=scope['publish'])
    updater = threading.Thread(target=lambda: (scope['send'](np.arange(12.)+100, 11), updated.set()))
    publisher.start()
    try:
        assert entered.wait(3)
        updater.start()
        assert updated.wait(1), 'Policy update blocked behind CRC/DDS write'
    finally:
        release.set()
        publisher.join(3)
        if updater.ident is not None:
            updater.join(3)
    assert not publisher.is_alive() and not faults
    assert sent == [tuple(range(11, -1, -1))]
    assert records[0]['step'] == 10
    np.testing.assert_array_equal(records[0]['sent_q'], np.arange(12))
    assert scope['pending_command'][0][1] == 11
