"""Exercise the actual nested simulation send/publish functions without DDS."""
import ast
import inspect
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sim2real.cli import collect_sdk


def nested_send_and_publish():
    tree = ast.parse(inspect.getsource(collect_sdk.run))
    return [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
            and node.name in ('send', 'publish')]


def scope_for(blocked_phase, entered, release, stop, sent, applied, records, faults):
    """Build the globals the real nested functions close over, plus their ExecCode."""
    command = NS(motor_cmd=[NS() for _ in range(12)])
    kp = np.arange(12, dtype=float) + 1.
    kd = np.arange(12, dtype=float)/2. + .25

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
        applied.append((tuple(m.kp for m in value.motor_cmd), tuple(m.kd for m in value.motor_cmd)))
        stop.set()

    scope = dict(np=np, time=time, command_lock=threading.Lock(), pending_command=[None],
                 to_sdk=np.arange(11, -1, -1), from_sdk=np.arange(11, -1, -1),
                 c={'kp': 20., 'kd': .5}, command=command, stop=stop, faults=faults, publish_seq=[0],
                 state=lambda: {'feedback_seq': 7}, crc=NS(Crc=crc), publisher=NS(Write=write),
                 recorder=NS(write=lambda table, row: records.append(row)), kp_sdk=kp, kd_sdk=kd)
    exec(compile(ast.Module(body=nested_send_and_publish(), type_ignores=[]),
                 '<actual nested functions>', 'exec'), scope)
    return scope, kp, kd


def publish_once(scope):
    thread = threading.Thread(target=scope['publish'])
    thread.start()
    thread.join(3)
    assert not thread.is_alive()


@pytest.mark.parametrize('blocked_phase', ['crc', 'write'])
def test_target_update_does_not_wait_for_transport(blocked_phase):
    entered, release, updated, stop = (threading.Event() for _ in range(4))
    sent, applied, records, faults = [], [], [], []
    scope, kp, kd = scope_for(blocked_phase, entered, release, stop, sent, applied, records, faults)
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
    assert applied == [(tuple(map(float, kp)), tuple(map(float, kd)))]
    assert records[0]['step'] == 10
    np.testing.assert_array_equal(records[0]['sent_q'], np.arange(12))
    assert scope['pending_command'][0][1] == 11


def test_stand_snapshot_carries_controller_gains():
    """Standing must use the controller PD; the RL phase keeps the exported gains."""
    entered, release, stop = (threading.Event() for _ in range(3))
    sent, applied, records, faults = [], [], [], []
    scope, kp, kd = scope_for(None, entered, release, stop, sent, applied, records, faults)
    stand_kp, stand_kd = np.full(12, 60.), np.full(12, 5.)
    scope['send'](np.arange(12, dtype=float), -1, stand_kp, stand_kd)
    publish_once(scope)
    assert not faults
    assert applied == [(tuple(map(float, stand_kp)), tuple(map(float, stand_kd)))]
    assert records[0]['step'] == -1
    scope['send'](np.arange(12, dtype=float), 0)
    publish_once(scope)
    assert applied[1] == (tuple(map(float, kp)), tuple(map(float, kd)))
    assert records[1]['step'] == 0
