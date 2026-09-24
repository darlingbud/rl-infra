"""Run with deploy Python's unittest; never opens a DDS channel."""
import threading
import importlib.util
import time
import unittest
import csv
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from sim2real.cli.collect_real import controller_class


@unittest.skipIf(importlib.util.find_spec('unitree_sdk2py') is None, 'Run these offline tests with deploy Python')
class RealCollectionTests(unittest.TestCase):
    def controller(self):
        cls = controller_class()
        c = cls.__new__(cls)
        c.collection_lock = threading.RLock()
        c.collection_command_lock = threading.RLock()
        c.collection_transport_lock = threading.RLock()
        c.collection_seq = c.collection_publish_seq = 0
        c.collection_step = 0
        c.collection_error = None
        c.collection_record_failed = False
        c.recorder = None
        c.from_sdk = list(range(12))
        c.fault = None
        # rollout_stages resets the actor joint-velocity filter that production
        # sets in OnnxReal.__init__; the __new__-based fixture must supply it too.
        from sim2real.cli.onnx_real import CausalVelocityEMA
        c.velocity_filter = CausalVelocityEMA(0.5)
        return c

    def test_watchdog_preserves_damping_protocol(self):
        c = self.controller()
        c.publish_enabled = True
        c.state_stamp = time.monotonic()-1.
        c.args = NS(state_timeout=.1, damp_kd=5.)
        motors = [NS(q=0., kp=40., kd=.5, tau=2., dq=1.) for _ in range(20)]
        c.command = NS(motor_cmd=motors)
        c.crc = NS(Crc=lambda _: 1)
        sent = []
        c.publisher = NS(Write=lambda command: sent.append(command))
        c._publish()
        self.assertTrue(c.fault)
        self.assertEqual(len(sent), 1)
        self.assertTrue(all(m.kp == 0 and m.kd == 5 and m.tau == 0 and m.dq == 0 for m in motors))

    def test_shared_scheduler_and_unblocked_target_update(self):
        from sim2real.collection.periodic import PeriodicThread
        c = self.controller()
        self.assertIs(c._make_publish_thread, PeriodicThread)
        c.publish_enabled = True
        c.state_stamp = time.monotonic()
        c.args = NS(state_timeout=1., damp_kd=5.)
        q = np.tile([0., .8, -1.5], 4).astype(np.float32)
        c.q_target_sdk = q.copy()
        c.kp_sdk, c.kd_sdk = np.full(12, 20.), np.full(12, .5)
        c.command_kp_scale = 1.
        c.command = NS(motor_cmd=[NS() for _ in range(12)])
        c.crc = NS(Crc=lambda _: 1)
        entered, release, updated = threading.Event(), threading.Event(), threading.Event()
        sent = []
        def write(command):
            sent.append(tuple(m.q for m in command.motor_cmd))
            entered.set()
            release.wait(2)
        c.publisher = NS(Write=write)
        thread = threading.Thread(target=c._publish)
        def update():
            with c.collection_command_lock:
                c.q_target_sdk = q+.01
                c.collection_step = 1
            updated.set()
        updater = threading.Thread(target=update)
        thread.start()
        try:
            self.assertTrue(entered.wait(1))
            updater.start()
            self.assertTrue(updated.wait(.5))
        finally:
            release.set()
            thread.join(2)
            if updater.ident is not None:
                updater.join(2)
        self.assertFalse(c.fault)
        self.assertEqual(c.collection_sent_step, 0)
        np.testing.assert_allclose(sent[0], q)

    def test_invalid_feedback_is_logged_and_latches_fault(self):
        c = self.controller()
        rows = []
        c.recorder = NS(write=lambda table, row: rows.append((table, row)))
        msg = NS(motor_state=[NS(q=float('nan'), dq=0., tau_est=0.) for _ in range(12)],
                 imu_state=NS(quaternion=[1, 0, 0, 0], gyroscope=[0]*3, accelerometer=[0]*3))
        with self.assertRaises(RuntimeError):
            c._on_state(msg)
        self.assertTrue(c.fault)
        self.assertFalse(rows[0][1]['valid'])

    def test_no_confirmation_no_takeover(self):
        c = self.controller()
        c.args = NS(execute=True)
        c.initialize = lambda: None
        c.preflight = lambda: None
        c.release_sport_mode = lambda: self.fail('unauthorized takeover')
        with patch('builtins.input', return_value='NO'), self.assertRaises(RuntimeError):
            c.run_real()

    def test_safety_target_independent_of_policy_limits(self):
        c = self.controller()
        c.lower, c.upper = np.full(12, -1.), np.full(12, 1.)
        np.testing.assert_allclose(c._safe_target(np.full(12, 2.)), 1.)
        with self.assertRaises(ValueError):
            c._safe_target(np.full(12, np.inf))

    def test_reader_communication_error_is_latched(self):
        c = self.controller()
        c.collection_stop = threading.Event()
        def fail(**kwargs):
            raise OSError('mock transport disconnected')
        c.subscriber = NS(Read=fail)
        c._state_reader_loop()
        self.assertIn('transport disconnected', c.fault)

    def test_disk_failure_does_not_abort_final_damping_burst(self):
        c = self.controller()
        c.args = NS(damp_kd=5.)
        c.command = NS(motor_cmd=[NS(q=0., dq=0., kp=40., kd=1., tau=0.) for _ in range(20)])
        c.crc = NS(Crc=lambda _: 1)
        sent = []
        c.publisher = NS(Write=lambda _: sent.append(1))
        def disk_error(*args):
            raise OSError('mock disk full')
        c.recorder = NS(write=disk_error)
        parent = type(c).__mro__[1]
        with patch.object(parent, 'initialize', lambda self: None):
            c.initialize()
        c.publisher.Write(c.command)
        self.assertTrue(c.collection_record_failed)
        self.assertIn('disk full', c.fault)
        c.read_state = lambda: (np.zeros(12),)
        with patch('time.sleep'):
            c.damp()
        self.assertEqual(len(sent), 26)
        self.assertTrue(all(m.kp==0 and m.kd==5 for m in c.command.motor_cmd[:12]))

    def test_sdk_false_write_is_not_reported_as_success(self):
        c = self.controller()
        c.publisher = NS(Write=lambda _: False)
        parent = type(c).__mro__[1]
        with patch.object(parent, 'initialize', lambda self: None):
            c.initialize()
        with self.assertRaisesRegex(RuntimeError, 'DDS rejected'):
            c.publisher.Write(NS())

    def test_control_loop_records_and_preserves_interrupt(self):
        from sim2real.collection.recorder import Recorder
        from sim2real.collection.sdk import feedback_row
        c = self.controller()
        c.to_sdk = list(range(12))
        c.args = NS(stand_only=False, duration=.04, state_timeout=1., orientation_abort=.55, max_consecutive_misses=5)
        c.dt = .02
        c.ref_q = np.zeros((2,12))
        c.ref_quat = np.tile([1.,0,0,0], (2,1))
        c.kp_sdk = c.kd_sdk = np.ones(12)
        c.policy_kp_sdk = c.policy_kd_sdk = np.ones(12)
        c.lower, c.upper = np.full(12,-2.), np.full(12,2.)
        c.c = dict(base=0, foot_names=['foot'], action=dict(kind='reference_residual', scale=.5,
                   squash='tanh', clip=None, clip_target_to_limits=False), lower=[-1.]*12, upper=[1.]*12)
        c.reference = dict(body_names=np.array(['base','foot']), contact_names=np.array(['foot']),
                           joint_pos=np.zeros((2,12)), joint_vel=np.zeros((2,12)),
                           body_pos_w=np.zeros((2,2,3)), body_quat_w=np.tile([1.,0,0,0],(2,2,1)),
                           body_lin_vel_w=np.zeros((2,2,3)), body_ang_vel_w=np.zeros((2,2,3)),
                           contact_state=np.ones((2,1)), fps=50.)
        msg = NS(motor_state=[NS(q=0., dq=0., tau_est=0.) for _ in range(12)],
                 imu_state=NS(quaternion=[1.,0,0,0], gyroscope=[0.]*3, accelerometer=[0.,0.,9.81]))
        c.collection_latest = feedback_row(msg, list(range(12)), 0, time.monotonic())
        c.read_state = lambda: None
        c._check_runtime_state = lambda *args: (0.,28.,30.)
        c.builder = NS(period=2., reset=lambda: None,
                       frame_index=lambda step, offset=0: 0,
                       times=lambda step, offsets: np.zeros(len(offsets), np.float64),
                       reference_quaternion=lambda step: np.array([1.,0,0,0]),
                       target_reference=lambda step: np.zeros(12, np.float32),
                       build=lambda *args, **kwargs: np.arange(6, dtype=np.float32)[None])
        calls = []
        def infer(*args):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt()
            return [np.zeros((1,12), np.float32)]
        c.policy = NS(run=infer)
        with tempfile.TemporaryDirectory() as tmp:
            c.recorder = Recorder(Path(tmp)/'data', {})
            with self.assertRaises(KeyboardInterrupt):
                c.rollout_stages([])
            self.assertEqual(c.collection_status, 'interrupted')
            c.recorder.close(c.collection_status)
            with (Path(tmp)/'data/control.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(float(rows[0]['obs_5']), 5.)


if __name__ == '__main__':
    unittest.main()
