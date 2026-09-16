"""Shared monotonic deadline scheduler for simulated and physical LowCmd."""
import math
import threading
import time


class DeadlinePacer:
    def __init__(self, interval, clock=time.monotonic):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError('Publish interval must be positive')
        self.interval, self.clock = interval, clock
        self.deadline = clock()
        self.skipped_slots = 0

    def wait_next(self, stop):
        self.deadline += self.interval
        now = self.clock()
        if now > self.deadline:
            skipped = math.floor((now-self.deadline)/self.interval)+1
            self.skipped_slots += skipped
            self.deadline += skipped*self.interval
        # Never burst stale commands to catch up after an overrun.
        return stop.wait(max(0., self.deadline-self.clock()))


class PeriodicThread:
    """Same scheduler in both backends; interval is a target, not a guarantee."""
    def __init__(self, interval, target, name='lowcmd', stop=None):
        self.interval, self.target = interval, target
        self.stop = stop if stop is not None else threading.Event()
        self.pacer = None
        self.error = None
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)

    def _run(self):
        self.pacer = DeadlinePacer(self.interval)
        try:
            while not self.stop.is_set():
                self.target()
                if self.pacer.wait_next(self.stop):
                    break
        except Exception as exc:
            self.error = repr(exc)
            self.stop.set()

    def Start(self):
        self.thread.start()

    def Wait(self, timeout=None):
        self.stop.set()
        self.thread.join(timeout)

    def join(self, timeout=None):
        self.thread.join(timeout)

    def summary(self):
        return dict(target_hz=1./self.interval, clock='monotonic',
                    missed_slot_policy='skip elapsed slots; no catch-up burst',
                    skipped_slots=0 if self.pacer is None else self.pacer.skipped_slots,
                    error=self.error)
