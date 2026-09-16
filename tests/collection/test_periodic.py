from sim2real.collection.periodic import DeadlinePacer, PeriodicThread


def test_deadlines_subtract_work_and_skip_overrun():
    now = [0.]
    waits = []
    class Stop:
        def wait(self, seconds):
            waits.append(seconds)
            now[0] += seconds
            return False
    pacer = DeadlinePacer(.002, lambda: now[0])
    now[0] = .0007
    pacer.wait_next(Stop())
    assert abs(waits[-1]-.0013) < 1e-12
    now[0] = .009
    pacer.wait_next(Stop())
    assert abs(now[0]-.010) < 1e-12
    assert pacer.skipped_slots == 3


def test_stop_and_error_are_visible():
    def fail():
        raise RuntimeError('transport failure')
    thread = PeriodicThread(.002, fail)
    thread.Start()
    thread.join(1)
    assert thread.stop.is_set()
    assert 'transport failure' in thread.summary()['error']
