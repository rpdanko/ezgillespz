"""Workspace ownership rules that do not require a physical GPU."""

import threading
from types import SimpleNamespace

import numpy as np

from ezgillespz.species_kernel import GpuEngine3


class _Array:
    def __init__(self, value):
        self.value = np.array(value, copy=True)

    def copy_from(self, value):
        np.copyto(self.value, value)


class _Backend:
    def __init__(self):
        self.allocations = 0
        self.fail_at = None

    def _allocate(self, value):
        self.allocations += 1
        if self.allocations == self.fail_at:
            raise MemoryError("injected allocation failure")
        return _Array(value)

    def to_device(self, value):
        return self._allocate(value)

    def device_array(self, shape, dtype):
        return self._allocate(np.zeros(shape, dtype))


def _engine():
    engine = GpuEngine3.__new__(GpuEngine3)
    engine.backend = _Backend()
    engine.m = SimpleNamespace(nr=3)
    engine.L = SimpleNamespace(nwords=2, nsw=1, ns=4, nb=3, nnodes=7)
    engine.reuse_workspace = True
    engine._workspace = None
    engine._workspace_lock = threading.RLock()
    return engine


def test_counted_workspace_does_not_replace_uncounted_cache():
    engine = _engine()
    X = np.arange(16, dtype=np.int32).reshape(4, 4)
    S = np.arange(4, dtype=np.uint64)
    cached = engine._workspace_for(4, X, S, count=False)
    ev = cached["EV"].value
    ev[:] = 5
    mx = cached["MX"].value
    mx[:] = 7

    counted = engine._workspace_for(2, X[:2], S[:2], count=True)
    assert counted is not cached
    assert counted["CNT"].value.shape == (2, 3)
    assert cached["B"].value.shape == (4, 3)                 # one bucket word per owning species (L.nb), as the kernel spec says
    assert engine._workspace is cached
    assert np.array_equal(ev, np.full(4, 5, np.int64))
    assert np.array_equal(mx, np.full(4, 7, np.uint64))

    reused = engine._workspace_for(4, X + 1, S + 10, count=False)
    assert reused is cached
    assert np.array_equal(reused["X"].value, X + 1)
    assert np.array_equal(reused["S"].value, S + 10)
    assert np.array_equal(reused["EV"].value, np.zeros(4, np.int64))
    assert np.array_equal(reused["MX"].value, np.zeros(4, np.uint64))


def test_failed_shape_replacement_keeps_old_workspace_and_release_drops_it():
    engine = _engine()
    X = np.ones((4, 4), np.int32)
    S = np.zeros(4, np.uint64)
    cached = engine._workspace_for(4, X, S, count=False)
    engine.backend.fail_at = engine.backend.allocations + 3
    try:
        engine._workspace_for(2, X[:2], S[:2], count=False)
    except MemoryError:
        pass
    else:
        raise AssertionError("expected injected allocation failure")
    assert engine._workspace is cached
    engine.release()
    assert engine._workspace is None
