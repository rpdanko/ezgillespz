"""Backend-independent lifecycle checks for reaction-centred workspace selection."""
import threading
import numpy as np

from ezgillespz.network import GpuEngine2


class Device:
    def __init__(self, value):
        self.value = np.array(value, copy=True)

    def copy_from(self, value):
        self.value[...] = value

    def copy_to_device(self, value):
        self.copy_from(value)


class Backend:
    def __init__(self):
        self.allocations = 0
        self.fail_device_array = False

    def to_device(self, value):
        self.allocations += 1
        return Device(value)

    def device_array(self, shape, dtype):
        if self.fail_device_array:
            raise MemoryError("injected device allocation failure")
        self.allocations += 1
        return Device(np.zeros(shape, dtype=dtype))


def engine():
    obj = GpuEngine2.__new__(GpuEngine2)
    obj.backend = Backend()
    obj.m = type("Model", (), {"nr": 3, "nwords": 1})()
    obj.nnodes = 5
    obj.reuse_workspace = True
    obj._workspace = None
    obj._workspace_lock = threading.RLock()
    return obj


def test_exact_shape_reuse_resets_accumulators_and_counted_call_preserves_cache():
    e = engine()
    X = np.ones((4, 2), np.int32)
    S = np.arange(4, dtype=np.uint64)
    ws = e._workspace_for(X, S, False)
    first_allocations = e.backend.allocations
    ws["EV"].value.fill(9)
    ws["MX"].value.fill(11)
    ws["W"].value.fill(99)
    ws["P"].value.fill(99)
    reused = e._workspace_for(X + 1, S + 1, False)
    assert reused is ws and e.backend.allocations == first_allocations
    np.testing.assert_array_equal(ws["X"].value, X + 1)
    np.testing.assert_array_equal(ws["S"].value, S + 1)
    np.testing.assert_array_equal(ws["EV"].value, 0)
    np.testing.assert_array_equal(ws["MX"].value, 0)
    np.testing.assert_array_equal(ws["W"].value, 99)
    np.testing.assert_array_equal(ws["P"].value, 99)
    counted = e._workspace_for(X, S, True)
    assert counted is not ws and e._workspace is ws
    assert counted["CNT"].value.shape == (4, 3)


def test_shape_replacement_failure_preserves_old_workspace_and_release_drops_it():
    e = engine()
    old = e._workspace_for(np.ones((4, 2), np.int32), np.ones(4, np.uint64), False)
    e.backend.fail_device_array = True
    try:
        e._workspace_for(np.ones((8, 2), np.int32), np.ones(8, np.uint64), False)
    except MemoryError:
        pass
    else:
        raise AssertionError("injected allocation failure was not propagated")
    assert e._workspace is old
    e.release()
    assert e._workspace is None


def test_reaction_cpu_rejects_gpu_workspace_option():
    import pytest

    import ezgillespz as gg

    model = gg.load_net("birth_death")
    model.set_scale(32)
    with pytest.raises(TypeError, match="reuse_workspace"):
        gg.make_engine(model, "reaction-centred", "cpu", reuse_workspace=True)
