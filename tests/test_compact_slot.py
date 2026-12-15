"""The compact kernel's per-walker slot index (SLOT[species] = slot + 1) widens with the capacity C: uint8 up to 255
slots, uint16 up to 65,535, uint32 above (KNOWN_ISSUES #69). Before, every C > 255 got uint16, so a walker with more
than 65,535 present species wrapped its slot indices. The full-size check (65,540 present species, C = 65,552, exact
absorbing state, planted uint16 control) is a separate check; here: the dtype rule, and that a wider SLOT
changes no walker.
"""
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import compact_kernel as ck


@pytest.mark.parametrize("C, dt", [(16, np.uint8), (255, np.uint8), (256, np.uint16), (65535, np.uint16),
                                   (65536, np.uint32), (65552, np.uint32), (2 ** 32 - 1, np.uint32)])
def test_slot_dtype_holds_C(C, dt):
    assert ck.slot_dtype_for(C) is dt
    assert np.iinfo(dt).max >= C


def test_slot_dtype_refuses_past_32_bits():
    with pytest.raises(ValueError, match="slot-index ceiling"):
        ck.slot_dtype_for(2 ** 32)


def test_engine_C_past_65535_is_uint32():
    m = gg.load_net("birth_death")
    gg.prepare(m, 100)
    assert ck.CpuEngine5(m, 65552).slot_dtype is np.uint32


def test_wide_slot_same_walkers(monkeypatch):
    """A uint32 SLOT gives the uint16 engine's walkers bit for bit."""
    m = gg.load_net("Motivating_example")
    tau = gg.prepare(m, 200)
    X = gg.tile(m.x0, 8)
    a = ck.CpuEngine5(m, 1024).segment(X, 5, tau)
    monkeypatch.setattr(ck, "slot_dtype_for", lambda C: np.uint32)
    e = ck.CpuEngine5(m, 1024)
    assert e.slot_dtype is np.uint32
    b = e.segment(X, 5, tau)
    assert a["flag"] is None and b["flag"] is None
    assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["events"], b["events"])
