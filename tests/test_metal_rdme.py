"""Comprehensive Apple Metal tests for PR 12 (ezgillespz.rdme: LatticeEngine & WarpLatticeEngine)."""
import numpy as np
import pytest

from ezgillespz import _metal, rdme
from tests.test_rdme import D2, I64, RX, SP

pytestmark = pytest.mark.skipif(not _metal.is_available(), reason="no Apple Metal GPU")


def _poison_pool():
    _metal.ezg_metal_pool_clear()
    junk = []
    for n in (4096, 16384, 65536):
        arr = _metal.device_array(n, np.uint32, zero=False)
        arr._mapped_view()[:] = 0xDEADBEEF
        junk.append(arr)
    del junk


def test_metal_rdme_3d_lattice_and_poisoned_pool():
    _poison_pool()
    lat = rdme.Lattice((4, 4, 4), periodic=True)
    x0 = np.zeros((lat.V, 2), I64)
    x0[:, 0] = 2
    x0[::3, 1] = 1
    c = rdme.LatticeEngine(lat, SP, D2, RX, device="cpu")
    c.choose_scale(x0, 2.0)
    ref = c.run(x0, 517, [1.0, 2.0], seed=21, chunks=3)

    for lay in ("rows", "cols"):
        g = rdme.LatticeEngine(lat, SP, D2, RX, device="metal", layout=lay, leaf=2)
        g.set_scale(c.bits)
        out = g.run(x0, 517, [1.0, 2.0], seed=21, chunks=3)
        assert all(np.array_equal(a, b) for a, b in zip(out, ref)), lay
        assert np.array_equal(g.last_events, c.last_events) and np.array_equal(g.last_seeds, c.last_seeds)

    for G in (4, 8, 16, 32):
        w = rdme.WarpLatticeEngine(lat, SP, D2, RX, G=G, device="metal")
        w.set_scale(c.bits)
        out = w.run(x0, 517, [1.0, 2.0], seed=21, chunks=3)
        assert all(np.array_equal(a, b) for a, b in zip(out, ref)), G
        assert np.array_equal(w.last_events, c.last_events) and np.array_equal(w.last_seeds, c.last_seeds)


def test_metal_rdme_hop_masks_lattice_and_warp():
    _poison_pool()
    lat = rdme.Lattice((8, 8))
    dom = np.ones(lat.V, bool)
    dom[[27, 28, 35, 36]] = False
    oneway = lambda v, w: not (v % 8 == 3 and w % 8 == 4)
    masks = {"A": dom, "B": oneway}
    x0 = np.zeros((lat.V, 2), I64)
    x0[9, 0] = 15
    x0[10, 1] = 10

    c = rdme.LatticeEngine(lat, SP, D2, RX, device="cpu", masks=masks)
    c.choose_scale(x0, 3.0)
    ref = c.run(x0, 512, [1.5, 3.0], seed=19)

    for lay in ("rows", "cols"):
        g = rdme.LatticeEngine(lat, SP, D2, RX, device="metal", layout=lay, masks=masks)
        g.set_scale(c.bits)
        out = g.run(x0, 512, [1.5, 3.0], seed=19)
        assert all(np.array_equal(a, b) for a, b in zip(out, ref)), lay
        assert np.array_equal(g.last_events, c.last_events)

    for G in (4, 8):
        w = rdme.WarpLatticeEngine(lat, SP, D2, RX, G=G, device="metal", masks=masks)
        w.set_scale(c.bits)
        out = w.run(x0, 512, [1.5, 3.0], seed=19)
        assert all(np.array_equal(a, b) for a, b in zip(out, ref)), G
        assert np.array_equal(w.last_events, c.last_events)


def test_metal_rdme_lattice_16bit_overflow_rerun():
    lat = rdme.Lattice((2,))
    x0 = np.array([[62000], [60000]], I64)
    rx = [([], ["A"], 4000.0), (["A"], [], 0.001)]
    c = rdme.LatticeEngine(lat, ["A"], {"A": 0.01}, rx, device="cpu", counts="i32")
    c.choose_scale(x0, 1.5)
    ref = c.run(x0, 128, [0.5, 1.5], seed=3)

    for lay in ("rows", "cols"):
        g = rdme.LatticeEngine(lat, ["A"], {"A": 0.01}, rx, device="metal", layout=lay, counts="auto")
        g.set_scale(c.bits)
        out = g.run(x0, 128, [0.5, 1.5], seed=3)
        assert all(np.array_equal(a, b) for a, b in zip(out, ref)), lay
        assert g.last_counts == "i32" and getattr(g, "reruns", 0) == 1
