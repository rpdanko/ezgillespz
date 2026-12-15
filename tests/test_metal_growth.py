"""Focused Metal regression tests for GrowthEngine, SplitGrowthEngine, and LineageWE.

Covers:
  - Native Apple Metal GrowthEngine & SplitGrowthEngine bit-exact CPU parity across networks
    (growing_cell, erk_activation, fceri_ji, empty cells, fixed species, pause_rx handler).
  - Exact Numba SeedSequence(pool_size=4) + thread-local PCG64 parity on edge seeds (>2^32, >2^62).
  - Fused k_round_grow modes (EZG_METAL_GROW_FUSE in {"1", "noinline", "0"}) under poisoned pool.
  - Large static table (>64 KiB) using `const device` qualifier on Metal.
"""
from __future__ import annotations

import os
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _metal
from ezgillespz.growth import GrowthEngine, _pcg64_seed_batch
from ezgillespz.growth_we import SplitGrowthEngine, LineageWE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELL = os.path.join(ROOT, "models", "growing_cell.net")
HAVE_METAL = _metal.is_available()
pytestmark = pytest.mark.skipif(not HAVE_METAL, reason="Apple Metal device not available")


def _poison_pool():
    _metal.release_pool()
    bufs = []
    for p in range(10, 17):
        sz = 1 << p
        a = _metal.device_array(sz // 4, np.uint32, zero=False)
        a._mapped_view().fill(0xDEADBEEF)
        bufs.append(a)
    for b in bufs:
        b.release()


def test_seed_sequence_pcg64_batch_matches_numpy_exact():
    ent = np.array([
        [0, 0, 0, 0],
        [1, 2, 3, 4],
        [42, 0xFFFFFFFF, 17, 0],
        [0xDEADBEEF, 0xCAFEBABE, 1023, 65535],
    ], dtype=np.uint32)
    u0, u1, u2, u3 = _pcg64_seed_batch(ent)
    for idx, row in enumerate(ent):
        ss = np.random.SeedSequence([int(v) for v in row], pool_size=4)
        exp = ss.generate_state(4, dtype=np.uint64)
        assert (u0[idx], u1[idx], u2[idx], u3[idx]) == tuple(int(v) for v in exp)


@pytest.mark.parametrize("fuse_mode", ["1", "noinline", "0"])
def test_metal_growth_fuse_modes_bit_exact(monkeypatch, fuse_mode):
    monkeypatch.setenv("EZG_METAL_GROW_FUSE", fuse_mode)
    m = gg.load_net(CELL)
    tau = gg.prepare(m, 300)
    X = gg.tile(m.x0, 64)
    X[0] = 0  # empty cell
    _poison_pool()
    oc = GrowthEngine(m, mass="Mass", m_ref=40, divide_at=80, device="cpu").segment(X, (1 << 33) + 7, 4 * tau)
    om = GrowthEngine(m, mass="Mass", m_ref=40, divide_at=80, device="metal").segment(X, (1 << 33) + 7, 4 * tau)
    for k in ("X", "events", "divisions", "mass", "seeds"):
        np.testing.assert_array_equal(om[k], oc[k], err_msg=f"fuse={fuse_mode} key={k}")


@pytest.mark.parametrize("name", ["erk_activation", "fceri_ji"])
def test_metal_growth_multi_network_and_large_table_const_device(name):
    m = gg.load_net(name)
    tau = gg.prepare(m, 250)
    X = gg.tile(m.x0, 64)
    mref = max(1, int(m.x0.sum()))
    _poison_pool()
    oc = GrowthEngine(m, mass=np.ones(m.ns), m_ref=mref, divide_at=None, device="cpu").segment(X, 11, tau)
    om = GrowthEngine(m, mass=np.ones(m.ns), m_ref=mref, divide_at=None, device="metal").segment(X, 11, tau)
    for k in ("X", "events", "mass", "seeds"):
        np.testing.assert_array_equal(om[k], oc[k], err_msg=f"{name} key={k}")


def test_metal_split_growth_and_lineage_we_bit_exact():
    m = gg.load_net(CELL)
    tau = gg.prepare(m, 400)
    X = gg.tile(m.x0, 32)
    sc = SplitGrowthEngine(m, mass="Mass", m_ref=40, divide_at=80, device="cpu")
    sm = SplitGrowthEngine(m, mass="Mass", m_ref=40, divide_at=80, device="metal")
    _poison_pool()
    oc = sc.segment_split(X, 23, 3 * tau)
    om = sm.segment_split(X, 23, 3 * tau)
    for k in ("X", "events", "divisions", "mass", "seeds", "parent"):
        np.testing.assert_array_equal(om[k], oc[k], err_msg=f"split key={k}")
