"""Focused Metal regression tests for the direct MSL compact engine (_metal_compact + compact_kernel).

Covers:
  - Direct MSL mass-action & functional Soft-FP64 parity across layouts (rows, core, scan, sort, unsigned).
  - Species-indexed owner bitmap (`obmap`, 64 < nown <= 256) on fceri_gamma and synthetic boundary models.
  - Fused k_init across boundary active counts (n=0, 1, 15, 16, 17, 32) and n_pairs=0 edge case.
  - Cache-key isolation when two models share (K, sp, si, sv) but differ in (rp, ri).
  - ast.Pow (`**` -> dpow) in functional rate laws and gpu_sort=True bit-exact parity.
"""
from __future__ import annotations

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _metal, compact_kernel as ck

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


@pytest.mark.parametrize("name", ["exmisa", "toggle2_fn", "fceri_ji_fn", "erk_activation", "fceri_ji", "egfr_net", "fceri_gamma"])
def test_compact_metal_direct_exact(name):
    m = gg.load_net(name)
    tau = gg.prepare(m, 250)
    X = gg.tile(m.x0, 64)
    _poison_pool()
    c = gg.make_engine(m, "compact", "cpu").segment(X, 42, tau, chunks=2)
    g = gg.make_engine(m, "compact", "metal").segment(X, 42, tau, chunks=2)
    np.testing.assert_array_equal(g["X"], c["X"])
    np.testing.assert_array_equal(g["events"], c["events"])
    np.testing.assert_array_equal(g["max_total"], c["max_total"])


def test_compact_cache_key_includes_reactants():
    net_a = """
begin species
  1 A() 10
  2 B() 10
  3 C() 0
end species
begin reactions
  1 1 3 1.0
end reactions
"""
    net_b = """
begin species
  1 A() 10
  2 B() 10
  3 C() 0
end species
begin reactions
  1 2 3 1.0
end reactions
"""
    ma = gg.NetModel(net_a, "cmp_key_a"); tau_a = gg.prepare(ma, 50)
    mb = gg.NetModel(net_b, "cmp_key_b"); tau_b = gg.prepare(mb, 50)
    X = np.tile([10, 0, 0], (32, 1)).astype(np.int32)
    ca = gg.make_engine(ma, "compact", "cpu").segment(X, 7, tau_a)
    ga = gg.make_engine(ma, "compact", "metal").segment(X, 7, tau_a)
    cb = gg.make_engine(mb, "compact", "cpu").segment(X, 7, tau_b)
    gb = gg.make_engine(mb, "compact", "metal").segment(X, 7, tau_b)
    np.testing.assert_array_equal(ga["X"], ca["X"])
    np.testing.assert_array_equal(gb["X"], cb["X"])
    assert not np.array_equal(ga["X"], gb["X"])


def test_compact_kinit_boundary_active_counts_and_gpu_sort():
    m = gg.load_net("erk_activation")
    tau = gg.prepare(m, 200)
    rng = np.random.default_rng(2026)
    rows = []
    for k in (0, 1, 15, 16, 17, min(32, m.ns)):
        x = np.zeros(m.ns, dtype=np.int32)
        if k > 0:
            x[rng.choice(m.ns, size=k, replace=False)] = 3
        rows.append(x)
    X = np.vstack(rows * 8)
    _poison_pool()
    c = gg.make_engine(m, "compact", "cpu").segment(X, 99, tau)
    g = gg.make_engine(m, "compact", "metal").segment(X, 99, tau)
    gs = ck.GpuEngine5(m, m.ns, backend=gg._backend.get_backend("metal"), gpu_sort=True).segment(X, 99, tau)
    np.testing.assert_array_equal(g["X"], c["X"])
    np.testing.assert_array_equal(g["events"], c["events"])
    np.testing.assert_array_equal(gs["X"], c["X"])
    np.testing.assert_array_equal(gs["events"], c["events"])


def test_compact_ast_pow_dpow_exact():
    net = """
begin parameters
  1 k1 1.0
  2 k2 0.2
  3 K 5.0
end parameters
begin functions
  1 hill() k1 * ((ObsA^2.5) / ((K^2.5) + (ObsA^2.5) + 1.0))
  2 pow_neg() k2 * ((ObsB + 1.0)^(-1.25))
end functions
begin species
  1 A() 10
  2 B() 4
end species
begin reactions
  1 0 1 hill
  2 1 2 pow_neg
  3 2 0 k2
end reactions
begin groups
  1 ObsA 1
  2 ObsB 2
end groups
"""
    m = gg.NetModel(net, name="cmp_fn_pow")
    tau = gg.prepare(m, 100)
    rng = np.random.default_rng(2026)
    X = rng.integers(0, 20, size=(64, 2), dtype=np.int32)
    X[0] = 0
    _poison_pool()
    c = gg.make_engine(m, "compact", "cpu").segment(X, 888, tau * 0.5, chunks=2)
    g = gg.make_engine(m, "compact", "metal").segment(X, 888, tau * 0.5, chunks=2)
    np.testing.assert_array_equal(g["X"], c["X"])
    np.testing.assert_array_equal(g["events"], c["events"])


def test_compact_metal_options_and_inplace_validation():
    """Validate b_mode/blk options and run_metal_slots_inplace segment_args checks."""
    m = gg.load_net("exmisa")
    tau = gg.prepare(m, 120)
    be = gg._backend.get_backend("metal")
    with pytest.raises(ValueError, match="b_mode"):
        ck.GpuEngine5(m, m.ns, backend=be, b_mode="own_msk")
    with pytest.raises(ValueError, match="b_mode"):
        ck.GpuEngine5(m, m.ns, backend=be, b_mode="own")
    with pytest.raises(ValueError, match="blk"):
        ck.GpuEngine5(m, m.ns, backend=be, blk=0)

    em = ck.GpuEngine5(m, m.ns, backend=be, layout="rows")
    X = gg.tile(m.x0, 32)
    SID, CNT, N = em.pack(X)
    dSID = be.to_device(np.ascontiguousarray(SID, dtype=em.sid_dtype))
    dX = be.to_device(np.ascontiguousarray(CNT, dtype=np.int32))
    dN = be.to_device(np.ascontiguousarray(N, dtype=np.int32))
    with pytest.raises(ValueError):
        em.run_metal_slots_inplace(dSID, dX, dN, 32, 11, tau, chunks=0)
    with pytest.raises(ValueError):
        em.run_metal_slots_inplace(dSID, dX, dN, 32, 11, float("nan"), chunks=1)
    with pytest.raises(ValueError):
        em.run_metal_slots_inplace(dSID, dX, dN, -1, 11, tau, chunks=1)
    with pytest.raises(ValueError):
        em.run_metal_slots_inplace(dSID, dX, dN, 64, 11, tau, chunks=1)

    ec = ck.CpuEngine5(m, m.ns)
    oc = ec.segment(X, 11, tau, chunks=2)
    om = em.run_metal_slots_inplace(dSID, dX, dN, 32, 11, tau, chunks=2)
    np.testing.assert_array_equal(om["events"], oc["events"])
    np.testing.assert_array_equal(om["max_total"], oc["max_total"])
    X_out = em.unpack(dSID.copy_to_host(), dX.copy_to_host(), dN.copy_to_host())
    np.testing.assert_array_equal(X_out, oc["X"])
