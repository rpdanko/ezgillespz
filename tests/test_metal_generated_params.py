"""Focused Metal regression tests for GpuEngineG (codegen_kernel) and GpuEngineGP (codegen_params).

Covers:
  - Direct MSL GpuEngineG (mass-action, block-incremental, functional, ast.Pow -> dpow, soft-FP64 OOB).
  - Native Metal guard=True (counts=True and counts=False, overflow detection).
  - Block-incremental functional rates for large networks (ns > 64, incl. fceri_ji_fn and nr <= 32 gap).
  - Direct MSL + ORDER-grouped GpuEngineGP across parameter sets, gates, functional OOB, and reuse_workspace.
"""
from __future__ import annotations

import os
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _metal, codegen_kernel as cg, codegen_params as gp, species_kernel as sk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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


@pytest.mark.parametrize("name", ["exmisa", "toggle2_fn", "erk_activation", "sir_ring_20", "Motivating_example"])
def test_generated_metal_direct_exact(name):
    m = gg.load_net(name)
    tau = gg.prepare(m, 300)
    X = gg.tile(m.x0, 64)
    _poison_pool()
    c = gg.make_engine(m, "generated", "cpu").segment(X, 42, tau, chunks=2)
    g = gg.make_engine(m, "generated", "metal").segment(X, 42, tau, chunks=2)
    np.testing.assert_array_equal(g["X"], c["X"])
    np.testing.assert_array_equal(g["events"], c["events"])
    np.testing.assert_array_equal(g["max_total"], c["max_total"])


@pytest.mark.parametrize("counts", [True, False])
def test_generated_metal_guard_counts_and_overflow(counts):
    for name in ("exmisa", "toggle2_fn", "erk_activation"):
        m = gg.load_net(name)
        tau = gg.prepare(m, 250)
        X = gg.tile(m.x0, 64)
        c = gg.make_engine(m, "generated", "cpu", guard=True, counts=counts).segment(X, 17, tau)
        g = gg.make_engine(m, "generated", "metal", guard=True, counts=counts).segment(X, 17, tau)
        np.testing.assert_array_equal(g["X"], c["X"])
        np.testing.assert_array_equal(g["events"], c["events"])
        np.testing.assert_array_equal(g["max_total"], c["max_total"])


def test_generated_metal_guard_planted_overflow_and_refusal():
    """Verify guard=True on Metal actually flags OVERFLOW (matching CPU) and refuses non-direct fallback."""
    # 1. Count wrap at 2^31 - 1: counts=True flags OVERFLOW identically on CPU and Metal;
    #    counts=False drops the in-kernel guard (Metal stays unflagged since GpuEngineG skips _sk.count_wraps on Metal,
    #    while CpuEngineG flags "count" via the host _sk.count_wraps check from audit 1 Dec A2).
    m_cnt = gg.NetModel("begin species\n  1 X() 0\nend species\nbegin reactions\n  1 0 1 1.0\nend reactions\n",
                        "metal_cnt_ovf")
    m_cnt.set_scale(30)
    X_cnt = np.full((64, 1), 2**31 - 3, dtype=np.int32)
    for counts in (True, False):
        c = cg.CpuEngineG(m_cnt, guard=True, counts=counts).segment(X_cnt, 7, 10.0)
        g = cg.GpuEngineG(m_cnt, backend=gg._backend.get_backend("metal"), guard=True, counts=counts).segment(X_cnt, 7, 10.0)
        if counts:
            assert (c["events"] == sk.OVERFLOW).any()
            np.testing.assert_array_equal(g["events"], c["events"])
            ok = c["events"] >= 0
            np.testing.assert_array_equal(g["X"][ok], c["X"][ok])
        else:
            assert c["flag"] == "count" and (c["events"] <= sk.COUNTOVER // 2).all()
            assert (g["events"] >= 0).all()

    # 2. Mixed propensity overflow (2A -> A + B, some walkers overflow 2^62, others stay safe).
    m_prop = gg.NetModel(
        "begin species\n  1 A() 10\n  2 B() 0\nend species\n"
        "begin reactions\n  1 1,1 1,2 1.0\n  2 0 1 1.0\nend reactions\n",
        "metal_prop_ovf",
    )
    m_prop.set_scale(54)
    X_prop = np.zeros((64, 2), dtype=np.int32)
    X_prop[:32, 0] = 10        # safe: 2^54 * 10 * 9 < 2^62 (2^8 = 256)
    X_prop[32:, 0] = 500       # overflows 2^62 at init/step
    c = cg.CpuEngineG(m_prop, guard=True, counts=True).segment(X_prop, 19, 1.0)
    g = cg.GpuEngineG(m_prop, backend=gg._backend.get_backend("metal"), guard=True, counts=True).segment(X_prop, 19, 1.0)
    assert (c["events"] == sk.OVERFLOW).any() and (c["events"] >= 0).any()
    np.testing.assert_array_equal(g["events"], c["events"])
    ok = c["events"] >= 0
    np.testing.assert_array_equal(g["X"][ok], c["X"][ok])

    # 3. Block-incremental mass-action (nr > 32) with guard=True hitting OVERFLOW.
    m_big = gg.load_net("erk_activation")
    m_big.set_scale(50)
    X_big = gg.tile(m_big.x0, 64)
    X_big[32:, 0] = 2**31 - 2
    c = cg.CpuEngineG(m_big, guard=True, counts=True).segment(X_big, 23, 0.05)
    g = cg.GpuEngineG(m_big, backend=gg._backend.get_backend("metal"), guard=True, counts=True).segment(X_big, 23, 0.05)
    assert (c["events"] == sk.OVERFLOW).any()
    np.testing.assert_array_equal(g["events"], c["events"])
    ok = c["events"] >= 0
    np.testing.assert_array_equal(g["X"][ok], c["X"][ok])

    # 4. Non-direct fallback paths for guard=True on Metal must raise NotImplementedError.
    with pytest.raises(NotImplementedError):
        cg.GpuEngineG(m_cnt, style="twopass", backend=gg._backend.get_backend("metal"), guard=True)

    lines = ["begin parameters\n  1 k0 0.5\nend parameters",
             "begin functions\n  1 f1() k0 * (Obs0 + 1.0)\nend functions",
             "begin species"] + [f"  {i} S{i}() 5" for i in range(1, 71)] + [
             "end species",
             "begin reactions\n  1 1 2 f1\nend reactions",
             "begin groups\n  1 Obs0 1\nend groups"]
    m_large_fn = gg.NetModel("\n".join(lines), "metal_large_fn_guard")
    m_large_fn.set_scale(20)
    with pytest.raises(NotImplementedError):
        cg.GpuEngineG(m_large_fn, backend=gg._backend.get_backend("metal"), guard=True)


def test_generated_and_gp_oob_observable_int64_sum_matches_cpu():
    """Out-of-table observable A + B with A = B = 1.2e9 must sum in int64 (not wrap int32) on Metal."""
    net = """
begin parameters
    1 k0 1.0
    2 kd 0.01
end parameters
begin functions
    1 rate_ab() k0 * (ObsAB / 1.0e9)
end functions
begin species
    1 A() 1
    2 B() 1
    3 C() 0
end species
begin reactions
    1 0 3 rate_ab
    2 3 0 kd
end reactions
begin groups
    1 ObsAB 1,2
end groups
"""
    m = gg.NetModel(net, "oob_obs_i64")
    m.set_scale(30)
    X = np.tile(np.array([1_200_000_000, 1_200_000_000, 0], dtype=np.int32), (64, 1))
    tau = 5.0
    # GpuEngineG (guard=False -> _metal_small_fn_msl)
    cc = cg.CpuEngineG(m, guard=False).segment(X, 101, tau)
    gm = cg.GpuEngineG(m, backend=gg._backend.get_backend("metal"), guard=False).segment(X, 101, tau)
    assert (cc["events"] > 0).all()
    np.testing.assert_array_equal(gm["X"], cc["X"])
    np.testing.assert_array_equal(gm["events"], cc["events"])
    np.testing.assert_array_equal(gm["max_total"], cc["max_total"])

    # GpuEngineGP (_metal_gp_small_fn_msl)
    R = np.array([[0.0, 0.01], [0.0, 0.02]], dtype=np.float64)
    KT = gp.rate_table(m, R)
    PI = (np.arange(len(X)) % 2).astype(np.int32)
    pc = gp.CpuEngineGP(m, KT).segment(X, PI, 101, tau)
    pm = gp.GpuEngineGP(m, KT, backend=gg._backend.get_backend("metal")).segment(X, PI, 101, tau)
    assert (pc["events"] > 0).all()
    np.testing.assert_array_equal(pm["X"], pc["X"])
    np.testing.assert_array_equal(pm["events"], pc["events"])
    np.testing.assert_array_equal(pm["max_total"], pc["max_total"])


def test_run_metal_inplace_validates_args_and_matches_cpu():
    """run_metal_inplace enforces segment_args checks (chunks, tau, n, shape) and matches CPU."""
    m = gg.load_net("exmisa")
    tau = gg.prepare(m, 120)
    X = gg.tile(m.x0, 64)
    ec = cg.CpuEngineG(m)
    em = cg.GpuEngineG(m, backend=gg._backend.get_backend("metal"))
    dX = em.backend.to_device(X)

    with pytest.raises(ValueError):
        em.run_metal_inplace(dX, 64, 11, tau, chunks=0)
    with pytest.raises(ValueError):
        em.run_metal_inplace(dX, 64, 11, float("nan"), chunks=1)
    with pytest.raises(ValueError):
        em.run_metal_inplace(dX, 64, 11, -1.0, chunks=1)
    with pytest.raises(ValueError):
        em.run_metal_inplace(dX, -1, 11, tau, chunks=1)
    with pytest.raises(ValueError):
        em.run_metal_inplace(dX, 128, 11, tau, chunks=1)

    oc = ec.segment(X, 11, tau, chunks=2)
    om = em.run_metal_inplace(dX, 64, 11, tau, chunks=2)
    em.backend.synchronize()
    np.testing.assert_array_equal(dX.copy_to_host(), oc["X"])
    np.testing.assert_array_equal(om["events"], oc["events"])
    np.testing.assert_array_equal(om["max_total"], oc["max_total"])


def test_generated_metal_schedule_validation_and_warnings():
    """Invalid schedule/refill_k/persistent_blocks raise ValueError; ineffective options warn."""
    m_small = gg.load_net("exmisa")
    tau = gg.prepare(m_small, 120)
    be = gg._backend.get_backend("metal")

    with pytest.raises(ValueError, match="schedule"):
        cg.GpuEngineG(m_small, backend=be, schedule="refil")
    with pytest.raises(ValueError, match="refill_k"):
        cg.GpuEngineG(m_small, backend=be, refill_k=0)
    with pytest.raises(ValueError, match="persistent_blocks"):
        cg.GpuEngineG(m_small, backend=be, persistent_blocks=0)

    # Ineffective options on functional / guarded / large models must emit UserWarning
    m_fn = gg.load_net("toggle2_fn")
    gg.prepare(m_fn, 120)
    with pytest.warns(UserWarning, match="ignoring"):
        cg.GpuEngineG(m_fn, backend=be, gpu_sort=True)
    with pytest.warns(UserWarning, match="ignoring"):
        cg.GpuEngineG(m_small, backend=be, guard=True, schedule="refill")

    # Eligible small non-functional unguarded model runs without warning and matches CPU
    X = gg.tile(m_small.x0, 64)
    oc = cg.CpuEngineG(m_small).segment(X, 31, tau)
    em = cg.GpuEngineG(m_small, backend=be, gpu_sort=True, schedule="refill", refill_k=16)
    om = em.segment(X, 31, tau)
    np.testing.assert_array_equal(om["X"], oc["X"])
    np.testing.assert_array_equal(om["events"], oc["events"])


def test_gpu_engine_gp_bytes_per_walker_includes_order():
    """GpuEngineGP.bytes_per_walker accounts for the int32 ORDER buffer when Metal ordered/slice paths can run."""
    m = gg.load_net("exmisa")
    gg.prepare(m, 120)
    KT = gp.rate_table(m, np.vstack([m.rates, m.rates * 1.2]))
    be = gg._backend.get_backend("metal")
    em_default = gp.GpuEngineGP(m, KT, backend=be)
    em_no_slice = gp.GpuEngineGP(m, KT, backend=be, metal_slice=False)
    assert em_default.bytes_per_walker() == m.ns * 4 + 32
    assert em_no_slice.bytes_per_walker() == m.ns * 4 + 28


def test_generated_ast_pow_dpow_and_soft_f64_transcendentals():
    net = """
begin parameters
  1 k1 1.0
  2 k2 0.2
  3 K 5.0
end parameters
begin functions
  1 hill() k1 * ((ObsA^2.5) / ((K^2.5) + (ObsA^2.5) + 1.0))
  2 pow_neg() k2 * ((ObsB + 1.0)^(-1.25)) * exp(-0.05 * ObsA)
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
    m = gg.NetModel(net, name="gen_fn_pow_exp")
    tau = gg.prepare(m, 120)
    rng = np.random.default_rng(2026)
    X = rng.integers(0, 20, size=(64, 2), dtype=np.int32)
    X[0] = 0
    _poison_pool()
    c = gg.make_engine(m, "generated", "cpu").segment(X, 888, tau * 0.5, chunks=2)
    g = gg.make_engine(m, "generated", "metal").segment(X, 888, tau * 0.5, chunks=2)
    np.testing.assert_array_equal(g["X"], c["X"])
    np.testing.assert_array_equal(g["events"], c["events"])
    np.testing.assert_array_equal(g["max_total"], c["max_total"])


@pytest.mark.parametrize("ns,nr_mass", [(70, 16), (80, 70)])
def test_generated_block_incr_fn_large_ns_and_small_nr(ns, nr_mass):
    lines = ["begin parameters", "  1 k0 0.5", "  2 k1 0.2", "end parameters",
             "begin functions", "  1 f1() k0 * (1.0 + exp(-0.1 * Obs0) + log(Obs1 + 2.0))", "end functions",
             "begin species"]
    for i in range(1, ns + 1):
        lines.append(f"  {i} S{i}() {5 + (i % 4)}")
    lines.append("end species")
    lines.append("begin reactions")
    lines.append("  1 1 2 f1")
    for j in range(2, nr_mass + 2):
        s1 = ((j - 2) % (ns - 1)) + 1
        s2 = s1 + 1
        lines.append(f"  {j} {s1} {s2} k1")
    lines.append("end reactions")
    lines.append("begin groups\n  1 Obs0 1\n  2 Obs1 2\nend groups")
    m = gg.NetModel("\n".join(lines), name=f"syn_fn_{ns}_{nr_mass}")
    tau = gg.prepare(m, 150)
    X = gg.tile(m.x0, 64)
    c = gg.make_engine(m, "generated", "cpu").segment(X, 123, tau)
    g = gg.make_engine(m, "generated", "metal").segment(X, 123, tau)
    np.testing.assert_array_equal(g["X"], c["X"])
    np.testing.assert_array_equal(g["events"], c["events"])


@pytest.mark.parametrize("name", ["exmisa", "erk_activation", "sir_ring_20", "toggle2_fn"])
@pytest.mark.parametrize("reuse_ws", [False, True])
def test_gpu_engine_gp_metal_direct_modes_and_reuse(name, reuse_ws):
    m = gg.load_net(name)
    tau = gg.prepare(m, 200)
    n = 128
    X = gg.tile(m.x0, n)
    rng = np.random.default_rng(77)
    n_sets = 16
    mult = rng.integers(512, 1537, size=(n_sets, m.nr)) / 1024.0
    KT = np.maximum(1, np.round(m.K[None, :] * mult)).astype(np.uint64)
    PI = rng.integers(0, n_sets, size=n, dtype=np.int32)
    ec = gp.CpuEngineGP(m, KT)
    em = gp.GpuEngineGP(m, KT, backend=gg._backend.get_backend("metal"), reuse_workspace=reuse_ws)
    try:
        for step in range(2):
            _poison_pool()
            oc = ec.segment(X, PI, 50 + step, tau, chunks=2)
            om = em.segment(X, PI, 50 + step, tau, chunks=2)
            np.testing.assert_array_equal(om["X"], oc["X"])
            np.testing.assert_array_equal(om["events"], oc["events"])
            np.testing.assert_array_equal(om["max_total"], oc["max_total"])
    finally:
        em.release()
