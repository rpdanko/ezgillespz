"""Focused Metal regression tests for GpuEngine2 (reaction-centred, network.py) and GpuEngineR (rule-level).

Covers:
  - GpuEngine2 direct MSL, 2-level bitmap (BM2L), reg32 pmode (incl. nwords32 > 32 and 33<=ns<=64, nr>128
    no p1 variable shadowing), multi-empty zero-registers, and poisoned-pool parity.
  - GpuEngineR direct MSL AoSoA-32 high-water-mark `n_hi`, H32/Fibonacci SLOT, adaptive incr_b,
    word-major BM, parallel _unpack_slots_numba, and chained segment_slots() with non-zero sentinel tails.
"""
from __future__ import annotations

import os
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _metal, rule_kernel as rk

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


@pytest.mark.parametrize("name", ["exmisa", "erk_activation", "fceri_ji", "egfr_net", "multisite_phos", "fceri_gamma"])
def test_reaction_centred_metal_direct_bm2l_exact(name):
    m = gg.load_net(name)
    tau = gg.prepare(m, 200)
    X = gg.tile(m.x0, 64)
    _poison_pool()
    c = gg.make_engine(m, "reaction-centred", "cpu").segment(X, 42, tau, chunks=2)
    g = gg.make_engine(m, "reaction-centred", "metal").segment(X, 42, tau, chunks=2)
    np.testing.assert_array_equal(g["X"], c["X"])
    np.testing.assert_array_equal(g["events"], c["events"])
    np.testing.assert_array_equal(g["max_total"], c["max_total"])


def test_rc2_reg32_nwords2_no_p1_shadowing():
    ns, nr = 40, 160
    lines = ["begin parameters", "  1 k1 0.5", "end parameters", "begin species"]
    for i in range(1, ns + 1):
        lines.append(f"  {i} S{i}() {5 if i % 2 == 0 else 3}")
    lines.append("end species")
    lines.append("begin reactions")
    for j in range(1, nr + 1):
        s1 = ((j - 1) % ns) + 1
        s2 = (j % ns) + 1
        lines.append(f"  {j} {s1} {s2} k1")
    lines.append("end reactions")
    m = gg.NetModel("\n".join(lines), name="rc2_p1_shadow")
    tau = gg.prepare(m, 150)
    X = gg.tile(m.x0, 64)
    c = gg.make_engine(m, "reaction-centred", "cpu").segment(X, 17, tau)
    g = gg.make_engine(m, "reaction-centred", "metal").segment(X, 17, tau)
    np.testing.assert_array_equal(g["X"], c["X"])
    np.testing.assert_array_equal(g["events"], c["events"])


@pytest.mark.parametrize("model_name,C,tau", [("egfr", 64, 0.01), ("fceri", 128, 0.05)])
@pytest.mark.parametrize("rules,species", [("generated", "scan"), ("incr", "bitmap")])
@pytest.mark.parametrize("reuse_ws", [False, True])
def test_gpu_engine_r_metal_aosoa_nhi_and_chained_slots(model_name, C, tau, rules, species, reuse_ws):
    rm = rk.RuleModel.load(os.path.join(ROOT, "models", "rules"), model_name)
    rk.choose_scale(rm, tau)
    m = rm.net
    n = 48
    X = gg.tile(m.x0, n)
    ec = rk.CpuEngineR(rm, C=C, rules=rules, species=species)
    em = rk.GpuEngineR(rm, C=C, rules=rules, species=species, reuse_workspace=reuse_ws)
    try:
        _poison_pool()
        oc = ec.segment(X, 31, tau, chunks=2)
        om = em.segment(X, 31, tau, chunks=2)
        np.testing.assert_array_equal(om["X"], oc["X"])
        np.testing.assert_array_equal(om["SID"], oc["SID"])
        np.testing.assert_array_equal(om["CNT"], oc["CNT"])
        np.testing.assert_array_equal(om["N"], oc["N"])
        np.testing.assert_array_equal(om["events"], oc["events"])

        # Chained segment_slots with non-zero sentinel tail under poisoned pool
        sid_c, cnt_c, n_c = oc["SID"].copy(), oc["CNT"].copy(), oc["N"].copy()
        for wi in range(n):
            sid_c[wi, n_c[wi]:] = 0x555
            cnt_c[wi, n_c[wi]:] = 0x777
        sid_m, cnt_m, n_m = sid_c.copy(), cnt_c.copy(), n_c.copy()
        for step in range(2):
            _poison_pool()
            oc2 = ec.segment_slots(sid_c, cnt_c, n_c, 100 + step, tau, chunks=2, count=(step == 1))
            om2 = em.segment_slots(sid_m, cnt_m, n_m, 100 + step, tau, chunks=2, count=(step == 1))
            np.testing.assert_array_equal(om2["SID"], oc2["SID"])
            np.testing.assert_array_equal(om2["CNT"], oc2["CNT"])
            np.testing.assert_array_equal(om2["N"], oc2["N"])
            np.testing.assert_array_equal(om2["events"], oc2["events"])
            if step == 1:
                np.testing.assert_array_equal(om2["counts"], oc2["counts"])
            sid_c, cnt_c, n_c = oc2["SID"], oc2["CNT"], oc2["N"]
            sid_m, cnt_m, n_m = om2["SID"], om2["CNT"], om2["N"]
    finally:
        em.release()
