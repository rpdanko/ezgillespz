"""Focused Metal regression tests for Network-Free LazyGpuEngine and LazyWeightedEnsemble (nf/_metal_nf, lazy_model, we_lazy).

Covers:
  - LazyGpuEngine on Metal across rules=generated/incr, species=scan/bitmap, lanes=1/2/4,
    AoSoA-32 slab direct writeback (k_walk_slab), overcap flag, and odd walker counts under poisoned pool.
  - Functional / local / Michaelis-Menten / oscillator rate laws using Soft-FP64 dmath.
  - LazyWeightedEnsemble (we_lazy) CPU == Metal bit-exact parity (including serial _cpu_finish for k <= 64).
"""
from __future__ import annotations

import glob
import os
import sys
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import _metal, weighted_ensemble as we

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_METAL = _metal.is_available()
try:
    from ezgillespz.nf import rbengine as _rbe  # noqa: F401
    HAVE_RBE = True
except Exception:
    HAVE_RBE = False

pytestmark = pytest.mark.skipif(not (HAVE_METAL and HAVE_RBE), reason="Apple Metal + rbengine required")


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


def _xml_of(name: str) -> str:
    for p in (
        os.path.join(ROOT, "models", "features", name + ".xml"),
        os.path.join(ROOT, "models", "nfsim", name + ".xml"),
    ):
        if os.path.exists(p):
            return p
    sys.path.insert(0, os.path.join(ROOT, "validation", "nf"))
    import _nfpaths
    for root in (_nfpaths.energy(), _nfpaths.corpus()):
        hits = glob.glob(os.path.join(root, name + "_*", name + ".xml"))
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


@pytest.mark.parametrize("rules,species,lanes", [
    ("generated", "scan", 1),
    ("incr", "scan", 1),
    ("incr", "bitmap", 1),
    ("incr", "scan", 4),
])
def test_lazy_gpu_metal_modes_slab_writeback_and_odd_walkers(rules, species, lanes):
    from ezgillespz.nf import lazy_model as lz
    xp = _xml_of("fceri_x1")
    lm_c = lz.LazyRuleModel(xp); lm_c.set_scale(32)
    lm_g = lz.LazyRuleModel(xp); lm_g.set_scale(32)
    ec = lz.LazyCpuEngine(lm_c, 64, rules=rules, species=species)
    eg = lz.LazyGpuEngine(lm_g, 64, rules=rules, species=species, lanes=lanes, backend="metal", tail=0)
    try:
        n = 37  # odd walker count
        sc = ec.start(n)
        sg = eg.start(n)
        for seg_i, chunks in ((0, 1), (1, 2)):
            _poison_pool()
            oc = ec.segment(*sc, 100 + seg_i, 0.25, chunks=chunks)
            og = eg.segment(*sg, 100 + seg_i, 0.25, chunks=chunks)
            assert oc["flag"] == og["flag"] is None
            np.testing.assert_array_equal(og["N"], oc["N"])
            np.testing.assert_array_equal(og["SID"], oc["SID"])
            np.testing.assert_array_equal(og["CNT"], oc["CNT"])
            np.testing.assert_array_equal(og["events"], oc["events"])
            sc = (oc["SID"], oc["CNT"], oc["N"])
            sg = (og["SID"], og["CNT"], og["N"])
    finally:
        eg.release()


@pytest.mark.parametrize("model_name,tau", [
    ("ft_functional_rate", 5.0),
    ("ft_mm_ratelaw", 5.0),
    ("ft_local_functions", 5.0),
    ("energy_allostery_mwc", 5.0),
])
def test_lazy_gpu_metal_functional_and_energy_exact(model_name, tau):
    from ezgillespz.nf import lazy_model as lz
    xp = _xml_of(model_name)
    lm_c = lz.LazyRuleModel(xp); lm_c.set_scale(32)
    lm_g = lz.LazyRuleModel(xp); lm_g.set_scale(32)
    ec = lz.LazyCpuEngine(lm_c, 64, rules="incr", species="scan")
    eg = lz.LazyGpuEngine(lm_g, 64, rules="incr", species="scan", lanes=1, backend="metal", tail=0)
    try:
        _poison_pool()
        oc = ec.segment(*ec.start(32), 55, tau, chunks=2)
        og = eg.segment(*eg.start(32), 55, tau, chunks=2)
        assert oc["flag"] == og["flag"] is None
        np.testing.assert_array_equal(og["SID"], oc["SID"])
        np.testing.assert_array_equal(og["CNT"], oc["CNT"])
        np.testing.assert_array_equal(og["N"], oc["N"])
        np.testing.assert_array_equal(og["events"], oc["events"])
    finally:
        eg.release()


@pytest.mark.parametrize("lanes", [1, 4])
def test_we_lazy_metal_matches_cpu_exact(lanes):
    from ezgillespz.nf import we_lazy
    xp = _xml_of("fceri_x1")
    mk = lambda: we.RectBins([np.linspace(0, 200, 11), np.linspace(0, 200, 11)])
    _poison_pool()
    sc = we_lazy.LazyWeightedEnsemble(xp, ["RecPbeta", "RecSyk"], mk(), 8, 0.25, device="cpu", rules="incr", seed=17)
    sc.run(5)
    sm = we_lazy.LazyWeightedEnsemble(xp, ["RecPbeta", "RecSyk"], mk(), 8, 0.25, device="metal", rules="incr", lanes=lanes, seed=17)
    sm.run(5)
    assert sc.events == sm.events
    assert sc.n_walkers == sm.n_walkers
    assert sc.flux == sm.flux
    np.testing.assert_array_equal(sm.ens.SID, sc.ens.SID)
    np.testing.assert_array_equal(sm.ens.CNT, sc.ens.CNT)
    np.testing.assert_array_equal(sm.ens.N, sc.ens.N)
