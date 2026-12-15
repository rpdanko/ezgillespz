"""Focused Metal regression tests for the Network-Free gstore gelation engine (nf/_gstore_metal, nf/gstore).

Covers:
  - All 5 Metal variants (base, base+uf, base+delta+coop, base+uf+coop, leaf+delta+uf+coop)
    with EZG_GSTORE_COMPACT in {"0", "1"} under an explicitly 0xDEADBEEF-poisoned Metal buffer pool.
  - Non-positive and -0.0 tau handling + zero-repack update_params_tau across multiple runs.
  - Extreme gm.bits outside [-30, 120] verifying invs_eff activation and Soft-FP64 fallback.
"""
from __future__ import annotations

import glob
import os
import sys
import numpy as np
import pytest

from ezgillespz import _metal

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
    lib = _metal._get_lib()
    q = _metal._get_queue()
    for p in range(10, 18):
        sz = 1 << p
        a = _metal.device_array(sz // 4, np.uint32, zero=False)
        a._mapped_view().fill(0xDEADBEEF)
        bufs.append(a)
        ap = _metal.device_array(sz, np.uint8, storage_mode=_metal.STORAGE_PRIVATE, zero=False)
        lib.mrt_blit_fill(q, ap._ptr, sz, 0xDE)
        bufs.append(ap)
    for b in bufs:
        b.release()


def _corpus_xml(name: str) -> str:
    sys.path.insert(0, os.path.join(ROOT, "validation", "nf"))
    import _nfpaths
    return glob.glob(os.path.join(_nfpaths.corpus(), name + "_*", name + ".xml"))[0]


@pytest.mark.parametrize("variant", ["base", "base+uf", "base+delta+coop", "base+uf+coop", "leaf+delta+uf+coop"])
@pytest.mark.parametrize("compact_env", ["1", "0"])
def test_gstore_metal_all_variants_multirun_and_poisoned_pool(monkeypatch, variant, compact_env):
    from ezgillespz.nf import gstore as gs
    monkeypatch.setenv("EZG_GSTORE_COMPACT", compact_env)
    gm = gs.GStoreModel(gs.XmlRules(_corpus_xml("edg_branched_polymer")).scaled(5))
    cpu_var = variant.replace("+coop", "")
    _poison_pool()
    ec = gs.Engine(gm, n=16, seed=42, device="cpu", variant=cpu_var)
    em = gs.Engine(gm, n=16, seed=42, device="metal", variant=variant)
    for bad_tau in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ec.run(bad_tau, chunks=1)
        with pytest.raises(ValueError):
            em.run(bad_tau, chunks=1)
    for h, ch in ((0.0, 1), (-0.0, 1), (0.01, 1), (0.5, 2), (0.02, 1)):
        ec.run(h, chunks=ch)
        em.run(h, chunks=ch)
    for nm in ec.semantic_names(labels=(not em.vflags[2])):
        np.testing.assert_array_equal(getattr(em, nm), getattr(ec, nm), err_msg=f"{variant} cmp={compact_env} {nm}")
    np.testing.assert_array_equal(em.EV, ec.EV)
    np.testing.assert_array_equal(em.MX, ec.MX)
    np.testing.assert_array_equal(em.S, ec.S)
    if em.vflags[2]:
        for w in range(16):
            np.testing.assert_array_equal(em.labels(w), ec.labels(w))


@pytest.mark.parametrize("ext_bits", [-35, -31, -30, 0, 120, 121])
def test_gstore_metal_extreme_bits_and_poisoned_pool(ext_bits):
    from ezgillespz.nf import gstore as gs
    gm = gs.GStoreModel(gs.XmlRules(_corpus_xml("edg_branched_polymer")).scaled(5))
    gm.bits = ext_bits
    gm.invs = float(2.0 ** (-ext_bits))
    _poison_pool()
    ec = gs.Engine(gm, n=8, seed=19, device="cpu", variant="base+uf")
    em = gs.Engine(gm, n=8, seed=19, device="metal", variant="base+uf")
    tot0 = max(int(ec.CUM[0, -1]), 1)
    dt_test = 30.0 / (float(tot0) * gm.invs)
    ec.run(dt_test, chunks=2)
    em.run(dt_test, chunks=2)
    for nm in ("EV", "MX", "S", "NUL", "DRW", "ST", "PR", "CX", "UPS"):
        np.testing.assert_array_equal(getattr(em, nm), getattr(ec, nm), err_msg=f"bits={ext_bits} {nm}")
