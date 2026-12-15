"""netobs (compact kernel): reactions that leave every rate-read observable unchanged skip the factor re-evaluation.
Draft for the package's tests/; check_netobs.py section T runs it
in a copy of the package with netobs applied."""
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import compact_kernel as ck


def _dS(m):
    D = np.zeros((m.nr, m.ns), np.int64)
    for j in range(m.nr):
        for s in m.reactants[j]:
            D[j, s] -= 1
        for s in m.products[j]:
            D[j, s] += 1
    return D


def _engines(m, cls, cap, **kw):
    ck.Common5.NETOBS = True
    on = cls(m, cap, **kw)
    ck.Common5.NETOBS = False
    try:
        off = cls(m, cap, **kw)
    finally:
        ck.Common5.NETOBS = True
    return on, off


def test_rnet_marks_only_reactions_that_leave_every_rate_expression_unchanged():
    m = gg.load_net("fceri_ji_fn")
    tau = gg.prepare(m, 2000)
    e = ck.CpuEngine5(m, ck.capacity_for(m.ns, m.ns))
    r = np.asarray(e._extra[-1])[:m.nr]
    assert r.dtype == np.int32 and set(np.unique(r)) == {0, 1}
    assert (r == 0).sum() > 1000                                  # FceRI: most reactions move a molecule inside the total
    X = e.segment(gg.tile(m.x0, 64), 5, tau)["X"]
    S = np.unique(np.vstack([m.x0[None, :], X]).astype(np.int64), axis=0)
    f0, D = m.function_values(S), _dS(m)
    for j in np.flatnonzero(r == 0):
        for a, b in zip(f0, m.function_values(S + D[j])):
            assert np.array_equal(a, b), j


def test_netobs_on_and_off_give_identical_walkers_cpu():
    m = gg.load_net("fceri_ji_fn")
    tau = gg.prepare(m, 3000)
    X = gg.tile(m.x0, 128)
    cap = ck.capacity_for(m.ns, m.ns)
    for kw in ({}, {"unsigned": False}, {"sort": True}):
        on, off = _engines(m, ck.CpuEngine5, cap, **kw)
        a, b = on.segment(X, 9, tau, 2, count=True), off.segment(X, 9, tau, 2, count=True)
        assert (np.asarray(off._extra[-1]) == 1).all()
        for f in ("X", "events", "max_total", "counts"):
            assert np.array_equal(a[f], b[f]), (kw, f)


def test_netobs_gpu_equals_cpu():
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda
    if CUDA_IMPORT_ERROR is not None or not cuda.is_available():
        pytest.skip("no CUDA GPU")
    m = gg.load_net("fceri_ji_fn")
    tau = gg.prepare(m, 3000)
    X = gg.tile(m.x0, 256)
    cap = ck.capacity_for(m.ns, m.ns)
    c = ck.CpuEngine5(m, cap, unsigned=False).segment(X, 4, tau, 2)
    for kw in ({}, {"layout": "core"}):
        on, off = _engines(m, ck.GpuEngine5, cap, **kw)
        g, h = on.segment(X, 4, tau, 2), off.segment(X, 4, tau, 2)
        for f in ("X", "events", "max_total"):
            assert np.array_equal(c[f], g[f]), (kw, f)
            assert np.array_equal(g[f], h[f]), (kw, f)
