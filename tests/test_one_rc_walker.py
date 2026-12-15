"""Review of 6 Dec 2026: one reaction-centred walker (network.walk2; CpuEngine is a name for CpuEngine2) and the
dependency graph built on first use.

  - loading a network builds no dependency graph; dp / di read it the first time, as the eager reader built it;
  - CpuEngine gives CpuEngine2's walkers (the pinned lawfuzz p-values in test_lawfuzz_gate.py run through it too).
"""
import numpy as np

import ezgillespz as gg
from ezgillespz import network as nw


def _eager(m):
    """The dependency graph as the reader built it before C4: firing j changes species changed[j]; a reaction reads
    the species of its reactants and of its rate function."""
    changed = [set(int(m.si[p]) for p in range(m.sp[j], m.sp[j + 1]) if m.sv[p] != 0) for j in range(m.nr)]
    users = {}
    for q in range(m.nr):
        for p in range(m.rp[q], m.rp[q + 1]):
            users.setdefault(int(m.ri[p]), set()).add(q)
    return changed, users


def test_dependency_graph_is_built_on_first_use():
    m = gg.load_net("erk_activation")
    assert m._dep is None
    dp, di = m.dp, m.di
    assert m._dep is not None and dp.dtype == np.int32 and di.dtype == np.int32
    assert len(dp) == m.nr + 1 and dp[0] == 0 and dp[-1] == len(di)
    changed, users = _eager(m)
    for j in range(m.nr):
        want = sorted({q for s in changed[j] for q in users.get(s, ())})
        assert set(want) <= set(di[dp[j]:dp[j + 1]].tolist()), j
    assert m.max_dependents == int(np.diff(dp).max()) and m.mean_dependents == len(di) / m.nr


def test_cpu_engine_is_cpu_engine2():
    m = gg.load_net("exmisa")
    tau = gg.prepare(m, 400)
    X = gg.tile(m.x0, 256)
    a = nw.CpuEngine(m, 2).segment(X, 5, tau)
    b = nw.CpuEngine2(m, 6).segment(X, 5, tau)
    assert isinstance(nw.CpuEngine(m), nw.CpuEngine2)
    assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["events"], b["events"])
