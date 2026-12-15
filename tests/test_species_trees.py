"""Partner trees on the species-centred kernel (species-port PR 3; Layout3 / CpuEngine3 / GpuEngine3 heavy=, default
off) and tree gate v3 (tree_gate, gate_decide).

A partner tree changes how a pair is found inside an owner's group, not which: selection descends a 64-ary sum tree over
the owner's pairs in pair order, which is the order the scan visits present partners in, so the walkers with trees are
the walkers without them, draw for draw. The research trunk's evidence: developer's heavy_tree bench and the gate v3
checks (every identity item PASS on the 7 RESULTS.md models and the whole cell).
"""
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import species_kernel as sk

MODELS = ["birth_death", "erk_activation", "Motivating_example", "fceri_ji", "egfr_net"]


def _run(m, heavy, X, seed, tau, chunks=1):
    return sk.CpuEngine3(m, 6, heavy=heavy).segment(X, seed, tau, chunks=chunks, count=True)


def test_default_builds_no_tree():
    m = gg.load_net("fceri_ji")
    gg.prepare(m, 100)
    L = sk.Layout3(m, 6)
    assert L.nheavy == 0 and (L.hb < 0).all()
    assert L.nb == max(1, len(L.bo))                     # B as before: one slot per owner, nothing after it
    assert sk.CpuEngine3(m, 6).L.nheavy == 0


def test_tree_layout():
    m = gg.load_net("fceri_ji")
    gg.prepare(m, 100)
    L = sk.Layout3(m, 6, heavy=1)                         # every owner gets a tree
    npair = np.diff(L.op)
    assert L.nheavy == int((npair > 0).sum()) > 0
    nown = len(L.bo)
    pos = nown
    for o in np.nonzero(L.hb >= 0)[0]:                    # trees follow the B slots, back to back, in species order
        n0 = int(npair[o]); n1 = (n0 + 63) >> 6
        assert L.hb[o] == pos and L.h1[o] == n0 and L.h2[o] == -1
        pos += n0 + n1
    assert L.nb == pos
    # tq maps a partner-side entry (tK) to its pair (pK); pkp is each pair's partner
    for s in range(L.ns):
        for e in range(int(L.tp[s]), int(L.tp[s + 1])):
            k = int(L.tq[e])
            assert L.pkp[k] == s and L.tK[e] == L.pK[k]
    thr = np.full(L.ns, 1 << 62); o = int(np.argmax(npair)); thr[o] = 1
    L1 = sk.Layout3(m, 6, heavy=thr)                      # a per-species threshold array (tree_gate's form)
    assert L1.nheavy == 1 and L1.hb[o] == nown


@pytest.mark.parametrize("name", MODELS)
def test_trees_on_equal_trees_off(name):
    """Walker for walker: X, events, per-reaction counts and the largest total, trees on every owner vs none; the stored
    trees equal a rebuild from the counts (consistent)."""
    m = gg.load_net(name)
    tau = gg.prepare(m, 300)
    X = gg.tile(m.x0, 128)
    a = _run(m, None, X, 7, tau, chunks=2)
    b = _run(m, 1, X, 7, tau, chunks=2)
    assert a["consistent"] and b["consistent"]
    for k in ("X", "events", "counts", "max_total"):
        assert (a[k] == b[k]).all(), k
    assert a["events"].sum() > 0


def test_two_level_tree():
    """An owner with more than 64 x 64 pairs keeps a second tree level; selection through it lands on the same pair."""
    n = 4200                                              # hub H with n partners: H + P_i -> H, and P_i births
    L_ = ["begin parameters", "    1 kb 50.0", "    2 kd 1.0", "    3 kx 0.001", "end parameters", "begin species",
          "    1 H() 30"] + ["    %d P%d() 1" % (i + 2, i) for i in range(n)] + ["end species", "begin reactions"]
    q = 1
    for i in range(n):
        L_.append("    %d 0 %d kb" % (q, i + 2)); q += 1
        L_.append("    %d %d 0 kd" % (q, i + 2)); q += 1
        L_.append("    %d 1,%d 1 kx" % (q, i + 2)); q += 1
    L_ += ["end reactions", "begin groups", "    1 Htot 1", "end groups"]
    m = gg.NetModel("\n".join(L_) + "\n", "hub")
    tau = gg.prepare(m, 50)
    L = sk.Layout3(m, 6, heavy=4097)
    o = int(np.argmax(np.diff(L.op)))
    assert L.nheavy == 1 and L.h2[o] >= 0
    X = gg.tile(m.x0, 16)
    a = _run(m, None, X, 3, tau)
    b = _run(m, 4097, X, 3, tau)
    assert a["consistent"] and b["consistent"]
    assert (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all() and (a["counts"] == b["counts"]).all()


def test_guard_refuses_trees():
    m = gg.load_net("birth_death")
    gg.prepare(m, 100)
    with pytest.raises(ValueError):
        sk.CpuEngine3(m, 6, guard=True, heavy=1)
    with pytest.raises(ValueError):
        sk.CpuEngine3(m, 6, heavy="gate")


def test_gate_decide():
    """gate v3's rule on hand-made owner rows: a clear saving goes to Y, a clear loss to N, no path saving to N0, the
    undecided rest to U by path saving."""
    def row(o, sel, scan, tree, upd=0.0, app=0.0, ntot=100):
        return dict(owner=o, n0=ntot, ntot=ntot, sel=sel, scan=scan, tree=tree, app=app, upd=upd,
                    rebuild=app * ntot, update=upd * 2)
    st = [row(1, 0.5, 400.0, 4.0),                        # big scan, cheap tree: saves ~27 ns/event
          row(2, 0.01, 1.0, 4.0),                         # scan shorter than the descent: no path saving
          row(3, 0.001, 10.0, 4.0, upd=0.9, app=0.5, ntot=1000),   # updates and rebuilds: costs ~17 ns/event
          row(4, 0.02, 30.0, 4.0, upd=0.03)]              # near break-even
    Y, N0, N, U, Tq, dt, ps = sk.gate_decide(st, t_off=100.0)
    assert (Y, N0, N, U) == ([1], [2], [3], [4])
    assert Tq == pytest.approx(100.0 + dt[1])
    assert sk.gate_chain_ks(3) == [0, 1, 2, 3] and sk.gate_chain_ks(40) == [0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 40]
    t = sk.gate_thresholds(5, [1, 3])
    assert list(t == 1) == [False, True, False, True, False]


def test_gate_owner_stats_cpu():
    """The owner statistics are exact expectations over the pilot states; tree_gate(gpu=False) returns a threshold
    array Layout3 takes, and every answer gives the walkers without trees."""
    m = gg.load_net("fceri_ji")
    tau = gg.prepare(m, 200)
    X0 = gg.tile(m.x0, 64)
    pilot = sk.CpuEngine3(m, 6).segment(X0, 5, tau)["X"]
    L0 = sk.Layout3(m, 6)
    st = sk.gate_owner_stats(m, L0, pilot, nmin=8)
    assert st and all(0.0 <= s["sel"] <= 1.0 and s["scan"] >= 0 and (s["tree"] >= 2 or s["sel"] == 0) for s in st)
    thr, info = sk.tree_gate(m, pilot, tau, gpu=False, rounds=2, X=pilot)
    assert thr.shape == (m.ns,) and set(info) >= {"Y", "N0", "N", "U", "pick"}
    a = _run(m, None, pilot, 9, tau / 4)
    b = _run(m, thr, pilot, 9, tau / 4)
    assert (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all()
