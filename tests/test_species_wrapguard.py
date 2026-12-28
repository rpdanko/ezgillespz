"""The species-centred kernel's exact wrap guard (species_kernel CpuEngine3 / GpuEngine3 guard=True, default off;
KNOWN_ISSUES #35).

The species kernel keeps its total as a sum tree updated by deltas, so the OVERFLOW test (total >= 2^62) can read a
wrapped value. With guard=True (ezgillespz._species_guard) a walker flags
OVERFLOW iff its true total reaches 2^62, or a count reaches 2^31 with counts=True; walkers that are not flagged are
the unguarded walker's bit for bit and their tree is exact. The named cases are the prototype's check
(species_wrapguard 1.1, desktop RTX 5070 Ti at c5719a9: 48 PASS / 0 FAIL); the oracle is the exact total in Python
integers on the final states, and the unguarded kernel is the negative control.
"""
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import species_kernel as sk, _species_guard as sg

LIM = 1 << 62


def toy_net(x0, reactions):
    """A network at scale 0 with exact integer constants: reactions [(reactants, products, K)] (species indices)."""
    L = ["begin parameters"] + ["    %d k%d %r" % (q + 1, q, float(K)) for q, (_, _, K) in enumerate(reactions)]
    L += ["end parameters", "begin species"] + ["    %d S%d() %d" % (s + 1, s, x) for s, x in enumerate(x0)]
    L += ["end species", "begin reactions"]
    for q, (r, p, K) in enumerate(reactions):
        L.append("    %d %s %s k%d" % (q + 1, ",".join(str(s + 1) for s in r) or "0", ",".join(str(s + 1) for s in p) or "0", q))
    L += ["end reactions", "begin groups", "    1 S0tot 1", "end groups"]
    m = gg.NetModel("\n".join(L) + "\n", "toy")
    m.set_scale(0)
    for q, (_, _, K) in enumerate(reactions):            # exact constants (a float parameter cannot hold 2^61 + 12345)
        m.K[q] = np.uint64(K)
    return m


def t_exact(m, x):
    """sum_q K_q prod over reactants (x_s - multiplicity so far), in Python integers (the kernel's mass action)."""
    tot = 0
    for q, rs in enumerate(m.reactants):
        a, seen = int(m.K[q]), {}
        for s in rs:
            k = seen.get(s, 0)
            a *= max(int(x[s]) - k, 0)
            seen[s] = k + 1
        tot += a
    return tot


def judge(m, out, counts=True):
    """(early, missed_or_wrong, flagged) by the oracle on the final states: a flag without a true total >= 2^62 (or a
    count at 2^31 - 1) is EARLY; an unflagged walker with a total >= 2^62, or whose tree is not the rebuild, is MISSED."""
    X, ev = out["X"], out["events"]
    early = bad = fl = 0
    rb = sk.CpuEngine3(m)
    rb.L = sk.Layout3(m, 6, compact=False)       # the guard's layout (a B entry and a leaf per species), unguarded init
    for w in range(len(X)):
        big = t_exact(m, X[w]) >= LIM or (counts and int(X[w].max()) >= (1 << 31) - 1) or int(X[w].min()) < 0
        if ev[w] < 0:
            fl += 1
            early += not big
        else:
            ok = t_exact(m, X[w]) < LIM
            if ok and "W" in out:
                P2, B2, W2 = rb.rebuild(X[w:w + 1])
                pres = X[w] > 0
                ok = bool((out["P"][w] == P2[0]).all() and (out["W"][w] == W2[0]).all() and (out["B"][w][pres] == B2[0][pres]).all())
            bad += not ok
    return early, bad, fl


def same(a, b):
    return all(np.array_equal(a[k], b[k]) for k in ("X", "events", "max_total"))


K2 = (1 << 61) + 12345
CASES = [
    # label, x0, reactions, tau, expect: "none" (no flag, = the unguarded kernel), "all" (64 of 64, none early),
    # "flags" (some, none early, none missed), "early" (the S1 negative control must flag early)
    ("demo K1 7.68e17: 6 K1 < 2^62, must not flag", [2],
     [([], [0], 1), ([0, 0, 0], [0, 0], 768000000000000000)], 20.0, "none", True),
    ("demo K1 3.5e18: 6 K1 = 4.55 x 2^62 wraps, must flag", [2],
     [([], [0], 1), ([0, 0, 0], [0, 0], 3500000000000000000)], 20.0, "all", True),
    ("Prop. 5: partners at K 2^61+12345, increase listed first (S1: no flag)", [1, 0, 1],
     [([0, 1], [0, 2], K2), ([0, 2], [0, 1], K2)], 8.0 / K2, "none", True),
    ("Prop. 5 without S1: early flags (negative control)", [1, 0, 1],
     [([0, 1], [0, 2], K2), ([0, 2], [0, 1], K2)], 8.0 / K2, "early", False),
    ("pair term wraps at appearance: K x_B = 2^64 + 2^23", [0, 1 << 23],
     [([], [0], 1), ([0, 1], [1], (1 << 41) + 1)], 5.0, "flags", True),
    ("partner-pass increase wraps: x_A K = 2^64 + 2^24", [1 << 24, 0, 0],
     [([0, 1], [0], (1 << 40) + 1), ([], [1], 1)], 5.0, "flags", True),
    ("partner-pass increase crosses 2^62 without a wrap", [1, 1, 0],
     [([0, 1], [0, 1, 2], (1 << 61) + 1), ([], [1], (1 << 61) - 10)], 6.0 / LIM, "flags", True),
    ("homodimer leaf crosses 2^62", [1447],
     [([], [0], 1 << 61), ([0, 0], [0], 1 << 40)], 6.0 / LIM, "flags", True),
    ("nine 0 -> X at 2^61: Zc wraps, flagged at init (S5)", [0],
     [([], [0], 1 << 61)] * 9, 1e-18, "refused", True),          # refused at set_scale since sweep 1 Dec K7
    ("count line: 0 -> X from 2^31 - 3 must flag (C)", [(1 << 31) - 3], [([], [0], 1)], 20.0, "all", True),
]


@pytest.mark.parametrize("label,x0,reacts,tau,expect,s1", CASES, ids=[c[0][:40] for c in CASES])
def test_wrap_cases(label, x0, reacts, tau, expect, s1):
    if expect == "refused":                          # the zero-order sum alone reaches 2^62: no walker runs
        with pytest.raises(OverflowError, match="zero-order"):
            toy_net(x0, reacts)
        return
    m = toy_net(x0, reacts)
    X = np.tile(np.asarray(x0, np.int32), (64, 1))
    eng = sk.CpuEngine3(m, guard=True)
    if not s1:
        eng.LS = sg.Layout3S(m, 6, s1=False)           # the reaction's own order
    o = eng.segment(X, 5, tau)
    early, bad, fl = judge(m, o)
    if expect == "none":
        assert fl == 0 and bad == 0 and same(o, sk.CpuEngine3(m).segment(X, 5, tau)), label
    elif expect == "all":
        assert fl == 64 and early == 0 and bad == 0, label
        assert (o["events"] == sk.OVERFLOW).all(), label
    elif expect == "early":
        assert early > 0, label
    else:
        assert fl > 0 and early == 0 and bad == 0, label


def test_unguarded_misses_the_wrap():
    """The hole the guard closes (KNOWN_ISSUES #35): the unguarded kernel does not flag the demo at K1 = 3.5e18."""
    m = toy_net([2], [([], [0], 1), ([0, 0, 0], [0, 0], 3500000000000000000)])
    X = np.tile(np.asarray([2], np.int32), (64, 1))
    assert int((sk.CpuEngine3(m).segment(X, 5, 20.0)["events"] < 0).sum()) < 64


def test_count_line_off():
    """counts=False drops the count line: the count passes 2^31 - 1 unflagged (condition (C) is then a hypothesis)."""
    m = toy_net([(1 << 31) - 3], [([], [0], 1)])
    X = np.tile(np.asarray([(1 << 31) - 3], np.int32), (8, 1))
    assert (sk.CpuEngine3(m, guard=True, counts=False).segment(X, 5, 20.0)["events"] >= 0).all()


@pytest.mark.parametrize("name", ["birth_death", "schlogl", "exmisa", "erk_activation", "growing_cell", "sir_ring_20",
                                  "Motivating_example", "fceri_ji"])
def test_guarded_equals_unguarded(name):
    """No walker is flagged on the packaged models, and every walker is the unguarded kernel's (both count-line arms)."""
    m = gg.load_net(name)
    tau = gg.prepare(m, 300)
    X = gg.tile(m.x0, 64)
    a = sk.CpuEngine3(m).segment(X, 1234, tau)
    for counts in (True, False):
        b = sk.CpuEngine3(m, guard=True, counts=counts).segment(X, 1234, tau)
        assert same(a, b) and b["consistent"] and (b["events"] >= 0).all(), (name, counts)
    assert a["events"].sum() > 0


def test_default_is_off_and_make_engine_passes_it():
    m = gg.load_net("schlogl")
    tau = gg.prepare(m, 300)
    X = gg.tile(m.x0, 32)
    e = sk.CpuEngine3(m)
    assert e.guard is False and not hasattr(e, "LS")
    g = gg.make_engine(m, "species-centred", "cpu", guard=True)
    assert g.guard is True
    assert same(e.segment(X, 3, tau), g.segment(X, 3, tau))


def portable(m, counts=True):
    """CpuEngine3(guard=True) on the portable build of the same source (cpu_kernels3g(fast=False))."""
    e = sk.CpuEngine3(m, guard=True, counts=counts)
    e._init, e._walk = sg.cpu_kernels3g(counts, fast=False)
    return e


def same_all(a, b):
    """Every array the two segments return: states, events, flags and the trees, flagged walkers included."""
    return all(np.array_equal(a[k], b[k]) for k in ("X", "events", "max_total", "W", "P", "B") if k in a)


@pytest.mark.parametrize("name", ["schlogl", "erk_activation", "sir_ring_20", "fceri_ji"])
def test_fast_build_is_the_portable_build(name):
    """The guarded CPU walker built with native popcount / high multiply, unsigned indices and NRT off is the walker of
    the portable build, bit for bit; another seed is not (the comparison can fail)."""
    m = gg.load_net(name)
    tau = gg.prepare(m, 300)
    X = gg.tile(m.x0, 64)
    a = sk.CpuEngine3(m, guard=True).segment(X, 77, tau)
    assert a["events"].sum() > 0 and same_all(a, portable(m).segment(X, 77, tau))
    assert not same_all(a, portable(m).segment(X, 78, tau))


@pytest.mark.parametrize("case", [c for c in CASES if c[4] in ("none", "all", "flags")], ids=lambda c: c[0][:40])
def test_fast_build_flags_the_same_walkers(case):
    """On the wrap cases too: the same flags at the same event, for flagged and unflagged walkers alike."""
    _, x0, reacts, tau, _, _ = case
    m = toy_net(x0, reacts)
    X = np.tile(np.asarray(x0, np.int32), (64, 1))
    assert same_all(sk.CpuEngine3(m, guard=True).segment(X, 5, tau), portable(m).segment(X, 5, tau))
