"""The generated walker's exact wrap guard (codegen_kernel guard=True, default off; KNOWN_ISSUES #35).

Without the guard the walker flags OVERFLOW when the total reaches 2^62 provided no propensity term or running sum
reaches 2^64 (hypothesis H2); a term that wraps passes unflagged. With guard=True it flags iff the true total reaches
2^62 or a count reaches 2^31 (the count line checks its condition (C)), and walkers that
are not flagged are the unguarded walker's bit for bit. The wrap cases are the prototype's check (wrapguard 3,
desktop RTX 5070 Ti, 94 PASS / 0 FAIL); the unguarded walker is their negative control.
"""
import types

import numba as nb
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import codegen_kernel as cg, species_kernel as sk

LIM, W64, LIM1 = 1 << 62, 1 << 64, (1 << 62) - 1


def toy(K, reactants, stoich, ns=1):
    """A constant-rate model at scale 0 in the shape codegen_kernel reads (K are the fixed-point constants)."""
    m = types.SimpleNamespace()
    m.ns, m.nr = ns, len(K)
    m.reactants = [list(r) for r in reactants]
    m.rfun = np.full(m.nr, -1)
    sp, si, sv = [0], [], []
    for ch in stoich:
        for s, v in ch:
            si.append(s); sv.append(v)
        sp.append(len(si))
    m.sp, m.si, m.sv = np.array(sp), np.array(si, dtype=np.int64), np.array(sv, dtype=np.int64)
    m.has_functions = False
    m.K = np.array(K, dtype=np.uint64)
    m.scale_bits, m.fscale = 0, 1.0
    m.FT = np.zeros((1, 1))
    return m


def flagged(m, x0, guard, tau, counts=True, n=64):
    """How many of n walkers from x0 end with OVERFLOW."""
    w = nb.njit(error_model="numpy")(cg.make_walker(m, guard=guard, counts=counts))
    X = np.tile(np.asarray(x0, np.int32), (n, 1))
    out = 0
    for i in range(n):
        _, e, _ = w(X, i, np.uint64((0x9E3779B97F4A7C15 * (i + 1)) % W64), tau, m.FT)
        out += e == sk.OVERFLOW
    return int(out)


ONE_X = [[(0, -1)], [(0, -1)]]
t21 = 1 << 21
CASES = [
    # (label, model, x0, tau, flagged by the guard (of 64), flagged without it (of 64), or None: not asserted)
    ("term wrap: 0 -> X, 3X -> 2X at K 3.5e18 from x 2",
     toy([1, 3_500_000_000_000_000_000], [[], [0, 0, 0]], [[(0, 1)], [(0, -1)]]), [2], 20.0, 64, 0),
    ("sum wraps to exactly 0: four 0 -> X at 2^62 (unguarded: tot 0, stops as if absorbed)",
     toy([LIM] * 4, [[]] * 4, [[(0, 1)]] * 4), [0], 1e-16, 64, 0),
    ("term wraps to exactly 0: X -> 0, K 2^40, x 2^24",
     toy([1 << 40], [[0]], [[(0, -1)]]), [1 << 24], 1.0, 64, 0),
    ("boundary: term exactly 2^62 - 1 does not flag",
     toy([LIM1 // 3], [[0]], [[(0, -1)]]), [3], 1.0, 0, 0),
    ("boundary: term 4 K >= 2^62 flags (no wrap: both flag)",
     toy([LIM1 // 3], [[0]], [[(0, -1)]]), [4], 1.0, 64, 64),
    ("order 3 over two species, x1 0 -> 1: the term passes 2^62",
     toy([1, 1 << 61], [[], [0, 0, 1]], [[(1, 1)], [(0, -1)]], ns=2), [1 << 20, 0], 20.0, 64, None),
    ("order 3 over two species, x1 stays 0: a wrapped partial times 0 does not flag",
     toy([1, 1 << 61], [[0], [0, 0, 1]], ONE_X, ns=2), [1 << 20, 0], 20.0, 0, None),
    ("order 4, 2A + 2B (fallback), x1 1 -> 2",
     toy([1, 1 << 40], [[], [0, 0, 1, 1]], [[(1, 1)], [(0, -1)]], ns=2), [1 << 20, 1], 20.0, 64, None),
    ("order 4, 2A + 2B, x1 stays 1: does not flag",
     toy([1, 1 << 40], [[0], [0, 0, 1, 1]], ONE_X, ns=2), [1 << 20, 1], 20.0, 0, None),
    ("gate G1: A+B+C+D at (2^21, 2^21, 2^21, 0): true term 0, does not flag",
     toy([1, 1], [[0], [0, 1, 2, 3]], ONE_X, ns=4), [t21, t21, t21, 0], 1.0, 0, None),
    ("gate G1 control: x3 = 1, term 2^63",
     toy([1, 1], [[0], [0, 1, 2, 3]], ONE_X, ns=4), [t21, t21, t21, 1], 1.0, 64, None),
    ("two m >= 3 species, 3A + 3B at (2642247, 3): (x_A)_3 wraps, the first test must survive (KNOWN_ISSUES #47)",
     toy([1, 1], [[1], [0, 0, 0, 1, 1, 1]], [[(1, -1)], [(1, -1)]], ns=2), [2642247, 3], 1e-30, 64, None),
    ("two m >= 3 species, mirrored order (3, 2642247): flags",
     toy([1, 1], [[1], [0, 0, 0, 1, 1, 1]], [[(1, -1)], [(1, -1)]], ns=2), [3, 2642247], 1e-30, 64, None),
    ("two m >= 3 species, x_B = 2: true term 0, does not flag",
     toy([1, 1], [[1], [0, 0, 0, 1, 1, 1]], [[(1, -1)], [(1, -1)]], ns=2), [2642247, 2], 1e-30, 0, None),
    ("count line: 0 -> X from 2^31 - 3 passes 2^31 - 1 within the segment",
     toy([1], [[]], [[(0, 1)]]), [(1 << 31) - 3], 20.0, 64, 0),
    ("count line control: x 2^31 - 1, no event",
     toy([1], [[]], [[(0, 1)]]), [(1 << 31) - 1], 1e-16, 0, 0),
]


@pytest.mark.parametrize("label,m,x0,tau,want,want_off", CASES, ids=[c[0][:40] for c in CASES])
def test_wrap_cases(label, m, x0, tau, want, want_off):
    assert flagged(m, x0, True, tau) == want, label
    if want_off is not None:                       # the unguarded walker: what H2 means (KNOWN_ISSUES #35)
        assert flagged(m, x0, False, tau) == want_off, label


def test_count_line_off():
    """counts=False drops the count line: the count passes 2^31 - 1 unflagged (condition (C) is then a hypothesis)."""
    m = toy([1], [[]], [[(0, 1)]])
    assert flagged(m, [(1 << 31) - 3], True, 20.0, counts=False) == 0


F3A = """begin parameters
    1 kz %s
    2 kc 1.0
end parameters
begin functions
    1 fz() kz*(1+0*Btot)
end functions
begin species
    1 A() 1073741824
    2 B() 1
    3 C() 0
end species
begin reactions
    1 0 3 kc
    2 1,1,1 1,1 fz
end reactions
begin groups
    1 Btot 2
end groups
"""


@pytest.mark.parametrize("kz,want", [("0.0", 0), ("1.0", 64)])
def test_functional_fallback_gate(kz, want):
    """Gate G2: a functional channel of order 3 at x 2^30 flags only if its rate is not 0."""
    m = gg.NetModel(F3A % kz, "f3a")
    m.set_scale(0)
    assert flagged(m, [1 << 30, 1, 0], True, 20.0) == want


@pytest.mark.parametrize("name", ["birth_death", "exmisa", "schlogl", "erk_activation", "toggle2_fn", "schlogl_fn"])
def test_guarded_equals_unguarded(name):
    """No walker is flagged on the packaged models, and every walker is the unguarded walker's (both count-line arms)."""
    m = gg.load_net(name)
    tau = gg.prepare(m, 300)
    X = gg.tile(m.x0, 128)
    a = cg.CpuEngineG(m).segment(X, 9, tau)
    for counts in (True, False):
        b = cg.CpuEngineG(m, guard=True, counts=counts).segment(X, 9, tau)
        assert (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all(), (name, counts)
        assert (a["max_total"] == b["max_total"]).all() and (b["events"] >= 0).all(), (name, counts)


def test_default_is_off_and_source_unchanged():
    m = gg.load_net("exmisa")
    gg.prepare(m, 300)
    plain = cg.walker_source(m)
    assert plain == cg.walker_source(m, guard=False) and "h |=" not in plain
    assert "if h >= LIMIT:" in cg.walker_source(m, guard=True)
    assert cg.CpuEngineG(m).guard is False
    assert gg.make_engine(m, "generated", "cpu", guard=True).guard is True
    assert cg._key(m, "stored", "cpu") != cg._key(m, "stored", "cpu", guard=True)


def test_twopass_refused():
    m = gg.load_net("birth_death")
    gg.prepare(m, 300)
    with pytest.raises(NotImplementedError):
        cg.walker_source(m, "twopass", guard=True)
