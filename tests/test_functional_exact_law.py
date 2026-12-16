"""Audit 1 Dec T2: functional rate laws against exact laws, in pytest (validation/fn_validate.py is outside CI; #46 came
from that gap). Each model is a small chain whose exact law at two read times comes from the matrix exponential of
its generator, with the rates written out HERE from BioNetGen's meaning of a .net file (a function's value times the
reactants' counts), never read back from the loader. Every make_engine kind that takes functions samples it, with
the normal lookup tables and with tables cut short (so the in-kernel evaluation is used too), on the CPU and, when
present, the GPU. Planted faults (the convention swaps that #46-style bugs make) must be rejected at the same N, so
a pass means the test could see them.

Judge: ezgillespz.testing.lawtest.gof_cats, p >= 1e-4 to pass (fixed seeds: the outcome is reproducible), and a
planted fault must give p < 1e-4."""
import math

import numpy as np
import pytest

pytest.importorskip("scipy")                                    # ezgillespz.testing needs it too

import ezgillespz as gg                                         # noqa: E402
from ezgillespz import network as nw                            # noqa: E402
from ezgillespz.testing import lawtest as LT                    # noqa: E402
from scipy.linalg import expm                                   # noqa: E402

N = 20000
ALPHA = 1e-4
T1, T2 = 0.75, 2.0


def _net(params, species, functions, reactions, groups):
    return ("begin parameters\n%send parameters\nbegin functions\n%send functions\nbegin species\n%send species\n"
            "begin reactions\n%send reactions\nbegin groups\n%send groups\n" % (params, functions, species, reactions, groups))


# Each model: .net text, the chain's states (list of tuples of counts), x0 state, rate(state) -> list of (next, rate),
# and the read (a function of the state, here the count of one species).
def _hill():
    """0 -> X at f() = a + v X^2 / (K^2 + X^2) (a zero-order reaction: the propensity is f), X -> 0 at d X."""
    a, v, K, d, xmax = 1.0, 6.0, 4.0, 0.5, 60
    text = _net(" 1 a 1.0\n 2 v 6.0\n 3 K 4.0\n 4 d 0.5\n", " 1 X() 2\n",
                " 1 f() a+v*Xt^2/(K^2+Xt^2)\n", " 1 0 1 f\n 2 1 0 d\n", " 1 Xt 1\n")

    def moves(s):
        x = s[0]
        return [((x + 1,), a + v * x * x / (K * K + x * x)), ((x - 1,), d * x)]
    return text, [(x,) for x in range(xmax + 1)], (2,), moves, 0


def _mm_degradation():
    """0 -> X at k, X -> 0 at g() = V / (Km + X): BioNetGen multiplies by the reactant count, so the propensity is
    V X / (Km + X) (Michaelis-Menten degradation). A loader that dropped the count (#46-style) gives V / (Km + X)."""
    k, V, Km, xmax = 3.0, 4.0, 2.0, 60
    text = _net(" 1 k 3.0\n 2 V 4.0\n 3 Km 2.0\n", " 1 X() 5\n", " 1 g() V/(Km+Xt)\n", " 1 0 1 k\n 2 1 0 g\n", " 1 Xt 1\n")

    def moves(s):
        x = s[0]
        return [((x + 1,), k), ((x - 1,), V * x / (Km + x))]
    return text, [(x,) for x in range(xmax + 1)], (5,), moves, 0


def _gate():
    """if() and a comparison: 0 -> X at h() = if(Xt > 4, 0.5, 4), X -> 0 at 0.75 X."""
    xmax = 50
    text = _net(" 1 lo 0.5\n 2 hi 4.0\n 3 d 0.75\n", " 1 X() 0\n", " 1 h() if(Xt>4,lo,hi)\n", " 1 0 1 h\n 2 1 0 d\n",
                " 1 Xt 1\n")

    def moves(s):
        x = s[0]
        return [((x + 1,), 0.5 if x > 4 else 4.0), ((x - 1,), 0.75 * x)]
    return text, [(x,) for x in range(xmax + 1)], (0,), moves, 0


def _bimolecular():
    """A + B -> C at q() = kf / (1 + C) times A B; C -> A + B at kr C. A0 = 6, B0 = 4: the state is C in 0..4."""
    kf, kr, A0, B0 = 2.0, 1.5, 6, 4
    text = _net(" 1 kf 2.0\n 2 kr 1.5\n", " 1 A() 6\n 2 B() 4\n 3 C() 0\n", " 1 q() kf/(1+Ct)\n",
                " 1 1,2 3 q\n 2 3 1,2 kr\n", " 1 Ct 3\n")

    def moves(s):
        A, B, C = s
        return [((A - 1, B - 1, C + 1), kf / (1 + C) * A * B), ((A + 1, B + 1, C - 1), kr * C)]
    return text, [(A0 - c, B0 - c, c) for c in range(B0 + 1)], (A0, B0, 0), moves, 2


MODELS = {"hill": _hill, "mm_degradation": _mm_degradation, "gate": _gate, "bimolecular": _bimolecular}


def _exact(states, x0, moves, read, times):
    """Finite state projection: a move out of `states` goes to a loss state, whose mass must stay below 1e-10."""
    ix = {s: i for i, s in enumerate(states)}
    loss = len(states)
    Q = np.zeros((loss + 1, loss + 1))
    for s, i in ix.items():
        for nxt, r in moves(s):
            if r > 0:
                Q[i, ix.get(nxt, loss)] += r
    Q[np.diag_indices_from(Q)] = -Q.sum(1)
    p0 = np.zeros(loss + 1); p0[ix[x0]] = 1.0
    laws = []
    for t in times:
        p = p0 @ expm(Q * t)
        assert p[loss] < 1e-10, "the projection loses %.2g of the mass by t = %g: raise xmax" % (p[loss], t)
        law = {}
        for s, i in ix.items():
            law[s[read]] = law.get(s[read], 0.0) + max(p[i], 0.0)
        laws.append(law)
    return laws


def _devices():
    out = ["cpu"]
    try:
        from ezgillespz._backend import get_backend
        if get_backend("auto") is not None:
            out.append("gpu")
    except Exception:
        pass
    return out


def _sample(text, kind, device, short_tables, seed):
    m = nw.NetModel(text, "t")
    if short_tables:                                    # a table that ends inside the visited range: kernel evaluation too
        m.table_min = m.table_max = 3
    gg.prepare(m, target_events=40)
    eng = gg.make_engine(m, kind, device)
    X = gg.tile(m.x0, N)
    reads = []
    t_prev = 0.0
    for k, t in enumerate((T1, T2)):
        o = eng.segment(X, seed=seed + k, tau=t - t_prev)
        assert o.get("flag") is None and (o["events"] >= 0).all()
        X = np.ascontiguousarray(o["X"], dtype=np.int32)
        reads.append(X.copy())
        t_prev = t
    return reads


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("short_tables", [False, True], ids=["tables", "short-tables"])
@pytest.mark.parametrize("kind", ["generated", "compact"])
@pytest.mark.parametrize("name", sorted(MODELS))
def test_functional_rates_draw_the_exact_law(name, kind, short_tables, device):
    text, states, x0, moves, read = MODELS[name]()
    laws = _exact(states, x0, moves, read, (T1, T2))
    reads = _sample(text, kind, device, short_tables, seed=4100 + 7 * sorted(MODELS).index(name))
    for t, law, X in zip((T1, T2), laws, reads):
        p = LT.gof_cats(X[:, read].tolist(), law, rng=np.random.default_rng(1)).p
        assert p >= ALPHA, "%s %s %s t=%g: p %.3g against the exact law" % (name, kind, device, t, p)


# ---- planted faults: the same samples must reject the law of a model with a convention slip
def _planted():
    yield "mm: count dropped (V / (Km + X))", "mm_degradation", \
        lambda s: [((s[0] + 1,), 3.0), ((s[0] - 1,), 4.0 / (2.0 + s[0]) if s[0] > 0 else 0.0)]
    yield "hill: exponent 1 for 2", "hill", \
        lambda s: [((s[0] + 1,), 1.0 + 6.0 * s[0] / (4.0 + s[0])), ((s[0] - 1,), 0.5 * s[0])]
    yield "gate: >= for >", "gate", \
        lambda s: [((s[0] + 1,), 0.5 if s[0] >= 4 else 4.0), ((s[0] - 1,), 0.75 * s[0])]
    yield "bimolecular: function ignored (kf A B)", "bimolecular", \
        lambda s: [((s[0] - 1, s[1] - 1, s[2] + 1), 2.0 * s[0] * s[1]), ((s[0] + 1, s[1] + 1, s[2] - 1), 1.5 * s[2])]


@pytest.mark.parametrize("label,name,moves", list(_planted()), ids=[p[0] for p in _planted()])
def test_planted_convention_slips_are_rejected(label, name, moves):
    text, states, x0, _right, read = MODELS[name]()
    laws = _exact(states, x0, moves, read, (T1, T2))
    reads = _sample(text, "compact", "cpu", False, seed=4100 + 7 * sorted(MODELS).index(name))
    ps = [LT.gof_cats(X[:, read].tolist(), law, rng=np.random.default_rng(1)).p for law, X in zip(laws, reads)]
    assert min(ps) < ALPHA, "%s: not rejected (p %s): the test has no power for this slip" % (label, ps)


def test_kinds_without_functions_refuse_them():
    text = _mm_degradation()[0]
    m = nw.NetModel(text, "t")
    gg.prepare(m, target_events=40)
    for kind in ("species-centred", "reaction-centred"):
        with pytest.raises((ValueError, TypeError), match="function"):
            gg.make_engine(m, kind, "cpu")
