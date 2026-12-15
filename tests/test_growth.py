"""Exact growth and division (ezgillespz.growth): the growth walker is walk3 plus inserted lines; with nothing growing
it gives the species-centred engine's walkers; a growing, dividing cell matches its exact CME; GPU = CPU."""
import difflib, inspect, os

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import species_kernel as sk
from ezgillespz.growth import GrowthEngine

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = os.path.join(HERE, "..", "models", "growing_cell.net")


def _walkers_source():
    src = inspect.getsource(sk.build3)
    a, b = src.index("    def walk3("), src.index("    return jit(init3), jit(walk3")
    body = src[a:b]
    g = body.index("    def walk3_grow(")
    plain = body[:g].rstrip("\n").split("\n")
    while plain and plain[-1].lstrip().startswith("#"):          # the GROWTH comment block above walk3_grow
        plain.pop()
    grow = body[g:].rstrip("\n").split("\n")
    return [l for l in plain if l.strip()], [l for l in grow if l.strip()]


def test_walk3_grow_is_walk3_plus_inserted_lines():
    """The growth walker cannot drift from walk3: removing its inserted lines gives walk3 back, line for line."""
    plain, grow = _walkers_source()
    grow[0] = grow[0].replace("def walk3_grow(", "def walk3(")
    k = next(n for n, l in enumerate(grow) if l.rstrip().endswith("bs, lf, ls, hb, h1, h2, tq, pkp, suC, zC,"))
    assert grow[k + 1].strip() == "MW, MLO, MHI, MSTOP, VC, DM, RF, PR, TP):"
    grow[k] = grow[k].rstrip()[:-1] + "):"
    del grow[k + 1]
    ops = difflib.SequenceMatcher(None, plain, grow, autojunk=False).get_opcodes()
    assert all(op in ("equal", "insert") for op, *_ in ops), [o for o in ops if o[0] not in ("equal", "insert")]
    assert sum(i2 - i1 for op, i1, i2, _, _ in ops if op == "equal") == len(plain)


@pytest.mark.parametrize("name", ["birth_death", "exmisa", "erk_activation"])
def test_nothing_growing_is_the_species_centred_engine(name):
    """No reaction scaling with the volume, no division: the same walkers as make_engine(..., "species-centred")."""
    m = gg.load_net(name)
    tau = gg.prepare(m, 300)
    X = gg.tile(m.x0, 256)
    a = gg.make_engine(m, "species-centred", "cpu").segment(X, 11, tau)
    b = GrowthEngine(m, mass=np.ones(m.ns), m_ref=1, vc=np.zeros(m.nr, np.int32), device="cpu").segment(X, 11, tau)
    assert (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all()
    assert b["launches"] == 1 and (b["divisions"] == 0).all()


def exact_cell(model, x0, m_ref, divide_at, t, dmax=12):
    """Exact CME of a cell with species P, D (mass P + 2 D) that grows and divides as GrowthEngine does: births at
    kb M / m_ref, P + P at ka m_ref / M; the event that brings M to divide_at splits P and D binomially. Returns the
    means of P, D and the number of divisions at time t, and the probability lost to truncation (division count >
    dmax). numpy only: uniformization of the generator over every (P, D, divisions) with P + 2 D < divide_at."""
    from math import comb
    kb, kd, ka, ku = (float(model.rates[j]) for j in range(4))
    states = [(p, d) for d in range(divide_at // 2 + 1) for p in range(divide_at) if p + 2 * d < divide_at]
    ix = {s: n for n, s in enumerate(states)}
    ns = len(states)
    N = ns * (dmax + 1)
    Q = np.zeros((N, N))

    def add(src, dst, rate, c):
        if dst is not None:
            Q[dst + c * ns, src + c * ns] += rate
        Q[src + c * ns, src + c * ns] -= rate

    for c in range(dmax + 1):
        for (p, d), n in ix.items():
            M = p + 2 * d
            if M == 0:
                continue
            b = kb * M / m_ref
            if M + 1 >= divide_at:                       # the birth that divides the cell
                for p2 in range(p + 2):
                    for d2 in range(d + 1):
                        pr = comb(p + 1, p2) * comb(d, d2) / 2.0 ** (p + 1 + d)
                        if c < dmax and (p2, d2) in ix:   # a daughter with every molecule: lost (< 1e-7)
                            Q[ix[(p2, d2)] + (c + 1) * ns, n + c * ns] += b * pr
                Q[n + c * ns, n + c * ns] -= b
            else:
                add(n, ix[(p + 1, d)], b, c)
            if p:
                add(n, ix[(p - 1, d)], kd * p, c)
            if p >= 2:
                add(n, ix[(p - 2, d + 1)], ka * m_ref / M * p * (p - 1), c)
            if d:
                add(n, ix[(p + 2, d - 1)], ku * d, c)
    p0 = np.zeros(N)
    p0[ix[tuple(int(v) for v in x0)]] = 1.0
    lam = float(-np.diag(Q).min()) * 1.02
    Pm = np.eye(N) + Q / lam
    term, acc, k, w = p0.copy(), np.zeros(N), 0, np.exp(-lam * t)
    tot = w
    acc += w * term
    while tot < 1 - 1e-13:
        k += 1
        term = Pm @ term
        w *= lam * t / k
        acc += w * term
        tot += w
    pp = np.array([s[0] for s in states] * (dmax + 1), float)
    dd = np.array([s[1] for s in states] * (dmax + 1), float)
    cc = np.repeat(np.arange(dmax + 1), ns).astype(float)
    mass = acc.sum()
    out = {}
    for nm, v in (("P", pp), ("D", dd), ("divisions", cc)):
        mu = float(acc @ v) / mass
        out[nm] = (mu, float(acc @ v ** 2) / mass - mu ** 2)
    return out, 1.0 - mass


def zscores(sim, ref, n):
    return {k: (sim[k].mean() - ref[k][0]) / np.sqrt(ref[k][1] / n) for k in ref}


def test_growing_cell_matches_its_exact_cme():
    m = gg.load_net(CELL)
    m.set_scale(40)
    n, t = 20000, 6.0
    o = GrowthEngine(m, mass="Mass", m_ref=12, divide_at=24, step=0.1).segment(gg.tile([8, 2], n), 5, t)
    ref, lost = exact_cell(m, (8, 2), 12, 24, t)
    assert lost < 1e-4                                          # far below the test's resolution (1/sqrt(n))
    z = zscores({"P": o["X"][:, 0], "D": o["X"][:, 1], "divisions": o["divisions"]}, ref, n)
    print("z-scores against the exact CME:", z)
    assert all(abs(v) < 4.5 for v in z.values()), z
    assert o["pauses"][2] == o["divisions"].sum() > n


def test_growth_reproducible_and_gpu_equals_cpu():
    m = gg.load_net(CELL)
    tau = gg.prepare(m, 400)
    X = gg.tile(m.x0, 256)
    e = GrowthEngine(m, mass="Mass", m_ref=40, divide_at=80)
    a, b = e.segment(X, 3, 4 * tau), e.segment(X, 3, 4 * tau)
    assert (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all() and (a["divisions"] > 0).any()
    if not gg.gpu_available():
        pytest.skip("no GPU")
    g = GrowthEngine(m, mass="Mass", m_ref=40, divide_at=80, device="gpu").segment(X, 3, 4 * tau)
    for k in ("X", "events", "divisions", "mass", "seeds"):
        assert (a[k] == g[k]).all(), k


@pytest.mark.parametrize("name", [CELL, "erk_activation"])
def test_native_cpu_build_equals_portable_build(name):
    """Review of 6 Dec 2026: the CPU growth walker built as cpu_kernels3 is (native popcount / mulhi, unsigned
    indices, NRT off) gives the portable build's walkers, bit for bit, dividing or not."""
    from ezgillespz import growth as gr
    m = gg.load_net(name)
    tau = gg.prepare(m, 300)
    X = gg.tile(m.x0, 128)
    if name == CELL:
        kw = dict(mass="Mass", m_ref=40, divide_at=80)
    else:
        kw = dict(mass=np.ones(m.ns, np.int64), m_ref=int(np.asarray(m.x0).sum()), divide_at=None)
    e = GrowthEngine(m, **kw)
    a = e.segment(X, 3, 4 * tau)
    e._init, e._walk = gr._portable_cpu_kernels()
    b = e.segment(X, 3, 4 * tau)
    for k in ("X", "events", "divisions", "mass", "seeds"):
        assert (a[k] == b[k]).all(), k
    if name == CELL:
        assert (a["divisions"] > 0).any()


def test_divide_at_must_be_positive_and_above_the_fixed_mass():
    """divide_at <= 0, or fixed ($) species carrying mass >= the stop mass,
    used to loop forever in divide() (no split brings the mass below the stop). Now both are refused."""
    m = gg.load_net(CELL)
    m.set_scale(40)
    for bad in (0, -5):
        with pytest.raises(ValueError, match="divide_at"):
            GrowthEngine(m, mass="Mass", m_ref=12, divide_at=bad)
    e = GrowthEngine(m, mass="Mass", m_ref=12, divide_at=24)
    X = np.array([[8, 2]], np.int32)
    e._mstop = np.array([24], np.int64); e._ndiv = np.zeros(1, np.int64)
    m.fixed = np.array([False, True])                   # pretend species 2 is fixed: its mass alone must stay below 24
    e.wm = np.array([1, 30], np.int64)                  # 2 copies x 30 = 60 >= 24
    with pytest.raises(ValueError, match="fixed"):
        e.divide(X, [0], 1)
    e.wm = np.array([1, 3], np.int64)                   # 6 < 24: divides and stops
    e.divide(X, [0], 1)
    assert int(X[0] @ e.wm) < 24
