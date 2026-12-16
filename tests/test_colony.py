"""ezgillespz.colony: a colony of interacting cells as one walker (integer agent list, shared pool, division, washout).

Exact laws the walker must reproduce (CPU), the fingerprint of a fixed run, and GPU = CPU walker for walker:
  * washout (action "remove", swap-with-last): every cell leaves at its own rate, so each tagged cell survives
    independently with probability e^{-d t}, the survivors stay packed in slots 0..n-1 and free slots are zero;
  * division (action "divide"): a dividing cell's split species is Binomial(x, 1/2) (popcount of fair bits), the
    daughter is appended at slot n, copy= species are inherited, the split species' total is conserved, and a Yule
    colony from one founder has n ~ Geometric(e^{-b t});
  * birth and death together: E n(t) and Var n(t) of the linear birth-death process;
  * two receptor cells on a shared, nonlinearly sensed pool (a strict pool table, a cell x cell product family, per-cell
    synthesis and decay of receptors, pool secretion): every observable against the exact CME of the colony.
"""
import hashlib, math

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import colony as col

Z = 4.5                       # per-comparison bar; each test makes few comparisons and its seed is fixed


def zmean(x, mean, var):
    return (np.mean(x) - mean) / math.sqrt(var / len(x))


def zprop(k, n, p):
    return (k - n * p) / math.sqrt(n * p * (1 - p))


def live_mask(st, C):
    return np.arange(C)[None, :] < st["NC"][:, None]


# ---------------------------------------------------------------- refusals
def test_refusals():
    m = col.ColonyModel(["A", "G"], ["S"])
    m.cell_reaction(1.0, cell=(), delta={"G": +1}, action="divide")
    m.division("G", 1, copy=("G",))
    with pytest.raises(ValueError, match="copy="):
        col.ColonyEngine(m, C=16)
    m.division("G", 0)
    with pytest.raises(ValueError, match="threshold"):
        col.ColonyEngine(m, C=16)
    m2 = col.ColonyModel(["A"], [])
    m2.cell_reaction(1e-30, cell=("A",), delta={"A": -1})
    with pytest.raises(ValueError, match="rounds to 0"):
        col.ColonyEngine(m2, C=16, bits=20)


# ---------------------------------------------------------------- washout: swap-with-last keeps a uniform survivor set
def test_washout_each_cell_survives_independently():
    C, W, d, t = 16, 8192, 1.0, 0.7
    m = col.ColonyModel(["id"], [])
    m.cell_reaction(d, cell=(), action="remove", name="wash")
    eng = col.ColonyEngine(m, C=C, bits=40)
    cells = (np.arange(C) + 1).reshape(C, 1)                          # cell k carries id k + 1
    st = eng.init(W, cells=cells, n0=C, pool=[], seed=11)
    eng.run(st, t / 2); eng.run(st, t / 2)
    assert not eng.flags(st) and eng.consistent(st)
    X = st["X"].reshape(W, C)
    live = live_mask(st, C)
    assert (X[~live] == 0).all() and (X[live] > 0).all()              # packed, free slots zero
    for w in range(64):                                                 # ids distinct within a colony
        ids = X[w, :st["NC"][w]]
        assert len(set(ids.tolist())) == len(ids)
    p = math.exp(-d * t)
    for k in range(1, C + 1):                                           # each tagged cell survives w.p. e^{-d t}
        assert abs(zprop(int((X == k).any(axis=1).sum()), W, p)) < Z, k
    assert abs(zmean(st["NC"], C * p, C * p * (1 - p))) < Z


# ---------------------------------------------------------------- division: Bin(x, 1/2), append, copy, conservation
def test_division_binomial_split_and_yule():
    pytest.importorskip("scipy")
    C, W, b, t, R0 = 16, 16384, 1.0, 0.4, 50
    m = col.ColonyModel(["R", "On", "G"], [])
    m.cell_reaction(b, cell=(), delta={"G": +1}, action="divide", name="grow")
    m.division("G", 1, copy=("On",))
    eng = col.ColonyEngine(m, C=C, bits=40)
    st = eng.init(W, cells=[R0, 1, 0], n0=1, pool=[], seed=12)
    eng.run(st, t)
    assert not eng.flags(st) and eng.consistent(st)
    X = st["X"].reshape(W, C, 3); n = st["NC"]; live = live_mask(st, C)
    assert (X[:, :, 0].sum(axis=1) == R0).all()                         # receptors conserved by every division
    assert (X[:, :, 1][live] == 1).all()                                # On copied to every daughter
    assert (X[~live] == 0).all()
    p = math.exp(-b * t)                                                # Yule from one cell: n ~ Geometric(p)
    for k in (1, 2, 3):
        assert abs(zprop(int((n == k).sum()), W, p * (1 - p) ** (k - 1))) < Z, k
    two = X[n == 2, 0, 0].astype(float)                                 # after exactly one division: Bin(R0, 1/2)
    assert len(two) > 2000
    assert abs(zmean(two, R0 / 2, R0 / 4)) < Z
    from scipy.stats import binom, chisquare
    obs = np.bincount(two.astype(int), minlength=R0 + 1).astype(float)
    exp = binom.pmf(np.arange(R0 + 1), R0, 0.5) * len(two)
    keep = exp >= 5
    o = np.r_[obs[keep], obs[~keep].sum()]; e = np.r_[exp[keep], exp[~keep].sum()]
    assert chisquare(o, e * o.sum() / e.sum()).pvalue > 1e-4


def test_birth_death_mean_and_variance():
    C, W, b, d, t, n0 = 64, 16384, 1.0, 0.5, 1.0, 8
    m = col.ColonyModel(["G"], [])
    m.cell_reaction(b, cell=(), delta={"G": +1}, action="divide", name="grow")
    m.cell_reaction(d, cell=(), action="remove", name="wash")
    m.division("G", 1)
    eng = col.ColonyEngine(m, C=C, bits=40)
    st = eng.init(W, cells=[0], n0=n0, pool=[], seed=13)
    eng.run(st, t)
    assert not eng.flags(st) and eng.consistent(st)
    r = b - d; e = math.exp(r * t)
    mean, var = n0 * e, n0 * (b + d) / r * e * (e - 1)
    x = st["NC"].astype(float)
    assert abs(zmean(x, mean, var)) < Z
    m4 = np.mean((x - x.mean()) ** 4)
    assert abs((x.var(ddof=1) - var) / math.sqrt((m4 - var ** 2) / W)) < Z


# ---------------------------------------------------------------- two receptor cells on a shared sensed pool: exact CME
MU, DR, KA, KOFF, A0, A1, DQ, KAP, PB = 2.0, 0.5, 1.5, 1.0, 1.0, 4.0, 1.0, 4.0, 30
RX, LQ, LTAB = 14, 70, 200


def g_of(q):
    q = np.asarray(q, float)
    return 1 / 64 + (63 / 64) * q ** 4 / (KAP ** 4 + q ** 4)


def pair_model():
    m = col.ColonyModel(["Off", "On", "R"], ["Q"])
    m.pool_reaction(DQ, reactant="Q", delta={"Q": -1}, name="decay")
    m.cell_reaction(MU * DR, cell=(), delta={"R": +1}, name="make")
    m.cell_reaction(DR, cell=("R",), delta={"R": -1}, name="lose")
    m.cell_reaction(KA, cell=("Off", "R"), pool="Q", pool_table=g_of(np.arange(LTAB)), pool_table_len=LTAB,
                    pool_table_strict=True, pool_bits=PB, delta={"Off": -1, "On": +1}, name="activate")
    m.cell_reaction(KOFF, cell=("On",), delta={"On": -1, "Off": +1}, name="deactivate")
    m.cell_reaction(A0, cell=(), pool_delta={"Q": +1}, name="secrete")
    m.cell_reaction(A1, cell=("On",), pool_delta={"Q": +1}, name="secrete_on")
    return m


def pair_chain():
    """Ordered pair of cells, type = s (RX + 1) + R, and Q; moves out of the box dropped (box mass checked)."""
    import scipy.sparse as sp
    gq = col._table_int(g_of(np.arange(LTAB)), PB, "g")[0][:LQ].astype(float) / 2.0 ** PB     # the walker's table
    nt = 2 * (RX + 1)
    T1, T2, Qv = [a.ravel() for a in np.meshgrid(np.arange(nt), np.arange(nt), np.arange(LQ), indexing="ij")]
    idx = lambda a, b, q: (a * nt + b) * LQ + q
    i = idx(T1, T2, Qv)
    rows, cols, vals = [], [], []

    def add(mask, j, r):
        r = np.broadcast_to(np.asarray(r, float), mask.shape)
        mask = mask & (r > 0)
        rows.append(i[mask]); cols.append(j[mask]); vals.append(r[mask])
    for c in (0, 1):
        T = T1 if c == 0 else T2
        s, r = T // (RX + 1), T % (RX + 1)

        def mv(newT):
            newT = np.clip(newT, 0, nt - 1)
            return idx(newT, T2, Qv) if c == 0 else idx(T1, newT, Qv)
        add(r < RX, mv(T + 1), MU * DR)
        add(r > 0, mv(T - 1), DR * r)
        add(s == 0, mv(T + RX + 1), KA * gq[Qv] * r)
        add(s == 1, mv(T - RX - 1), KOFF)
        add((s == 1) & (Qv < LQ - 1), idx(T1, T2, np.minimum(Qv + 1, LQ - 1)), A1)
    add(Qv < LQ - 1, idx(T1, T2, np.minimum(Qv + 1, LQ - 1)), 2 * A0)
    add(Qv > 0, idx(T1, T2, np.maximum(Qv - 1, 0)), DQ * Qv)
    n = nt * nt * LQ
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    A = A - sp.diags(np.asarray(A.sum(axis=1)).ravel())
    return A.T.tocsr(), T1, T2, Qv


def test_two_cells_shared_pool_exact_cme():
    pytest.importorskip("scipy")
    from scipy.sparse.linalg import expm_multiply
    from scipy.stats import poisson
    W, times = 32768, (1.0, 3.0)
    AT, T1, T2, Qv = pair_chain()
    pr = poisson.pmf(np.arange(RX + 1), MU)                          # both Off, R iid Poisson(MU), Q 0
    p = np.where((T1 <= RX) & (T2 <= RX) & (Qv == 0), pr[np.minimum(T1, RX)] * pr[np.minimum(T2, RX)], 0.0)
    rng = np.random.default_rng(5)
    R0 = rng.poisson(MU, (W, 2))
    keep = (R0 <= RX).all(axis=1)                                       # the chain's start is the boxed Poisson
    R0 = R0[keep]; W = len(R0)
    p = p / p.sum()
    cells = np.zeros((W, 2, 3), np.int64); cells[:, :, 0] = 1; cells[:, :, 2] = R0
    eng = col.ColonyEngine(pair_model(), C=2, bits=col.choose_bits(2 * (MU * DR + DR * 40 + KA * 40 + KOFF + A0 + A1) + DQ * LTAB))
    st = eng.init(W, cells=cells, n0=2, pool=[0], seed=14)
    s1, s2 = T1 // (RX + 1), T2 // (RX + 1); r1, r2 = T1 % (RX + 1), T2 % (RX + 1)
    obs = dict(m=s1 + s2, Q=Qv, both=(s1 + s2 == 2), ron=r1 * s1 + r2 * s2, rt=r1 + r2)
    tp = 0.0
    for t in times:
        p = expm_multiply(AT * (t - tp), p); eng.run(st, t - tp); tp = t
        assert abs(p.sum() - 1) < 1e-9
        assert p[(Qv == LQ - 1) | (T1 % (RX + 1) == RX) | (T2 % (RX + 1) == RX)].sum() < 1e-7
        X = st["X"].reshape(W, 2, 3)
        sim = dict(m=X[:, :, 1].sum(1), Q=st["Y"][:, 0], both=(X[:, :, 1].sum(1) == 2),
                   ron=(X[:, :, 1] * X[:, :, 2]).sum(1), rt=X[:, :, 2].sum(1))
        for k, v in obs.items():
            mean = float(p @ v); var = float(p @ (np.asarray(v, float) - mean) ** 2)
            assert abs(zmean(sim[k].astype(float), mean, var)) < Z, (t, k, sim[k].mean(), mean)
    assert not eng.flags(st) and eng.consistent(st)


# ---------------------------------------------------------------- a dividing receptor colony: fingerprint and GPU = CPU
def dividing_model(N0=16, density=False):
    C = 64; L = 400
    m = col.ColonyModel(["Off", "On", "R", "G"], ["Q", "S"])
    m.pool_reaction(1.0, reactant="Q", delta={"Q": -1}, name="decay")
    m.pool_reaction(0.5 * N0, delta={"S": +1}, name="feed")
    m.cell_reaction(8.0, cell=(), delta={"R": +1}, name="make")
    m.cell_reaction(0.5, cell=("R",), delta={"R": -1}, name="lose")
    if density:
        g2 = lambda y, n: 1 / 64 + (63 / 64) * y ** 4 / ((5.0 * n) ** 4 + y ** 4)
        m.cell_reaction(27 / 128, cell=("Off", "R"), pool="Q", pool_table2=g2, pool_table_len=L, pool_table_strict=True,
                        pool_bits=30, delta={"Off": -1, "On": +1}, name="activate")
    else:
        g1 = 1 / 64 + (63 / 64) * np.arange(L, dtype=float) ** 4 / ((5.0 * N0) ** 4 + np.arange(L, dtype=float) ** 4)
        m.cell_reaction(27 / 128, cell=("Off", "R"), pool="Q", pool_table=g1,
                        pool_table_len=L, pool_table_strict=True, pool_bits=30, delta={"Off": -1, "On": +1}, name="activate")
    m.cell_reaction(1.0, cell=("On",), delta={"On": -1, "Off": +1}, name="deactivate")
    m.cell_reaction(1.0, cell=(), pool_delta={"Q": +1}, name="secrete")
    m.cell_reaction(9.0, cell=("On",), pool_delta={"Q": +1}, name="secrete_on")
    m.cell_reaction(0.5 / 16, cell=(), pool="S", delta={"G": +1}, pool_delta={"S": -1}, action="divide", name="grow")
    m.cell_reaction(0.5, cell=(), action="remove", name="wash")
    m.division("G", 1, copy=("Off", "On"))
    return m, C


def dividing_run(device, W=256, density=False, segs=3, **kw):
    m, C = dividing_model(density=density)
    eng = col.ColonyEngine(m, C=C, bits=44, device=device, **kw)
    cells = np.zeros((W, 16, 4), np.int64); cells[:, :8, 1] = 1; cells[:, 8:, 0] = 1
    cells[:, :, 2] = np.random.default_rng(3).poisson(8, (W, 16))
    st = eng.init(W, cells=cells, n0=16, pool=[90, 16], seed=15)
    out = []
    for _ in range(segs):
        eng.run(st, 2.0)
        if kw.get("resident"):
            eng.pull(st)
        out.append({k: st[k].copy() for k in col.STATE})
    return eng, st, out


def fingerprint(out):
    h = hashlib.sha256()
    for snap in out:
        for k in col.STATE:
            h.update(np.ascontiguousarray(snap[k]).tobytes())
    return h.hexdigest()[:16]


# sha256 prefixes of dividing_run("cpu", density=False / True) recorded from the prototype colony_kernel 4 (md5 a5cee6e5)
GOLDEN = {False: "dde442d9a51f7c35", True: "ceede3e9eeac3882"}


@pytest.mark.parametrize("density", [False, True])
def test_fingerprint(density):
    eng, st, out = dividing_run("cpu", density=density)
    assert not eng.flags(st) and eng.consistent(st)
    assert st["NC"].min() < 16 < st["NC"].max()                         # divisions and washouts happened
    assert fingerprint(out) == GOLDEN[density]


@pytest.mark.skipif(not gg.gpu_available(), reason="no CUDA device")
@pytest.mark.parametrize("density", [False, True])
def test_gpu_equals_cpu(density):
    _, _, ref = dividing_run("cpu", W=1024, density=density)
    for kw in ({}, dict(resident=True), dict(resident=True, order="dev")):
        _, _, gpu = dividing_run("gpu", W=1024, density=density, **kw)
        for a, b in zip(ref, gpu):
            for k in col.STATE:
                assert np.array_equal(a[k], b[k]), (kw, k)
