"""
Example 15: a quorum-sensing colony as one exact walker (ezgillespz.colony).

N cells share a signal pool Q. Every cell secretes Q (a0, plus a1 while On) and switches Off -> On at k_a g(Q) R, where
R is the cell's own receptor count and g a Hill sensing function of the shared signal (threshold kappa N); On -> Off at
k_off; Q decays at D. A colony that has reached quorum (most cells On, Q high) keeps it by its own signal, but only
metastably: it loses quorum collectively at a rate lambda that falls exponentially with N.

The colony is one continuous-time Markov chain whose state is the list of cells and the pool. ColonyEngine samples it
exactly (integer fixed-point rates, the sensing function as a table rounded once, GPU = CPU walker for walker), one
colony per walker, many colonies at once.

Panel A - a fixed colony of N cells. Two arms:
  frozen   every cell keeps R = mu receptors: the colony lumps to a chain on (cells On, Q), whose slowest eigenvalue
           lambda_1 is computed here exactly (scipy). The fitted loss rate must agree with it.
  slow     receptors turn over (made at mu d_R, lost at d_R R per cell, d_R = 1/32): R_i ~ Poisson(mu) at all times,
           but a cell's receptor count is remembered for ~1/d_R, and the colony loses quorum faster.
Panel B - the same cells growing and dividing in a chemostat (D_c = 1/2): a cell takes up nutrient S and divides
(Off / On copied to both daughters, receptors split Binomial(R, 1/2)), and is washed out at D_c; the number of cells
changes from event to event (a slot append on division, swap-with-last on washout).

The loss rate is fitted from P(colony in quorum)(t) on 0.05 <= P <= 0.8 and t >= 10 / lambda_2 (the start has relaxed;
lambda_2 of the frozen colony's exact chain) or from P = 1/2 on if that comes first, by weighted least squares of log P; its error is a bootstrap over colonies.

    python examples/12_colony_quorum.py                       # N 64, CPU (about a minute)
    python examples/12_colony_quorum.py --device gpu --N 64,128,256
    python examples/12_colony_quorum.py --check               # exit 1 unless the frozen arm matches lambda_1 (|z| <= 3.5)
"""
import argparse, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.optimize import brentq
from ezgillespz import colony as col

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--N", default="64", help="colony sizes, comma separated")
ap.add_argument("--W", type=int, default=None, help="colonies per arm (default 16384 on the GPU, 2048 on the CPU)")
ap.add_argument("--no-divide", action="store_true", help="panel A only")
ap.add_argument("--check", action="store_true")
ap.add_argument("--seed", type=int, default=15)
args = ap.parse_args()
W = args.W or (16384 if args.device == "gpu" else 2048)

KON, KOFF, A0, A1, D, KAPPA, HILL, BASAL, MU, PB = 27 / 16, 1.0, 1.0, 9.0, 1.0, 5.0, 4, 1 / 64, 8, 30
KA = KON / MU                       # per-receptor activation: k_a R = k_on at R = mu
SSTAR = 16                          # nutrient level at which births balance washout


def g(q, N0):
    q = np.asarray(q, float)
    return BASAL + (1 - BASAL) * q ** HILL / ((KAPPA * N0) ** HILL + q ** HILL)


def qmax(n):
    m = n * (A0 + A1) / D
    return int(math.ceil(m + 12 * math.sqrt(m) + 40))


def colony_model(N0, dR, Dc=None):
    """dR None: receptors frozen; Dc None: a fixed colony of N0 cells, else growth, division and washout at Dc."""
    C = N0 if Dc is None else int(math.ceil((N0 + 12 * math.sqrt(N0) + 40) / 16)) * 16
    L = qmax(C) + 1
    cs = ["Off", "On", "R"] + ([] if Dc is None else ["G"])
    m = col.ColonyModel(cs, ["Q"] if Dc is None else ["Q", "S"])
    m.pool_reaction(D, reactant="Q", delta={"Q": -1}, name="decay")
    if dR is not None:
        kR = MU * dR if Dc is None else MU * (dR + Dc)          # with division, synthesis also replaces dilution
        m.cell_reaction(kR, cell=(), delta={"R": +1}, name="make")
        m.cell_reaction(dR, cell=("R",), delta={"R": -1}, name="lose")
    m.cell_reaction(KA, cell=("Off", "R"), pool="Q", pool_table=g(np.arange(L), N0), pool_table_len=L,
                    pool_table_strict=True, pool_bits=PB, delta={"Off": -1, "On": +1}, name="activate")
    m.cell_reaction(KOFF, cell=("On",), delta={"On": -1, "Off": +1}, name="deactivate")
    m.cell_reaction(A0, cell=(), pool_delta={"Q": +1}, name="secrete")
    m.cell_reaction(A1, cell=("On",), pool_delta={"Q": +1}, name="secrete_on")
    rec = 0.0 if dR is None else MU * (dR + (Dc or 0)) + 64 * dR
    budget = C * (A0 + A1 + KOFF + rec + KA * 64) + D * L
    if Dc is not None:
        m.pool_reaction(Dc * N0, delta={"S": +1}, name="feed")
        m.cell_reaction(Dc / SSTAR, cell=(), pool="S", delta={"G": +1}, pool_delta={"S": -1}, action="divide", name="grow")
        m.cell_reaction(Dc, cell=(), action="remove", name="wash")
        m.division("G", 1, copy=("Off", "On") + (("R",) if dR is None else ()))
        budget += C * (Dc + Dc / SSTAR * 2048) + Dc * N0
    return m, C, col.choose_bits(budget)


# ---------------------------------------------------------------- the mean field (quorum threshold, the start)
def p_on_clamped(q, dR, rx=32):
    """A lone cell's stationary P(On) at a clamped signal per cell q (receptors frozen at mu, or turning over)."""
    gv = float(g(q, 1.0))
    if dR is None:
        return KON * gv / (KON * gv + KOFF)
    r = np.arange(rx + 1); n = 2 * (rx + 1); rows, cols, vals = [], [], []
    for s in (0, 1):
        b = s * (rx + 1)
        rows += [b + r[:-1], b + r[1:]]; cols += [b + r[:-1] + 1, b + r[1:] - 1]; vals += [np.full(rx, MU * dR), dR * r[1:]]
    rows += [r[1:], rx + 1 + r]; cols += [rx + 1 + r[1:], r]; vals += [KA * gv * r[1:], np.full(rx + 1, KOFF)]
    A = sp.csr_matrix((np.concatenate(vals).astype(float), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    M = (A - sp.diags(np.asarray(A.sum(axis=1)).ravel())).T.tolil(); M[0, :] = 1.0
    b = np.zeros(n); b[0] = 1
    return float(sla.spsolve(M.tocsc(), b)[rx + 1:].sum())


def fixed_points(dR):
    f = lambda q: A0 + A1 * p_on_clamped(q, dR) - q
    qs = np.linspace(A0, A0 + A1, 401); v = [f(q) for q in qs]
    return [(brentq(f, qs[i], qs[i + 1], xtol=1e-12) - A0) / A1 for i in range(len(qs) - 1) if v[i] * v[i + 1] < 0]


# ---------------------------------------------------------------- the exact rate for frozen receptors
def exact_lambda1(N, model):
    """Frozen receptors: cells differ only by Off / On, so the colony lumps exactly to (m On, Q). lambda_1 = the
    slowest nonzero decay rate of that chain, with the walker's own rounded sensing table."""
    tb = col.Tables(model, 40, C=N)
    f = model.class_names().index("activate") - len(model.pool_rx)
    L = int(tb.plen[f])
    gq = tb.ptab[tb.poff[f]:tb.poff[f] + L].astype(float) / 2.0 ** PB
    M, Qv = [a.ravel() for a in np.meshgrid(np.arange(N + 1), np.arange(L), indexing="ij")]
    i = M * L + Qv; rows, cols, vals = [], [], []

    def add(mask, j, r):
        rows.append(i[mask]); cols.append(j[mask]); vals.append(np.broadcast_to(r, mask.shape)[mask].astype(float))
    add(M < N, np.minimum(M + 1, N) * L + Qv, KON * gq[Qv] * (N - M))
    add(M > 0, np.maximum(M - 1, 0) * L + Qv, KOFF * M)
    add(Qv < L - 1, M * L + np.minimum(Qv + 1, L - 1), N * A0 + A1 * M)
    add(Qv > 0, M * L + np.maximum(Qv - 1, 0), D * Qv)
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(i),) * 2)
    A = A - sp.diags(np.asarray(A.sum(axis=1)).ravel())
    ev = np.sort(-sla.eigs(A.T.tocsc(), k=3, sigma=-1e-9, which="LM", return_eigenvectors=False).real)
    return float(ev[1]), float(ev[2])                               # lambda_1, lambda_2


# ---------------------------------------------------------------- one arm: run colonies until quorum is mostly lost
def fit(T, ind, t0):
    """-slope of log P(in quorum)(t) on t >= t0, 0.05 <= P <= 0.8 (weighted least squares)."""
    P = ind.mean(axis=0)
    ok = (P >= 0.05) & (P <= 0.8) & (T >= t0)
    w = P[ok] / (1 - P[ok])                                         # 1 / var(log p), up to W
    X = np.vstack([np.ones(ok.sum()), T[ok]]).T
    return -np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * np.log(P[ok])))[1], int(ok.sum())


def loss_rate(N0, dR, Dc, p_high, q_high, p_u, t0, seed):
    m, C, bits = colony_model(N0, dR, Dc)
    eng = col.ColonyEngine(m, C=C, bits=bits, device=args.device)
    S = len(m.cs)
    rng = np.random.default_rng(seed)
    cells = np.zeros((W, N0, S), np.int64)
    m0 = int(round(p_high * N0))
    cells[:, :m0, 1] = 1; cells[:, m0:, 0] = 1
    cells[:, :, 2] = MU if dR is None else rng.poisson(MU, (W, N0))
    st = eng.init(W, cells=cells, n0=N0, pool=[int(round(q_high * N0))] + ([] if Dc is None else [SSTAR]), seed=seed)
    cap = {64: 1000.0, 128: 4000.0, 256: 12000.0}.get(N0, 12000.0)
    dt = 1.0; t = 0.0; T, I = [], []; t1 = time.time()
    while t < cap:
        eng.run(st, dt); t += dt
        X = st["X"].reshape(W, C, S)
        on = X[:, :, 1].sum(axis=1)
        n = st["NC"] if Dc is not None else N0
        I.append(on >= np.ceil(p_u * n))                            # in quorum: at least the threshold share On
        T.append(t)
        if I[-1].mean() <= 0.05:
            break
        if len(T) >= 40:                                            # a sparser grid once the start has relaxed
            dt = max(dt, t / 40)
    secs = time.time() - t1; ev = int(st["EV"][st["EV"] > 0].sum())
    assert not eng.flags(st), eng.flags(st)
    T, I = np.array(T), np.array(I).T                               # I: (W, times)
    t0 = min(t0, T[np.argmax(I.mean(axis=0) <= 0.5)])               # a fast arm: from its half-life on
    lh, k = fit(T, I, t0)
    bs = np.random.default_rng(seed + 1)                            # the same colonies make every point: bootstrap them
    se = float(np.std([fit(T, I[bs.integers(0, W, W)], t0)[0] for _ in range(200)]))
    return lh, se, k, ev, secs


Ns = [int(x) for x in args.N.split(",")]
print("receptor quorum colony: k_on %g k_off %g a0 %g a1 %g D %g kappa %g Hill %d mu %d; %d colonies per arm on %s"
      % (KON, KOFF, A0, A1, D, KAPPA, HILL, MU, W, args.device))
fp = {dR: fixed_points(dR) for dR in (None, 1 / 32, 0.5)}
p_h, q_h = fp[None][2], A0 + A1 * fp[None][2]                       # every arm starts at the frozen colony's quorum state
ok_all = True
print("\nPanel A - a fixed colony")
print("   N  receptors   loss rate (fit)          exact lambda_1   ratio      z     events     s")
for N in Ns:
    lam1, lam2 = exact_lambda1(N, colony_model(N, None)[0])
    for dR, tag in ((None, "frozen"), (1 / 32, "d_R 1/32")):
        lh, se, k, ev, secs = loss_rate(N, dR, None, p_h, q_h, fp[dR][1], 10 / lam2, args.seed + N + (0 if dR is None else 1))
        z = (lh - lam1) / se
        print("%4d  %-9s  %.4e +- %.1e (%2d pts)   %.4e      %6.3f  %s  %.2e  %5.1f"
              % (N, tag, lh, se, k, lam1, lh / lam1, "%+5.2f" % z if dR is None else "     ", ev, secs))
        if dR is None and abs(z) > 3.5:
            ok_all = False
if not args.no_divide:
    print("\nPanel B - the colony growing and dividing (D_c 1/2: receptors split at division, cells washed out)")
    print("  N0  receptors   loss rate (fit)          vs panel A's lambda_1   events     s")
    for N in Ns:
        lam1, lam2 = exact_lambda1(N, colony_model(N, None)[0])
        for dR, tag in ((None, "frozen"), (0.5, "d_R 1/2")):
            lh, se, k, ev, secs = loss_rate(N, dR, 0.5, p_h, q_h, fp[dR][1], 10 / lam2, args.seed + 7 * N + (0 if dR is None else 1))
            print("%4d  %-9s  %.4e +- %.1e (%2d pts)   x %6.2f              %.2e  %5.1f" % (N, tag, lh, se, k, lh / lam1, ev, secs))
if args.check:
    print("\ncheck: frozen arm vs exact lambda_1 %s" % ("PASS" if ok_all else "FAIL"))
    sys.exit(0 if ok_all else 1)
