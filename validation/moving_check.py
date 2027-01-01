"""Walkers that move through a field (ezgillespz.moving) against the exact law, with a planted fault; GPU = CPU.

The model: one E. coli cell's receptor tags Me and its motor (Run / Tum), reading food c where the cell is. In glide mode
(the cell keeps one heading, also through its tumbles) every cell meets the same c(t) = 100 exp(+-20 t / 1000), so (Me,
motor) is a Markov chain with time-varying rates; its master equation is integrated (DOP853, rtol 1e-10) and compared at
t = 10, 20, ..., 60: mean and variance of Me, share tumbling; up and down the slope, 36 comparisons, every |z| < 4.5.
The planted fault, food read only every 2 time units (a fixed time step), must fail. Then the full swimmer (turns, runs)
on CPU and GPU: the same walkers bit for bit.

    python validation/moving_check.py [--cells 20000] [--no-gpu] [--only up|down|identity] [--out results.txt]"""
import argparse, math, os, sys, time
import numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ezgillespz as gg
from ezgillespz import moving

NREC, CHER, CHEB, TE, M0, KI, KA = 14000.0, 140, 240, 12.0, 0.5, 18.2, 18.2 / 0.0062
AST, HH, KMX, SPEED, LAM, MEMORY = 1 / 3, 5.0, 100.0, 20.0, 1000.0, 10.0
V = 1.0 / (MEMORY * AST * (1 - AST) * TE / NREC)
KR, KB = AST * V / CHER, (1 - AST) * V / CHEB
W = math.sqrt(10.0)
AK = AST * W ** (1 / HH)
SLOPE = "100*exp(x/1000)"

NET = """begin parameters
    1 kR %r
    2 kB %r
    3 W %r
    4 AK %r
end parameters
begin functions
    1 Act() 1/(1+exp(12*(0.5-Mo/14000)+6*ln((1+Food/18.2)/(1+Food/%r))))
    2 fR() kR*(1-Act())
    3 fB() kB*Act()/max(Mo,1)
    4 fRT() min(W*(Act()/AK)^5,100)
    5 fTR() min(W*(AK/Act())^5,100)
end functions
begin species
    1 CheR() %d
    2 CheB() %d
    3 Me() %d
    4 Run() 1
    5 Tum() 0
    6 Food() 1
end species
begin reactions
    1 1 1,3 fR
    2 2,3 2 fB
    3 4 5 fRT
    4 5 4 fTR
end reactions
begin groups
    1 Mo 3
    2 Food 6
end groups
"""


def model(me):
    return gg.NetModel(NET % (KR, KB, W, AK, KA, CHER, CHEB, me), "swimmer")


def adapted(c):
    phi = 6 * math.log((1 + c / KI) / (1 + c / KA))
    return int(round(NREC * (M0 + (phi - math.log((1 - AST) / AST)) / TE)))


def exact(sign, me0, times):
    lo, hi = (me0 - 300, me0 + 9000) if sign > 0 else (me0 - 9000, me0 + 300)
    me = np.arange(lo, hi + 1.0)

    def rhs(t, y):
        p = y.reshape(-1, 2)
        c = 100.0 * math.exp(sign * SPEED * t / LAM)
        a = 1 / (1 + np.exp(TE * (M0 - me / NREC) + 6 * math.log((1 + c / KI) / (1 + c / KA))))
        up, dn = KR * CHER * (1 - a), KB * CHEB * a
        up[-1] = dn[0] = 0
        rt, tr = np.minimum(W * (a / AK) ** HH, KMX), np.minimum(W * (AK / a) ** HH, KMX)
        d = -p * (up + dn)[:, None]
        d[1:] += p[:-1] * up[:-1, None]
        d[:-1] += p[1:] * dn[1:, None]
        flow = rt * p[:, 0] - tr * p[:, 1]
        d[:, 0] -= flow
        d[:, 1] += flow
        return d.ravel()
    y0 = np.zeros((len(me), 2)); y0[me0 - lo, 0] = 1
    sol = solve_ivp(rhs, (0, times[-1]), y0.ravel(), method="DOP853", t_eval=times, rtol=1e-10, atol=1e-14)
    assert sol.success, sol.message
    out = []
    for k in range(len(times)):
        p = np.maximum(sol.y[:, k].reshape(-1, 2), 0)
        assert abs(p.sum() - 1) < 1e-6 and p[:20].sum() + p[-20:].sum() < 1e-12
        q = p.sum(1); mean = q @ me
        out.append((mean, q @ (me - mean) ** 2, q @ (me - mean) ** 4, p[:, 1].sum()))
    return out


def zscores(ref, X):
    n, (mean, var, m4, tum) = len(X), ref
    pt = min(max(tum, 1 / n), 1 - 1 / n)
    a = X[:, 2].astype(float)
    return ((a.mean() - mean) / math.sqrt(var / n), (a.var(ddof=1) - var) / math.sqrt((m4 - var ** 2) / n),
            (X[:, 4].mean() - tum) / math.sqrt(pt * (1 - pt) / n))


def glide(sign, me0, times, n, device, seed, step=None):
    """The six snapshots. step: the planted fault, food held for `step` (speed 0), the cell moved by hand after it."""
    m = model(me0)
    X = np.tile(m.x0, (n, 1)).astype(np.int32)
    P = moving.start(n, 1, heading=0.0 if sign > 0 else math.pi)
    mo = moving.Motion({"Food": SLOPE}, 0.0 if step else SPEED)
    moving.prepare(m, mo, X, P)
    eng, out, k, t = moving.make_engine(m, mo, device), [], 0, 0.0
    for T in times:
        d = step or T - t
        for _ in range(int(round((T - t) / d))):
            o = eng.segment(X, P, 1000 * seed + k, d, t0=t)
            assert o["flag"] is None, o["flag"]
            X, P, k, t = o["X"], o["P"].copy(), k + 1, t + d
            if step:
                P[:, 0] += sign * SPEED * d
        out.append(X)
    return out


def identity(n=2000, tau=30.0):
    me0 = adapted(100.0)
    m = model(me0)
    X = np.tile(m.x0, (n, 1)).astype(np.int32)
    res = []
    for name, field in (("slope", SLOPE), ("spot", "1+1000*exp(-((x-400)^2+y^2)/(2*200^2))")):
        P = moving.start(n, 3)
        mo = moving.Motion({"Food": field}, SPEED, moving="Run()", turns=[3], log=[2, 3])
        moving.prepare(m, mo, X, P)
        a = moving.make_engine(m, mo, "cpu").segment(X, P, 11, tau, chunks=3)
        b = moving.make_engine(m, mo, "gpu").segment(X, P, 11, tau, chunks=3)
        same = all(np.array_equal(a[k], b[k]) for k in ("X", "P", "events", "nulls", "counts", "max_total", "log", "logged"))
        res.append((name, same and a["flag"] is None and b["flag"] is None, int(a["events"].sum()), int(a["nulls"].sum()), a["seconds"], b["seconds"]))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=20000)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--only", choices=("up", "down", "identity"))
    ap.add_argument("--out")
    args = ap.parse_args()
    lines, ok, t0 = [], True, time.time()

    def say(s):
        print(s, flush=True); lines.append(s)
    times, me0 = np.arange(10.0, 61.0, 10.0), adapted(100.0)
    say("moving walkers against the exact law: %d cells, tags start at %d" % (args.cells, me0))
    devices = ["cpu"] + ([] if args.no_gpu else ["gpu"])
    for sign, name in ((1, "up"), (-1, "down")):
        if args.only not in (None, name):
            continue
        ref = exact(sign, me0, times)
        say("%s the slope: exact law done, %.0f s" % (name, time.time() - t0))
        for dev in devices:
            Z = np.array([zscores(r, X) for r, X in zip(ref, glide(sign, me0, times, args.cells, dev, 42 + sign))])
            worst = np.abs(Z).max(); ok &= bool(worst < 4.5)
            say("  %s: worst |z| %.2f of %d  (tags mean %.2f, variance %.2f, share tumbling %.2f)" % (
                (dev, worst, Z.size) + tuple(np.abs(Z).max(0))))
        Z = np.array([zscores(r, X) for r, X in zip(ref, glide(sign, me0, times, args.cells, "cpu", 52 + sign, step=2.0))])
        ok &= bool(np.abs(Z).max() > 4.5)
        say("  planted fault (food read every 2 time units): worst |z| %.0f, %s" % (np.abs(Z).max(), "caught" if np.abs(Z).max() > 4.5 else "NOT CAUGHT"))
    if not args.no_gpu and args.only in (None, "identity"):
        for name, same, ev, nu, a, b in identity():
            ok &= same
            say("GPU = CPU, full swimmer, %s: %s (%d events, %d dropped candidates; CPU %.2f s, GPU %.2f s)" % (name, "same walkers" if same else "DIFFERENT", ev, nu, a, b))
    say("VERDICT: %s  (%.0f s)" % ("PASS" if ok else "FAIL", time.time() - t0))
    if args.out:
        open(args.out, "w").write("\n".join(lines) + "\n")
    sys.exit(0 if ok else 1)
