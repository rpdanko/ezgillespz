"""Time-varying rate constants by thinning (ezgillespz.codegen_timevar) against an exact answer: a linear chain
0 -> A at k(t) = k0 (1 + 0.8 sin 2 pi t / P), A -> B, B -> 0, from empty.  Both counts are Poisson at every time with
means from the piecewise-exact linear ODE on the schedule's grid; 200,000 walkers, z-scores of means and variances at
four times (the check passes at |z| <= 4), and CPU = GPU identity when a GPU is present.

    windows\\run.bat validation\\codegen_timevar_check.py        (~1 min; GPU when present)
"""
import sys

import numpy as np

from _paths import ROOT, RESULTS   # noqa: F401
import ezgillespz as gg
from ezgillespz import codegen_timevar as tv
from ezgillespz.network import Tee

F64 = np.float64

CHAIN_NET = """
begin parameters
    1 k0 20.0
    2 c1 1.0
    3 c2 0.5
end parameters
begin species
    1 A() 0
    2 B() 0
end species
begin reactions
    1 0 1 k0
    2 1 2 c1
    3 2 0 c2
end reactions
begin groups
    1 Atot 1
    2 Btot 2
end groups
"""


def expm(M):
    """Matrix exponential by scaling and squaring with a Taylor series (numpy only; ample for these 2x2 cases)."""
    M = np.asarray(M, F64)
    n = max(0, int(np.ceil(np.log2(max(np.abs(M).sum(1).max(), 1e-300)))) + 1)
    X = M / 2.0 ** n
    E, term = np.eye(len(M)), np.eye(len(M))
    for k in range(1, 30):
        term = term @ X / k
        E = E + term
    for _ in range(n):
        E = E @ E
    return E


def _exact_means(sched, k_table, c1, c2, times):
    """Means of A and B for 0 -> A at k(t) (piecewise constant on sched's grid), A -> B at c1, B -> 0 at c2, from empty.
    Linear system, solved exactly bin by bin with the matrix exponential."""
    A = np.array([[-c1, 0.0], [c1, -c2]])
    eA = expm(A * sched.dt)
    Ainv = np.linalg.inv(A)
    out, m, t, b = {}, np.zeros(2), sched.t_first, 0
    want = sorted(times)
    wi = 0
    while wi < len(want):
        k = k_table[min(b, sched.nbins - 1)]
        u = np.array([k, 0.0])
        # within the bin: m(t+h) = e^{Ah} m + A^{-1}(e^{Ah} - I) u
        t_next = t + sched.dt
        while wi < len(want) and want[wi] <= t_next + 1e-12:
            h = want[wi] - t
            e = expm(A * h)
            out[want[wi]] = e @ m + Ainv @ (e - np.eye(2)) @ u
            wi += 1
        m = eA @ m + Ainv @ (eA - np.eye(2)) @ u
        t, b = t_next, b + 1
    return out


def check(n=200000, gpu=True, say=print):
    ok_all = True
    m = gg.NetModel(CHAIN_NET, "chain_tv")
    k0, c1, c2, P = 20.0, 1.0, 0.5, 4.0
    edges = np.linspace(0.0, 3 * P, 3 * 200 + 1)                       # 200 bins per period, three periods
    mid = 0.5 * (edges[1:] + edges[:-1])
    k_t = k0 * (1.0 + 0.8 * np.sin(2 * np.pi * mid / P))
    sched = tv.Schedule(edges, {0: k_t})
    tau_seg = P / 2                                                     # six segments; the schedule continues across them
    tv.prepare_bounded(m, sched, target_events=200)                        # scale from the bound
    times = [P / 2, P, 2 * P, 3 * P]
    exact = _exact_means(sched, k_t, c1, c2, times)
    X = gg.tile(m.x0, n)
    for dev in ("cpu", "gpu") if gpu else ("cpu",):
        try:
            eng = tv.CpuEngineGT(m, sched) if dev == "cpu" else tv.GpuEngineGT(m, sched)
        except Exception as e:
            say("%s: unavailable (%s)" % (dev, e)); continue
        Xc, t, rows, nulls, evs, secs = X, 0.0, [], 0, 0, 0.0
        zmax = 0.0
        for seg in range(6):
            o = eng.segment(Xc, 100 + seg, tau_seg, t0=t)
            Xc, t = o["X"], t + tau_seg
            nulls += int(o["nulls"].sum()); evs += int(o["events"].sum()); secs += o["seconds"]
            if any(abs(t - tt) < 1e-9 for tt in times):
                mean, var = Xc.mean(0), Xc.var(0)
                ex = exact[min(times, key=lambda tt: abs(tt - t))]
                z_mean = (mean - ex) / np.sqrt(ex / n)
                z_var = (var - ex) / (ex * np.sqrt(2.0 / n))           # Poisson: variance = mean; var of the sample variance ~ 2 m^2 / n
                zmax = max(zmax, float(np.abs(z_mean).max()), float(np.abs(z_var).max()))
                rows.append("    t = %4.1f: A mean %7.3f exact %7.3f (z %+.1f), var z %+.1f | B mean %7.3f exact %7.3f (z %+.1f), var z %+.1f"
                            % (t, mean[0], ex[0], z_mean[0], z_var[0], mean[1], ex[1], z_mean[1], z_var[1]))
        say("%s: %d walkers, %d accepted events, %d null events (acceptance %.1f %%), %.1f M draws/s"
              % (dev, n, evs, nulls, 100.0 * evs / (evs + nulls), (evs + nulls) / 1e6 / max(secs, 1e-9)))
        for r in rows:
            say(r)
        ok_all &= zmax <= 4.0
        if dev == "gpu":
            oc = tv.CpuEngineGT(m, sched).segment(X, 7, tau_seg, t0=P / 3)
            og = eng.segment(X, 7, tau_seg, t0=P / 3)
            same = bool(np.array_equal(oc["X"], og["X"]) and np.array_equal(oc["events"], og["events"]) and np.array_equal(oc["nulls"], og["nulls"]))
            ok_all &= same
            say("    GPU = CPU: %s" % same)
    return ok_all




if __name__ == "__main__":
    say = Tee(RESULTS + "/codegen_timevar_check.txt")
    say("codegen_timevar_check: sinusoidally forced production in a 3-reaction chain against the exact solution")
    with np.errstate(over="ignore"):
        ok = check(say=say)
    say("Every check passed." if ok else "PROBLEMS")
    sys.exit(0 if ok else 1)
