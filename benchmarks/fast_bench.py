"""
How long does a GPU launch take when walkers fire at different rates?

Model under test: a launch advances all its walkers one event at a time, and one such step takes
    a + b * (walkers still running)
where a is the time one walker's chain of events needs per event even on an idle GPU (the GPU runs each
walker's instructions one after another) and b is the time per walker-event when the GPU is full. A launch
of walkers with event counts E_i, sorted so that neighbours are alike, then takes
    a * (largest E_i) + b * (sum of E_i)
so the walker that fires most sets a floor under the launch time, whatever the others do.

  A. a and b from ensembles of identical-rate walkers of increasing size.
  B. A fraction of fast walkers (Schlogl chain: upper state fires about 16 times faster): measured launch time
     against the model, with the fast walkers grouped and scattered, and the time if the CPU took the fast ones.
  C. Ensembles shaped like a weighted-ensemble run on the Schlogl chain (equal numbers along X from 85 to 395):
     GPU, model, and the CPU on all threads, at three sizes.

Run:  python fast_bench.py      (writes results_fast.txt)
"""
import argparse, math, os, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import compact_kernel as ck
from ezgillespz import codegen_kernel as cg
import fn_validate as fv

HERE = os.path.dirname(os.path.abspath(__file__))


def run(eng, X, seed, tau, rows=None, limit=1.0, repeat=3):
    """Best of `repeat` timings of one segment; launches split so that none runs longer than about a second."""
    kw = {} if rows is None else {"rows": rows, "dense_out": False}
    n = len(X) if rows is None else len(rows)
    small = slice(0, min(n, 4096))
    o = eng.segment(X[small], seed + 1, tau / 20, 1) if rows is None else eng.segment(X, seed + 1, tau / 20, 1, rows=rows[small], dense_out=False)
    chunks = max(1, int(math.ceil(2.0 * o["seconds"] * 20 * n / (small.stop) / limit)))
    best = None
    for r in range(repeat):
        o = eng.segment(X, seed, tau, chunks, **kw)
        if (o["events"] < 0).any():
            raise RuntimeError("kernel flag")
        if best is None or o["seconds"] < best["seconds"]:
            best = o
    empty = min(eng.segment(X, seed, tau * 1e-9, chunks, **kw)["seconds"] for _ in range(3))     # the launches themselves, no events
    best["chunks"], best["empty"] = chunks, empty
    best["net"] = max(best["seconds"] - empty, 0.1 * best["seconds"])
    return best


def fit(emax, work, seconds):
    """Least squares (relative errors) of  seconds = a * (largest event count) + b * (walker-events executed)."""
    y = np.asarray(seconds, float)
    A = np.stack([np.asarray(emax, float), np.asarray(work, float)], 1) / y[:, None]
    (a, b), *_ = np.linalg.lstsq(A, np.ones(len(y)), rcond=None)
    return max(a, 0.0), max(b, 1e-15)


def work(E):
    """Walker-events a launch executes: every lockstep group of 32 runs as long as its busiest walker."""
    E = np.asarray(E, float)
    pad = (-len(E)) % 32
    return 32.0 * np.concatenate([E, np.zeros(pad)]).reshape(-1, 32).max(1).sum()


def predicted(a, b, E, grouped=True):
    """Launch time for walkers with event counts E in the order given: every lockstep group of 32 runs as long as its busiest walker."""
    return a * float(np.max(E)) + b * work(E)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_fast.txt"))
    args = ap.parse_args()
    say = nbm.Tee(args.out)
    idx, names = nbm.pick_device(args.gpu)
    say("GPU %d: %s" % (idx, names[idx]))
    smoke = args.smoke
    sizes = (64, 256) if smoke else (256, 1024, 4000, 16000, 64000, 256000)
    fits = {}

    # ------------------------------------------------------------------ A. latency and throughput
    say("\n=== A. One walker's state copied N times (all walkers fire at the same rate): million events per second")
    for name, kind, target in (("schlogl", "generated", 2000.0), ("exmisa", "generated", 3000.0), ("fceri_ji", "compact", 3000.0)):
        m = fv.load(name)
        a0 = m.propensities(m.x0)[0].sum()
        tau = (100.0 if smoke else target) / a0
        fv.set_scale(m, 8 * tau)
        cap = ck.capacity_for(min(m.ns, 150), m.ns, 2.0)
        pool = ck.CpuEngine5(m, cap).segment(np.tile(m.x0, (64, 1)), 41, 5 * tau, 2)["X"]         # evolved states
        rates = m.propensities(pool).sum(1)
        x1 = pool[np.argsort(rates)[len(rates) // 2]][None, :]                                      # the walker with the median rate
        tau1 = (100.0 if smoke else target) / float(m.propensities(x1).sum())
        eng = fv.make(kind, "gpu", m, cap)
        emax, wk, net, cells, spread = [], [], [], [], []
        for n in sizes:
            o = run(eng, x1, 7, tau1, rows=np.zeros(n, np.int64)) if kind == "compact" else run(eng, np.repeat(x1, n, 0), 7, tau1)
            ev = o["events"]
            emax.append(ev.max()); wk.append(work(np.sort(ev))); net.append(o["net"]); spread.append(ev.max() / ev.mean())
            cells.append("%d: %.0f" % (n, ev.sum() / o["seconds"] / 1e6))
            empty = o["empty"] / o["chunks"]
        a, b = fit(emax, wk, net)
        fits[name] = (a, b, m, eng, cap, tau1, x1)
        say("    %-9s %-9s %s" % (name, kind, " | ".join(cells)))
        say("    %-19s busiest walker / mean events: %s" % ("", " ".join("%.2f" % v for v in spread)))
        say("    %-19s one chain: %.2f microseconds per event; full GPU: %.0f million events/s; half speed at %.0f walkers; an empty launch takes %.2f ms; measured / model: %s"
            % ("", a * 1e6, 1e-6 / b, a / b, 1e3 * empty, " ".join("%.2f" % (t_ / (a * e_ + b * w_)) for e_, w_, t_ in zip(emax, wk, net))))

    # ------------------------------------------------------------------ B. fast walkers
    a, b, m, eng, cap, tau1, x1 = fits["schlogl"]
    n = 256 if smoke else 64000
    fast = np.array([[564]], np.int32)                         # the chain's upper state
    ratio = float(m.propensities(fast).sum() / m.propensities(x1).sum())
    cpu = cg.CpuEngineG(m)
    cpu.segment(np.repeat(fast, 64, 0), 1, tau1 / 50, 1)
    say("\n=== B. Schlogl chain, generated kernel, %d walkers, some in the upper state (firing %.0f times faster)" % (n, ratio))
    say("    (times with the cost of an empty launch taken off)")
    say("    fast walkers | grouped: measured ms, model ms | scattered: measured ms, model ms | if the CPU took the fast ones: GPU ms, CPU ms -> launch ms")
    for k in ((0, 8, 32) if smoke else (0, 32, 640, 6400)):
        X = np.repeat(x1, n, 0).astype(np.int32)
        cells = []
        for grouped in (True, False):
            Xk = X.copy()
            if k:
                pos = np.arange(n - k, n) if grouped else (np.arange(k) * (n // k))
                Xk[pos] = fast
            o = run(eng, Xk, 9, tau1)
            cells.append("%8.2f, %8.2f" % (1e3 * o["net"], 1e3 * predicted(a, b, o["events"])))
        if k:
            og = run(eng, X[:n - k], 9, tau1)
            oc = cpu.segment(np.repeat(fast, k, 0), 9, tau1, 1); oc = min((cpu.segment(np.repeat(fast, k, 0), 9 + r, tau1, 1) for r in range(3)), key=lambda q: q["seconds"])
            hyb = "%8.2f, %8.2f -> %8.2f" % (1e3 * og["net"], 1e3 * oc["seconds"], 1e3 * max(og["net"], oc["seconds"]))
        else:
            hyb = "-"
        say("    %12d | %s | %s | %s" % (k, cells[0], cells[1], hyb))

    # ------------------------------------------------------------------ C. weighted-ensemble-shaped ensembles
    say("\n=== C. Schlogl chain, walkers spread evenly over X = 85 ... 395 (as bins of a weighted-ensemble run fill), sorted by rate")
    say("    (times here include the cost of the launch itself, as an iteration pays it)")
    say("    walkers | fastest / mean rate | GPU: measured ms, model ms, million events/s | CPU, all threads: ms, million events/s | GPU / CPU")
    levels = np.arange(85, 400, 10)
    for per in ((2, 8) if smoke else (24, 200, 1000)):
        X = np.repeat(levels, per)[:, None].astype(np.int32)
        r = m.propensities(X).sum(1)
        tau = 0.25 if not smoke else 0.02
        o = run(eng, X, 11, tau)
        oc = min((cpu.segment(X, 11 + q, tau, 1) for q in range(3)), key=lambda q: q["seconds"])
        say("    %7d | %19.2f | %8.3f, %8.3f, %8.0f | %8.3f, %8.0f | %.1fx"
            % (len(X), o["events"].max() / o["events"].mean(), 1e3 * o["seconds"], 1e3 * (predicted(a, b, o["events"]) + o["empty"]), o["events"].sum() / o["seconds"] / 1e6,
               1e3 * oc["seconds"], oc["events"].sum() / oc["seconds"] / 1e6, oc["seconds"] / o["seconds"]))
    say("\nWrote %s" % args.out)
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    try:
        with np.errstate(over="ignore"):
            code = main()
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        with open(os.path.join(RESULTS, "error_log.txt"), "w") as f:
            f.write(tb)
        print("The run stopped with an error; the message above was saved to error_log.txt")
        code = 1
    sys.exit(code)
