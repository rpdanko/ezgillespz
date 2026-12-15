"""
Checks of functional rate laws (BioNetGen functions of observables) in the generated-code and compact kernels.

  1. Rates. The loader's propensities against bngsim's own at random states (needs bngsim).
  2. Exact answers. One-species chains whose rates are functions: the distribution of the count at time T
     against the matrix exponential of the chain. schlogl_fn is the Schlogl model written with functions
     (reference rates coded independently here); gate_fn uses if() and a power (reference rates from the
     loader, which test 1 ties to bngsim). Each is run with the normal lookup tables and with a table that ends
     inside the range the chain visits, so that the table and the in-kernel evaluation are both used.
  3. bngsim. Species means and variances at time T on multi-species models with functions.
  4. Stored state. The compact kernel keeps each walker's observables and functional rates up to date as
     counts change; every few events they are compared with a rebuild from the counts alone.
  5. GPU against CPU, same seeds, walker for walker (GPU runs only).
  6. Weighted ensemble. Flux of the Schlogl-with-functions model into the upper state against the exact flux.
  7. Speed. Events per second with and without functions, and bngsim on every core. Models with functions are
     timed with the lookup tables and with every function evaluated in the kernel ("computed").
  9. Tables against in-kernel evaluation. The same seeds with the lookup tables on and off must give the same
     walkers, with the normal tables and with tables cut short so that both paths are used in one run. This
     covers the tables over two observables (fn_test, toggle2_fn).
  8. No slowdown without functions. The compact kernel before this change (compact_kernel_prev.py) against the
     new one on models without functions: same seeds, so the results must be identical, and the rates close. The
     legacy kernel has the libm clock (logf) and the package the integer one since the integer clock, so the identity is checked
     in a child process with RK_CLOCK=libm (the package's previous clock, bit for bit); the speed line is the
     package's default clock. Without that, a walker the libm clock itself draws differently on GPU and CPU can make
     old != new (1 in 64,000 on exmisa and fceri_ji on the RTX 5070 Ti).

Run:  python fn_validate.py [--device gpu|cpu] [--quick] [--tests 1,2,3,4,5,6,7,8,9]
"""
import argparse, math, os, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import compact_kernel as ck
from ezgillespz import codegen_kernel as cg

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")


def load(name):
    return nbm.NetModel(open(os.path.join(MODELS, name + ".net")).read(), name)


def make(kind, device, model, cap=None):
    if kind == "generated":
        return cg.GpuEngineG(model) if device == "gpu" else cg.CpuEngineG(model)
    cap = cap or ck.capacity_for(model.ns, model.ns)
    return ck.GpuEngine5(model, cap) if device == "gpu" else ck.CpuEngine5(model, cap)


def set_scale(model, tau, headroom=6):
    """Fixed-point scale from a CPU pilot over `tau` (the generated kernel for small models, the compact one otherwise)."""
    pilot = (lambda m: cg.CpuEngineG(m)) if model.nr <= 130 else (lambda m: ck.CpuEngine5(m, ck.capacity_for(model.ns, model.ns)))
    return nbm.choose_scale(model, tau, headroom, pilot)


def segment(eng, X, seed, tau, device, limit=1.0, **kw):
    """One segment; on the GPU split into launches of about a second (Windows resets a display driver that stays busy longer)."""
    chunks = 1
    if device == "gpu":
        o = eng.segment(X[:min(len(X), 4096)], seed + 1, tau / 50, 1, **kw)
        full = o["seconds"] * 50 * len(X) / min(len(X), 4096)
        chunks = max(1, int(math.ceil(1.5 * full / limit)))
    return eng.segment(X, seed, tau, chunks, **kw)


def expm(A):
    k = max(0, int(math.ceil(math.log2(max(np.abs(A).sum(1).max(), 1e-300)))) + 4)
    B = A / 2.0 ** k
    E = np.eye(len(A)); term = np.eye(len(A))
    for j in range(1, 13):
        term = term @ B / j
        E = E + term
    for _ in range(k):
        E = E @ E
    return E


def chain_matrix(birth, death):
    N = len(birth) - 1
    b = birth.copy(); b[N] = 0.0
    Q = np.zeros((N + 1, N + 1))
    Q[np.arange(N), np.arange(1, N + 1)] = b[:N]
    Q[np.arange(1, N + 1), np.arange(N)] = death[1:]
    Q[np.arange(N + 1), np.arange(N + 1)] = -Q.sum(1)
    return Q


def chi_square(counts, p, n, floor=40.0):
    """Pearson statistic of observed counts against probabilities p, states pooled left to right until each cell expects `floor`."""
    chi, dof, o, e = 0.0, 0, 0.0, 0.0
    for k in range(len(p)):
        o += counts[k] if k < len(counts) else 0.0; e += n * p[k]
        if e >= floor:
            chi += (o - e) ** 2 / e; dof += 1; o = e = 0.0
    if e > 0:
        chi += (o - e) ** 2 / max(e, 1e-300) if e >= 5 else 0.0
        dof += 1 if e >= 5 else 0
    return chi, dof - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tests", default="1,2,3,4,5,6,7,8,9")
    ap.add_argument("--gpu", default=None, help="GPU name fragment or index")
    ap.add_argument("--out", default=None)
    ap.add_argument("--walkers", type=int, default=None, help="ensemble size for the speed test (default 64,000 on the GPU, 4,000 on the CPU)")
    ap.add_argument("--no-bngsim", action="store_true", help="leave bngsim out of the speed test")
    ap.add_argument("--s8-identity-child", action="store_true", help=argparse.SUPPRESS)   # test 8's identity, run under RK_CLOCK=libm
    args = ap.parse_args()
    from numba import cuda
    device = args.device
    if device == "auto":
        try:
            device = "gpu" if cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    say = nbm.Tee(args.out or os.path.join(RESULTS, "results_functions_%s.txt" % device))
    tests = set(args.tests.split(","))
    quick = args.quick
    say("Functional rate laws: checks on the %s%s" % (device.upper(), " (quick)" if quick else ""))
    if device == "gpu":
        idx, names = nbm.pick_device(args.gpu)
        say("GPU %d: %s" % (idx, names[idx]))
    try:
        import bngsim
        have_bng = True
        say("bngsim %s" % bngsim.__version__)
    except Exception:
        have_bng = False
        say("bngsim is not installed: tests 1 and 3 and the bngsim timing are skipped")
    failures = []

    def check(ok, label):
        if not ok:
            failures.append(label)
        return "ok" if ok else "FAILED"

    # ------------------------------------------------------------------ 1. rates against bngsim
    if "1" in tests and have_bng:
        say("\n=== 1. Rates against bngsim at random states (largest relative difference)")
        for name in ("fn_test", "schlogl_fn", "gate_fn", "repressilator_fn", "toggle2_fn", "fceri_ji_fn"):
            m = load(name)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                b = bngsim.Model.from_net(os.path.join(MODELS, name + ".net"))
            rng = np.random.default_rng(1); worst = 0.0
            for _ in range(100):
                x = np.where(rng.random(m.ns) < 0.4, rng.integers(0, 300, m.ns), 0).astype(float)
                a, r = m.propensities(x)[0], np.asarray(b.propensities(x))
                worst = max(worst, float(np.max(np.where(r != 0, np.abs(a - r) / np.maximum(np.abs(r), 1e-300), np.abs(a)))))
            say("    %-18s %5d reactions, %3d with a functional rate, %d observables read: %.1e  %s"
                % (name, m.nr, int((m.rfun >= 0).sum()), m.nobs, worst, check(worst < 1e-9, "rates " + name)))

    # ------------------------------------------------------------------ 2. exact distributions
    if "2" in tests:
        say("\n=== 2. Exact answer: distribution of the count at time T for one-species chains with functional rates")
        n = 100000 if quick else (1000000 if device == "gpu" else 300000)
        for name, T, tmax in (("schlogl_fn", 4.0, None), ("gate_fn", 6.0, None), ("schlogl_fn", 4.0, 96), ("gate_fn", 6.0, 60)):
            m = load(name); x0 = int(m.x0[0]); N = 1000 if name == "schlogl_fn" else 400
            if tmax:                                       # a table that ends inside the range the chain visits
                m.table_min = m.table_max = tmax
            x = np.arange(N + 1.0)
            if name == "schlogl_fn":                       # rates written out here, independently of the loader
                k1, k2, k3, k4 = 0.015, 1.6666666666666667e-05, 200.0, 3.5
                birth = k1 * x * (x - 1) + k3; death = k2 * x * (x - 1) * (x - 2) + k4 * x
            else:
                a = m.propensities(x[:, None]); birth, death = a[:, 0], a[:, 1]
            p = expm(chain_matrix(birth, death) * T)[x0]
            mean_exact = float((p * x).sum())
            set_scale(m, T)
            for kind in ("generated", "compact"):
                t0 = time.time()
                eng = make(kind, device, m)
                o = segment(eng, np.tile(m.x0, (n, 1)), 11 if not tmax else 12, T, device)
                if (o["events"] < 0).any():
                    say("    %-11s %-10s kernel flagged an error" % (name, kind)); failures.append("exact " + name + " " + kind); continue
                X = o["X"][:, 0]
                counts = np.bincount(X, minlength=N + 1).astype(float)
                chi, dof = chi_square(counts, p, n)
                z_chi = (chi - dof) / math.sqrt(2.0 * dof)
                sd = math.sqrt(float((p * x * x).sum()) - mean_exact ** 2)
                z_mean = (X.mean() - mean_exact) / (sd / math.sqrt(n))
                ok = abs(z_chi) < 4 and abs(z_mean) < 4
                label = name + (" (table of %d)" % tmax if tmax else "")
                say("    %-25s %-10s %d walkers, %.0f events each: mean %.4f (exact %.4f, z %+.1f); chi-square %.0f on %d cells (z %+.1f)  %s  [%.0f s]"
                    % (label, kind, n, o["events"].mean(), X.mean(), mean_exact, z_mean, chi, dof, z_chi, check(ok, "exact %s %s" % (label, kind)), time.time() - t0))

    # ------------------------------------------------------------------ 3. bngsim trajectories
    if "3" in tests and have_bng:
        say("\n=== 3. Species means and variances at time T against bngsim")
        R = 4000 if quick else 20000
        n = 20000 if quick else (400000 if device == "gpu" else 100000)
        for name, T in (("fn_test", 20.0), ("repressilator_fn", 6.0), ("toggle2_fn", 20.0)):
            m = load(name)
            set_scale(m, T)
            t0 = time.time()
            ref = nbm.bngsim_run(os.path.join(MODELS, name + ".net"), T, R, max(1, os.cpu_count() or 1), seed=5)["final"]
            tb = time.time() - t0
            for kind in ("generated", "compact"):
                o = segment(make(kind, device, m), np.tile(m.x0, (n, 1)), 21, T, device)
                X = o["X"].astype(float)
                z, okc = nbm.zmax(X, ref)
                vz = np.zeros(m.ns)                         # variances: compare through the squared deviations
                d1 = (X - X.mean(0)) ** 2; d2 = (ref - ref.mean(0)) ** 2
                se = np.sqrt(d1.var(0) / len(X) + d2.var(0) / len(ref)); nz = se > 0
                vz[nz] = (d1.mean(0)[nz] - d2.mean(0)[nz]) / se[nz]
                worst = max(np.abs(z).max(), np.abs(vz).max())
                say("    %-17s %-10s %d walkers (%.0f events each) against %d bngsim runs (%.0f s): largest |z| of a mean %.1f, of a variance %.1f  %s"
                    % (name, kind, n, o["events"].mean(), R, tb, np.abs(z).max(), np.abs(vz).max(), check(worst < 4.0, "bngsim %s %s" % (name, kind))))
        # a large network with functions: the model's observables (sums over many species), compact kernel
        name = "fceri_ji_fn"
        m = load(name)
        T = 15000.0 / m.propensities(m.x0)[0].sum()         # long enough for the feedback to act (it lowers RecSykPS from about 5.8 to 4.5)
        set_scale(m, T)
        Rl, nl = (300, 2000) if quick else (4000, 40000 if device == "gpu" else 16000)
        t0 = time.time()
        bres = nbm.bngsim_run(os.path.join(MODELS, name + ".net"), T, Rl, max(1, os.cpu_count() or 1), stats=True, seed=5)
        ref = bres["final"]
        tb = time.time() - t0
        o = segment(make("compact", device, m, ck.capacity_for(120, m.ns, 2.0)), np.tile(m.x0, (nl, 1)), 21, T, device, count=True)
        if o["flag"] is not None:
            say("    %-17s compact    kernel flag %r" % (name, o["flag"])); failures.append("bngsim " + name)
        else:
            W = np.array([m.groups[g] for g in m.groups]).T
            X = o["X"].astype(float)
            zg, _ = nbm.zmax(X @ W, ref @ W)
            zs, oks = nbm.zmax(X, ref)
            common = oks & ((X.mean(0) > 0.05) & (ref.mean(0) > 0.05))
            fr = np.nonzero(m.rfun >= 0)[0]                  # how often the reactions with a functional rate fired
            f1 = o["counts"][:, fr].sum(1).astype(float); f2 = bres["counts"][:, fr].sum(1).astype(float)
            zf = (f1.mean() - f2.mean()) / math.sqrt(f1.var() / len(f1) + f2.var() / len(f2))
            g1 = X @ m.groups["RecSykPS"]; g2 = ref @ m.groups["RecSykPS"]
            ok = np.abs(zg).max() < 4.0 and abs(zf) < 4.0
            say("    %-17s compact    %d walkers (%.0f events each) against %d bngsim runs (%.0f s): largest |z| over the %d observables %.1f; "
                "RecSykPS %.3f against %.3f; firings of the %d functional reactions per run %.1f against %.1f (z %+.1f); "
                "species means beyond 3 standard errors: %d of %d  %s"
                % (name, nl, o["events"].mean(), Rl, tb, W.shape[1], np.abs(zg).max(), g1.mean(), g2.mean(), len(fr), f1.mean(), f2.mean(), zf,
                   int((np.abs(zs[common]) > 3).sum()), int(common.sum()), check(ok, "bngsim " + name)))

    # ------------------------------------------------------------------ 4. stored state
    if "4" in tests:
        say("\n=== 4. Compact kernel: observables and functional rates kept up to date (compared with a rebuild every few events, CPU)")
        for name, tgt, pre_ev in (("fn_test", 4.0, 700.0), ("repressilator_fn", 4.0, 2000.0), ("fceri_ji_fn", 6.0, 15000.0)):
            m = load(name)
            a0 = m.propensities(m.x0)[0].sum()
            set_scale(m, 1.2 * pre_ev / a0)
            eng = ck.CpuEngine5(m, ck.capacity_for(min(m.ns, 120), m.ns, 2.0))
            n, rounds = (128, 60) if quick else (512, 300)
            SID, CNT, N = eng.pack(np.tile(m.x0, (n, 1)))
            o = eng.segment_slots(SID, CNT, N, 99, pre_ev / a0, 1)     # start from evolved states, where the functions vary
            if o["flag"] is not None:
                say("    %-17s kernel flag %r while preparing" % (name, o["flag"])); failures.append("stored state " + name); continue
            SID, CNT = eng.fit(o["SID"], o["CNT"]); N = o["N"]
            bad, events, tau = 0, 0, tgt / a0
            for r in range(rounds):
                o = eng.segment_slots(SID, CNT, N, 100 + r, tau, 1, check=True)
                if o["flag"] is not None or not o["consistent"]:
                    bad += 1
                    if o["flag"] is not None:
                        break
                SID, CNT, N = eng.fit(o["SID"], o["CNT"]), None, o["N"]
                SID, CNT = SID
                events += int(o["events"].sum())
                if r % 20 == 19:                             # keep about `tgt` events per walker per round as the rates change
                    tau *= tgt * n / max(float(o["events"].sum()), 1.0)
            say("    %-17s %d walkers, %d comparisons, %.1f events per walker between them: %d mismatches  %s"
                % (name, n, rounds, events / (n * rounds), bad, check(bad == 0, "stored state " + name)))

    # ------------------------------------------------------------------ 5. GPU against CPU
    if "5" in tests and device == "gpu":
        say("\n=== 5. GPU against CPU with the same seeds (256 walkers)")
        for name, T in (("fn_test", 20.0), ("repressilator_fn", 2.0), ("toggle2_fn", 10.0), ("schlogl_fn", 2.0), ("gate_fn", 6.0), ("fceri_ji_fn", None)):
            m = load(name)
            if T is None:
                T = 3000.0 / m.propensities(m.x0)[0].sum()
            set_scale(m, T)
            X = np.tile(m.x0, (256, 1))
            for kind in (("generated", "compact") if m.nr <= 130 else ("compact",)):
                cap = ck.capacity_for(min(m.ns, 150), m.ns, 2.0)
                oc = make(kind, "cpu", m, cap).segment(X, 31, T, 2)
                og = make(kind, "gpu", m, cap).segment(X, 31, T, 2)
                same = float((oc["X"] == og["X"]).all(1).mean()); ev = bool((oc["events"] == og["events"]).all())
                say("    %-17s %-10s identical walkers %.1f%%, event counts equal: %s (%.0f events each)  %s"
                    % (name, kind, 100 * same, ev, og["events"].mean(), check(same == 1.0 and ev, "gpu=cpu %s %s" % (name, kind))))

    # ------------------------------------------------------------------ 6. weighted ensemble
    if "6" in tests:
        from ezgillespz import weighted_ensemble as we
        import we_validate as wv
        say("\n=== 6. Weighted ensemble on the Schlogl model with functions: flux from X = 82 into X >= 400")
        m = load("schlogl_fn")
        tau, x0, xt = 0.25, 82, 400
        n_iter, k0, R = (120, 60, 3) if quick else (300, 100, 12)
        fx, mfpt = wv.schlogl_exact(tau, x0, xt, n_iter)
        ex = fx[k0:].mean()
        for kind in ("generated", "compact"):
            est = np.zeros(R); t0 = time.time()
            for r in range(R):
                sim = we.WeightedEnsemble(m, [[1.0]], we.RectBins([np.arange(100.0, xt, 10.0)]), 24, tau, target=lambda pc: pc[:, 0] >= xt,
                                          engine=kind, device=device, seed=700 + r)
                sim.run(n_iter)
                est[r] = np.mean(sim.flux[k0:])
            mean, se = est.mean(), est.std(ddof=1) / math.sqrt(R)
            z = (mean - ex) / se
            say("    %-10s %d runs of %d iterations (%.0f s): flux per iteration %.3e +- %.1e, exact %.3e (%+.1f%%, z %+.1f)  %s"
                % (kind, R, n_iter, time.time() - t0, mean, se, ex, 100 * (mean / ex - 1), z, check(abs(z) < 4, "weighted ensemble " + kind)))

    # ------------------------------------------------------------------ 7. speed
    if "7" in tests:
        say("\n=== 7. Speed (million events per second; evolved ensembles, about 2,000 events per walker)")
        n = args.walkers or (4000 if (quick or device == "cpu") else 64000)
        procs = max(1, os.cpu_count() or 1)
        say("    %s, %d walkers, best of 3%s" % (device.upper(), n, "" if args.no_bngsim or not have_bng else "; bngsim on %d processes" % procs))
        pools, twin = {}, {"schlogl_fn": "schlogl"}       # the same chain with and without functions is timed on the same ensemble
        for name in ("schlogl", "schlogl_fn", "repressilator_fn", "fn_test", "toggle2_fn", "fceri_ji", "fceri_ji_fn"):
            m = load(name)
            a0 = m.propensities(m.x0)[0].sum()
            tau = 2000.0 / a0
            for _ in range(5):
                peak, evm = set_scale(m, tau)
                if evm <= 0 or 0.7 <= evm / 2000.0 <= 1.4:
                    break
                tau *= 2000.0 / evm
            pre = 5 * tau
            set_scale(m, pre + 2 * tau)
            row = []
            cap = ck.capacity_for(min(m.ns, 150), m.ns, 2.0)
            if twin.get(name) in pools:
                pool = pools[twin[name]]
            else:
                pool = make("compact", "cpu", m, cap).segment(np.tile(m.x0, (min(n, 1024), 1)), 41, pre, 4)["X"]     # evolved states
            pools[name] = pool
            m.note_states(pool); set_scale(m, pre + 2 * tau)
            rates = m.propensities(pool).sum(1)
            spread = float(rates.max() / max(np.median(rates), 1e-300))      # a launch lasts as long as its fastest-firing walker
            X = pool[np.arange(n) % len(pool)]
            events = None
            for tables in ((True, False) if m.has_functions else (True,)):
                m.set_tables(tables)
                for kind in (("generated", "compact") if m.nr <= 130 else ("compact",)):
                    label = kind + ((" (tables)" if tables else " (computed)") if m.has_functions else "")
                    try:
                        eng = make(kind, device, m, cap)
                        segment(eng, X[:256], 3, tau / 20, device)                                           # compile, warm up
                        best = 0.0
                        for rnd in range(3):
                            o = segment(eng, X, 51 + rnd, tau, device)
                            if (o["events"] < 0).any():
                                best = -1.0; break
                            best = max(best, o["events"].sum() / o["seconds"] / 1e6)
                        if best < 0:
                            row.append("%s: flagged" % label); continue
                        events = float(o["events"].mean())
                        row.append("%s %.1f" % (label, best))
                    except Exception as e:
                        row.append("%s: %s" % (label, str(e)[:60]))
            m.set_tables(True)
            if have_bng and events and not args.no_bngsim:
                try:
                    per = 8 if m.nr > 1000 else 40
                    b = nbm.bngsim_parallel(os.path.join(MODELS, name + ".net"), tau, per, procs, t_pre=pre)
                    row.append("bngsim %.1f" % (b["replicates_per_s"] * events / 1e6))
                except Exception as e:
                    row.append("bngsim: %s" % str(e)[:60])
            say("    %-17s %5d reactions, %3d functional (fastest walker fires at %.1fx the median rate): %s"
                % (name, m.nr, int((m.rfun >= 0).sum()), spread, " | ".join(row)))

    # ------------------------------------------------------------------ 9. tables against in-kernel evaluation
    if "9" in tests:
        say("\n=== 9. Lookup tables against in-kernel evaluation, same seeds (%s; fraction of walkers identical)" % device.upper())
        n9 = 1000 if quick else 4000
        for name, T in (("fn_test", 20.0), ("toggle2_fn", 20.0), ("repressilator_fn", 4.0), ("schlogl_fn", 2.0), ("fceri_ji_fn", None)):
            for short in (False, True):
                m = load(name)
                if T is None:
                    T = 6000.0 / m.propensities(m.x0)[0].sum()
                set_scale(m, T)                              # sizes the tables from a pilot
                if short:                                    # tables that end inside the range visited: both paths in one run
                    lim = 16 if name != "schlogl_fn" else 96
                    m.table_min = m.table_max = lim; m._build_tables()
                X = np.tile(m.x0, (n9, 1)); cap = ck.capacity_for(min(m.ns, 150), m.ns, 2.0)
                cells = []
                for kind in (("generated", "compact") if m.nr <= 130 else ("compact",)):
                    out = {}
                    for on in (True, False):
                        m.set_tables(on)
                        out[on] = make(kind, device, m, cap).segment(X, 5, T, 2)
                    m.set_tables(True)
                    ok = (not (out[True]["events"] < 0).any()) and bool((out[True]["X"] == out[False]["X"]).all())
                    cells.append("%s %.3f %s" % (kind, float((out[True]["X"] == out[False]["X"]).all(1).mean()), check(ok, "tables %s %s%s" % (name, kind, " short" if short else ""))))
                two = int((m.ft_obs2 >= 0).sum()); one = int((m.ft_obs >= 0).sum()) - two
                say("    %-17s %-13s %d expressions: %d tabulated over one observable, %d over two, %d evaluated in the kernel | %s"
                    % (name, "(short tables)" if short else "", m.nfn, one, two, m.nfn - one - two, " | ".join(cells)))

    # ------------------------------------------------------------------ 8. models without functions: old kernel against new
    if "8" in tests:
        from ezgillespz.legacy import compact_kernel_prev as ck0
        from ezgillespz import species_kernel as sk
        import json, subprocess
        n = args.walkers or (4000 if (quick or device == "cpu") else 64000)
        child = args.s8_identity_child
        ident = {}
        if not child and sk.CLOCK != "libm":            # the identity old = new holds under the old clock only
            env = dict(os.environ, RK_CLOCK="libm")
            cmd = [sys.executable, os.path.abspath(__file__), "--device", device, "--tests", "8", "--walkers", str(n),
                   "--s8-identity-child", "--no-bngsim", "--out", os.devnull] + (["--gpu", args.gpu] if args.gpu else [])
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            for line in r.stdout.splitlines():
                if line.startswith("S8IDENT "):
                    ident.update(json.loads(line[8:]))
            if r.returncode != 0 and not ident:
                say("    identity child (RK_CLOCK=libm) failed: %s" % (r.stderr.strip().splitlines() or ["?"])[-1])
        say("\n=== 8. Models without functions: compact kernel before this change against the new one (%s, %d walkers, million events per second, best of %d)%s"
            % (device.upper(), n, 1 if child else 3, "" if child or sk.CLOCK == "libm" else "; identity under RK_CLOCK=libm in a child process"))
        for name in ("exmisa", "Motivating_example", "fceri_ji"):
            m = load(name)
            tau = 3000.0 / m.propensities(m.x0)[0].sum()
            nbm.choose_scale(m, 8 * tau, 5, lambda m_: sk.CpuEngine3(m_, 6))
            pool = sk.CpuEngine3(m, 6).segment(np.tile(m.x0, (min(n, 1024), 1)), 41, 5 * tau, 2)["X"]
            X = pool[np.arange(n) % len(pool)]
            cap = ck.capacity_for(int((pool > 0).sum(1).max()), m.ns, 3.0)
            best, last = {"old": 0.0, "new": 0.0}, {}
            engs = {"old": (ck0.GpuEngine5 if device == "gpu" else ck0.CpuEngine5)(m, cap), "new": (ck.GpuEngine5 if device == "gpu" else ck.CpuEngine5)(m, cap)}
            for e in engs.values():
                segment(e, X[:256], 3, tau / 20, device)
            # Both kernels must be run with the same number of launches: a walker's clock restarts at each launch, so a
            # different split gives different (equally valid) trajectories. The split is fixed here, generously.
            chunks = 1
            if device == "gpu":
                o = engs["old"].segment(X, 60, tau / 20, 1)
                chunks = max(2, int(math.ceil(3.0 * o["seconds"] * 20)))
            for rnd in range(1 if child else 3):
                for label in ("old", "new"):
                    o = engs[label].segment(X, 61, tau, chunks)
                    best[label] = max(best[label], o["events"].sum() / o["seconds"] / 1e6); last[label] = o
            same = bool((last["old"]["X"] == last["new"]["X"]).all() and (last["old"]["events"] == last["new"]["events"]).all())
            if child:
                print("S8IDENT " + json.dumps({name: same}), flush=True)
                continue
            if sk.CLOCK != "libm":
                same = bool(ident.get(name, False))       # old = new from the child under the old clock
            extra = ""
            if device == "gpu":                                 # and the new kernel on the GPU against the CPU, same seeds
                oc = ck.CpuEngine5(m, cap).segment(X[:256], 71, tau, 2); og = engs["new"].segment(X[:256], 71, tau, 2)
                gc = bool((oc["X"] == og["X"]).all() and (oc["events"] == og["events"]).all())
                extra = " | new kernel, GPU = CPU: %s" % gc
                same = same and gc
            say("    %-19s before %.1f | now %.1f (%+.0f%%) | identical results: %s (%d launches each)%s  %s"
                % (name, best["old"], best["new"], 100 * (best["new"] / best["old"] - 1), same, chunks, extra, check(same, "old=new " + name)))

    # ------------------------------------------------------------------ 10. large sample against bngsim
    if "10" in tests and have_bng:
        # Test 3 compares fceri_ji_fn with 4,000 bngsim runs; the firing counts vary by 47% between runs, so that sample
        # resolves about 1%. This is the same comparison with many more runs. bngsim's replicate k uses seed + k, so the
        # batches are given seeds far apart (two batches with nearby seeds would repeat runs).
        name = "fceri_ji_fn"
        m = load(name)
        T = 15000.0 / m.propensities(m.x0)[0].sum()
        set_scale(m, T)
        fr = np.nonzero(m.rfun >= 0)[0]
        w = m.groups["RecSykPS"]
        per, nb_, nw = (250, 2, 2) if quick else (500, 48, 12)
        say("\n=== 10. %s against bngsim, large sample (%d bngsim runs in batches with separate seeds; %d walkers of ours, compact kernel, CPU)" % (name, per * nb_, 8000 * nw))
        eng = ck.CpuEngine5(m, ck.capacity_for(120, m.ns, 2.0))
        f1, e1, g1 = [], [], []
        t0 = time.time()
        for part in range(nw):
            o = eng.segment(np.tile(m.x0, (8000, 1)), 9000 + part, T, 1, count=True)
            if o["flag"] is not None:
                raise RuntimeError("kernel flag %r" % o["flag"])
            f1.append(o["counts"][:, fr].sum(1).astype(float)); e1.append(o["events"].astype(float)); g1.append(o["X"].astype(float) @ w); del o
        t1 = time.time() - t0
        f2, e2, g2 = [], [], []
        t0 = time.time()
        for part in range(nb_):
            b = nbm.bngsim_run(os.path.join(MODELS, name + ".net"), T, per, max(1, os.cpu_count() or 1), stats=True, seed=100000 * (part + 1))
            f2.append(b["counts"][:, fr].sum(1).astype(float)); e2.append(b["counts"].sum(1).astype(float)); g2.append(b["final"] @ w); del b
        t2 = time.time() - t0
        f1, e1, g1, f2, e2, g2 = [np.concatenate(v) for v in (f1, e1, g1, f2, e2, g2)]

        def line(label, a, b):
            se = math.sqrt(a.var() / len(a) + b.var() / len(b))
            z = (a.mean() - b.mean()) / se
            say("    %-36s ours %.3f | bngsim %.3f | difference %+.2f%% +- %.2f%% (z %+.2f)" % (label, a.mean(), b.mean(), 100 * (a.mean() / b.mean() - 1), 100 * se / b.mean(), z))
            return z
        zs = [line("firings of the functional reactions", f1, f2), line("RecSykPS at the end", g1, g2), line("events (bngsim: sum of its counts)", e1, e2)]
        say("    ours %.0f s, bngsim %.0f s  %s" % (t1, t2, check(max(abs(v) for v in zs) < 4.0, "large sample " + name)))

    say("\n%s" % ("All checks passed." if not failures else "FAILED: " + "; ".join(failures)))
    say("Wrote %s" % say.f.name)
    return 1 if failures else 0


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
        print("The checks stopped with an error; the message above was saved to error_log.txt")
        code = 1
    sys.exit(code)
