"""
Benchmark against rebop (https://pypi.org/project/rebop/), a Rust stochastic simulator with Python bindings,
on the same networks and the same evolved states as the other comparisons, on CPU.

rebop runs Gillespie's direct method and recomputes every reaction's rate at every event (no dependency
graph), choosing the reaction from the running sums. That is the design of our generated-code kernel; rebop
does it in double precision. It has two modes:
  - the Python package (pip install rebop): the network is held as data and interpreted at every event;
  - a Rust macro that turns the network into straight-line code at compile time (rebop_rust.py; needs cargo).
    This is the like-for-like comparison for our generated-code kernel. It is run when cargo is found.

For each model:
  - the conversion is checked first (small models: mean final counts against our kernel from the same start);
  - an ensemble is evolved for 20 segments with our CPU kernel, and every tool is timed over one further segment
    from those states (bngsim evolves its own state for the same time, as in net_bench.py);
  - bngsim's fixed cost per call is measured with a near-zero time span and taken off; rebop's is cancelled by
    timing runs of two lengths (a near-zero span underestimates it).
Events are counted by our kernel (the tools simulate the same process, so the same number on average).

Run:  python rebop_bench.py [--quick] [--models a,b,c] [--procs N]
"""
import argparse, math, os, sys, time, traceback, warnings
import numpy as np
import numba as nb
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import species_kernel as sk
from ezgillespz import compact_kernel as ck
from ezgillespz import codegen_kernel as cg
import rebop_rust as rr

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")


def rebop_expr(model, a, names):
    """A parsed rate expression as text rebop reads (it knows + - * / ^, exp, max, min): observables are written out
    as sums of species, functions are expanded."""
    kind = a[0]
    if kind == "num":
        return "%r" % float(a[1]) if a[1] >= 0 else "(0 - %r)" % float(-a[1])
    if kind == "obs":
        w = model.obs_w[a[1]]; nz = np.nonzero(w)[0]
        return "(" + " + ".join(names[k] if w[k] == 1 else "%d * %s" % (w[k], names[k]) for k in nz) + ")" if len(nz) else "0.0"
    if kind == "fun":
        return rebop_expr(model, model.fun_ast[a[1]], names)
    if kind == "un":
        if a[1] != "-":
            raise ValueError("rebop has no logical operators")
        return "(0 - %s)" % rebop_expr(model, a[2], names)
    if kind == "bin":
        if a[1] not in ("+", "-", "*", "/", "^"):
            raise ValueError("rebop has no comparisons or logical operators")
        return "(%s %s %s)" % (rebop_expr(model, a[2], names), a[1], rebop_expr(model, a[3], names))
    if a[1] in ("exp",) and len(a[2]) == 1:
        return "exp(%s)" % rebop_expr(model, a[2][0], names)
    if a[1] in ("min", "max") and len(a[2]) == 2:
        return "%s(%s, %s)" % (a[1], rebop_expr(model, a[2][0], names), rebop_expr(model, a[2][1], names))
    raise ValueError("rebop has no %s()" % a[1])


def rebop_system(model):
    """The network as a rebop system. Law of mass action: BioNetGen's rate constants carry over unchanged (both
    multiply the constant by x(x-1) for a repeated reactant). A functional rate law is given to rebop as the text
    of the whole rate: the function times the reactant counts. Fixed species are put back by each reaction."""
    import rebop
    names = ["S%d" % k for k in range(model.ns)]
    s = rebop.Gillespie()
    for k in names:
        s.gillespie.add_species(k)                       # fixes the order of the species
    for j in range(model.nr):
        prod = [p for p in model.products[j] if not model.fixed[p]] + [r for r in model.reactants[j] if model.fixed[r]]
        if model.rfun[j] < 0:
            rate = float(model.rates[j])
        else:
            rate, seen = rebop_expr(model, model.rate_fn[model.rfun[j]], names), {}
            for r in model.reactants[j]:
                rate += " * %s" % names[r] if r not in seen else " * (%s - %d)" % (names[r], seen[r])
                seen[r] = seen.get(r, 0) + 1
        s.add_reaction(rate, [names[r] for r in model.reactants[j]], [names[p] for p in prod])
    return s, names


def mean_check(mean_a, var_a, n_a, mean_b, var_b, n_b):
    """Largest |z| between the species means of two samples. The standard error uses the two samples' pooled
    variance: with separate variances, a species that is rare (or almost never changes) and happens to show no
    variation in the smaller sample gets a standard error that is far too small."""
    pooled = (n_a * var_a + n_b * var_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1.0 / n_a + 1.0 / n_b))
    ok = se > 0
    if not ok.any():
        return 0.0, 0
    return float(np.abs((mean_a - mean_b)[ok] / se[ok]).max()), int(ok.sum())


def _rebop_worker(job):
    """Runs in its own process: one rebop run of length tau from each given state, and one of length tau/4.
    The difference between the two is three quarters of the events with every fixed cost of a call cancelled
    (rebop rebuilds the system and the result set every time; a near-zero time span underestimates that cost).
    Returns the seconds for the events of a full run and the fixed seconds per call, both summed over the states."""
    name, states, tau, seed, sparse = job
    model = nbm.NetModel(open(os.path.join(MODELS, name + ".net")).read(), name)
    s, names = rebop_system(model)
    keep = [names[0]]

    def loop(span):
        dt = 0.0
        for r, x in enumerate(states):
            init = {names[k]: int(v) for k, v in enumerate(x) if v}
            t0 = time.perf_counter()
            s.run(init, span, 1, rng=seed + r, sparse=sparse, var_names=keep)
            dt += time.perf_counter() - t0
        return dt
    loop(tau * 1e-9)
    full = min(loop(tau), loop(tau))
    quarter = min(loop(tau / 4), loop(tau / 4))
    events = max(full - quarter, 0.05 * full) / 0.75
    return events, max(full - events, 0.0)


def rebop_parallel(name, pool, tau, per, procs, sparse, seed=1):
    jobs = [(name, pool[(np.arange(per) + k * per) % len(pool)], tau, seed + 1000 * k, sparse) for k in range(procs)]
    outs = nbm._pool(_rebop_worker, jobs)
    return {"runs_per_s": sum(per / ev for ev, _ in outs),
            "call_overhead_ms": 1e3 * float(np.mean([ov for _, ov in outs])) / per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="exmisa,erk_activation,Motivating_example,metapop_sir_100,fceri_ji,egfr_net,multisite_phos,fceri_gamma")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--events", type=float, default=5000.0)
    ap.add_argument("--rust-max", type=int, default=700, help="largest network (reactions) compiled with rebop's Rust macro")
    ap.add_argument("--rust-dir", default=os.path.join(ROOT, "build", "_rebop_rust"))
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_rebop.txt"))
    args = ap.parse_args()
    say = nbm.Tee(args.out)
    import rebop
    procs = args.procs or max(1, os.cpu_count() or 1)
    target = 1000.0 if args.quick else args.events
    pre = 5 if args.quick else 20
    try:
        import bngsim
        have_bng = True
    except Exception:
        have_bng = False
    say("rebop %s%s; numba %s; %d threads/processes for the all-core figures" % (rebop.__version__, "; bngsim " + bngsim.__version__ if have_bng else "", nb.__version__, procs))
    say("rebop's compiled mode (Rust macro): %s" % ("networks up to %d reactions" % args.rust_max if rr.available() else "skipped, no Rust toolchain (cargo) on this machine"))
    say("Evolved ensembles (%d segments), about %.0f events per walker per segment. Fixed cost per call taken off for rebop and bngsim." % (pre, target))

    for name in args.models.split(","):
        path = os.path.join(MODELS, name + ".net")
        say("\n=== %s" % name)
        try:
            m = nbm.NetModel(open(path).read(), name)
            a0 = m.propensities(m.x0)[0].sum()
            tau = target / a0
            pilot = lambda m_: sk.CpuEngine3(m_, 6)
            for _ in range(6):
                peak, evm = nbm.choose_scale(m, tau, 5, pilot)
                if evm <= 0 or 0.7 <= evm / target <= 1.4:
                    break
                tau *= target / evm
            t_pre = tau * pre
            nbm.choose_scale(m, t_pre + 2 * tau, 5, pilot)
            long3 = sk.CpuEngine3(m, 6)
            pool = long3.segment(np.tile(m.x0, (256, 1)), 41, t_pre, 4)["X"]
            tau_e = tau
            for _ in range(4):
                o = long3.segment(pool, 43, tau_e, 1); ev_e = float(o["events"].mean())
                if ev_e <= 0 or 0.7 <= ev_e / target <= 1.4:
                    break
                tau_e *= target / ev_e
            m.set_scale(62 - 5 - int(math.ceil(math.log2(float(o["max_total"].max()) / 2.0 ** m.scale_bits))))
            say("    %d species, %d reactions; %.0f species present per walker; %.0f events per walker per segment" % (m.ns, m.nr, (pool > 0).sum(1).mean(), ev_e))

            # ---- the conversion: mean final counts from the model's initial state, rebop against our kernel
            if m.nr <= 400 and not args.quick:
                s, names = rebop_system(m)
                R = 1000
                s.gillespie.set_init({names[k]: int(v) for k, v in enumerate(m.x0) if v})
                F = np.zeros((R, m.ns))
                for r in range(R):                        # rebop's own module directly: no result tables to build
                    res = s.gillespie.run(tau, 1, params={}, seed=7000 + r, sparse=True, var_names=None)[1]
                    F[r] = [res[nm][-1] for nm in names]
                eng = ck.CpuEngine5(m, ck.capacity_for(m.ns, m.ns)); X = eng.segment(np.tile(m.x0, (20000, 1)), 5, tau, 1)["X"].astype(float)
                zc, nc = mean_check(F.mean(0), F.var(0), R, X.mean(0), X.var(0), len(X))
                say("    conversion check, %d rebop runs against 20,000 of ours: largest |z| of a species mean %.1f over %d species" % (R, zc, nc))

            # ---- our CPU engines, one thread and all threads
            cap = ck.capacity_for(int((pool > 0).sum(1).max()), m.ns, 3.0)
            engines = {"compact": ck.CpuEngine5(m, cap)}
            if m.nr <= 130:
                engines["generated"] = cg.CpuEngineG(m)
            ours, each = {}, {}
            for threads, n in ((1, 2000 if m.nr < 1000 else 500), (procs, max(16000, 4000 * procs) if m.nr < 1000 else max(4000, 1000 * procs))):
                nb.set_num_threads(min(threads, nb.config.NUMBA_NUM_THREADS))
                X = pool[np.arange(n) % len(pool)]
                best = (0.0, "")
                for kind, eng in engines.items():
                    eng.segment(X[:64], 1, tau_e / 50, 1)
                    r = max((lambda q: q["events"].sum() / q["seconds"])(eng.segment(X, 51 + k, tau_e, 1)) for k in range(3))
                    if threads == 1:
                        each[kind] = r
                    if r > best[0]:
                        best = (r, kind)
                ours[threads] = best
            nb.set_num_threads(nb.config.NUMBA_NUM_THREADS)

            # ---- rebop: one process, then all
            reb = {}
            dense_ok = m.nr * m.ns <= 2e6
            for sparse in ((False, True) if dense_ok else (True,)):
                dt, ov = _rebop_worker((name, pool[:1], tau_e / 20, 1, sparse))
                per_run = dt * 20 + ov
                per = int(max(1, min(40, 8.0 / max(per_run, 1e-6))))
                if per_run > 120:
                    say("    rebop (%s): about %.0f s per run; skipped" % ("sparse" if sparse else "dense", per_run)); continue
                one = rebop_parallel(name, pool, tau_e, per, 1, sparse)
                allc = rebop_parallel(name, pool, tau_e, per, procs, sparse)
                reb[sparse] = (one["runs_per_s"] * ev_e, allc["runs_per_s"] * ev_e, one["call_overhead_ms"])
            rb = max(reb.items(), key=lambda kv: kv[1][0]) if reb else None

            # ---- rebop compiled with its Rust macro (one core), with the same conversion check
            rc = None
            if rr.available() and m.nr <= args.rust_max:
                try:
                    exe, sec = rr.build(m, args.rust_dir)
                    note = ""
                    if not args.quick:
                        o = rr.run(exe, np.tile(m.x0, (2000, 1)), tau)
                        eng = ck.CpuEngine5(m, ck.capacity_for(m.ns, m.ns)); X = eng.segment(np.tile(m.x0, (20000, 1)), 5, tau, 1)["X"].astype(float)
                        note = "; check against ours from the initial state: largest |z| of a species mean %.1f over %d species" % mean_check(o["mean"], o["var"], o["runs"], X.mean(0), X.var(0), len(X))
                    rc = rr.timed(exe, pool, tau_e, 1.0 if args.quick else 3.0) * ev_e
                    say("    rebop compiled (Rust macro): built in %.0f s%s" % (sec, note))
                except Exception as e:
                    say("    rebop compiled (Rust macro): not run (%s)" % str(e).strip().splitlines()[-1][:160])

            # ---- bngsim: one process, then all
            bn = None
            if have_bng:
                per = 4 if m.nr > 1000 else 40
                b1 = nbm.bngsim_parallel(path, tau_e, per, 1, t_pre=t_pre); ba = nbm.bngsim_parallel(path, tau_e, per, procs, t_pre=t_pre)
                bn = (b1["replicates_per_s"] * ev_e, ba["replicates_per_s"] * ev_e)

            say("    microseconds per event on one core:  ours %.3f (%s) | rebop, Python %s | rebop, compiled %s | bngsim %s"
                % (1e6 / ours[1][0], ours[1][1], "%.3f (%s)" % (1e6 / rb[1][0], "sparse" if rb[0] else "dense") if rb else "-",
                   "%.3f" % (1e6 / rc) if rc else "-", "%.3f" % (1e6 / bn[0]) if bn else "-"))
            say("    our engines on one core, microseconds per event: " + ", ".join("%s %.3f" % (k, 1e6 / v) for k, v in each.items()))
            say("    million events per second, all cores: ours %.1f (%s) | rebop, Python %s | bngsim %s"
                % (ours[procs][0] / 1e6, ours[procs][1], "%.3g" % (rb[1][1] / 1e6) if rb else "-", "%.3g" % (bn[1] / 1e6) if bn else "-"))
            if rb:
                line = "    ours / rebop (Python): %.1fx on one core, %.1fx on all" % (ours[1][0] / rb[1][0], ours[procs][0] / rb[1][1])
                if rc:
                    line += "; ours / rebop (compiled): %.2fx on one core" % (ours[1][0] / rc)
                if bn:
                    line += "; rebop / bngsim: %.3gx on one core, %.3gx on all" % (rb[1][0] / bn[0], rb[1][1] / bn[1])
                say(line + "; rebop's fixed cost per call %.1f ms" % rb[1][2]
                    + ("; dense %.3f, sparse %.3f us per event" % (1e6 / reb[False][0], 1e6 / reb[True][0]) if len(reb) == 2 else ""))
        except Exception:
            say("    FAILED: %s" % traceback.format_exc().strip().splitlines()[-1])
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
