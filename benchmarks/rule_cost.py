"""
Where does the rule-level kernel spend an event, and does removing the suspected costs help?

Hypothesis under test: on the GPU the rule-level kernel is slow because of memory traffic in two loops,
  (a) the loop that recomputes every rule's rate at every event (per rule: two sums, a correction and three table
      entries read, one running total written), and
  (b) the walk over every slot to choose the species.

Two kinds of evidence, per model and device:
  A. Stages. The kernel is run in versions that stop each event earlier and leave the state untouched:
     clock only; + all rule rates; + choice of rule; + choice of species; + dictionary lookup; full event.
     Differences between successive stages are the time of each part.
  B. Interventions. The full event with each suspected cost removed:
     "generated" rule rates (constants as literals, each sum read once, running totals in local variables, no store);
     "bitmap" species choice (only the slots whose species match the pattern are visited);
     "blocks" species choice (the weight of every block of 16 slots is kept per pattern: block first, then slot).
     All combinations must give identical results.

What would support the hypothesis: in A, the rule-rate and species-choice parts are the largest, the rule-rate part
growing with the number of rules (22, 39, 59) and the species part with the species present; in B, the generated
rates and the bitmaps or block sums each recover a good part of that time. What would refute it: most of the time in the
update (the last stage), and little change from the interventions.

Run:  python rule_cost.py      (writes results_rule_cost.txt)
      python rule_cost.py --no-stages --compact --variants table:scan,generated:scan,generated:bitmap --out results_rule_cost2.txt
          (part B only, for the variants named, with the compact kernel timed in the same run)
"""
import argparse, math, os, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
import numba as nb
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import compact_kernel as ck
from ezgillespz import rule_kernel as rk
import rule_bench as rb

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["clock only", "+ all rule rates", "+ choice of rule", "+ choice of species", "+ dictionary", "+ update (full event)"]
VARIANTS = [("table", "scan"), ("generated", "scan"), ("table", "bitmap"), ("table", "blocks"), ("generated", "blocks")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="fceri:1,fceri:100,egfr:0.01,egfr:1,bcr:0.1")
    ap.add_argument("--devices", default="cpu,gpu")
    ap.add_argument("--walkers-cpu", type=int, default=16000)
    ap.add_argument("--walkers-gpu", type=int, default=64000)
    ap.add_argument("--events", type=float, default=5000.0)
    ap.add_argument("--evolve", type=int, default=200)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--variants", default=None, help="rules:species pairs for part B, e.g. table:scan,generated:bitmap (the first is the reference)")
    ap.add_argument("--no-stages", action="store_true", help="skip part A")
    ap.add_argument("--compact", action="store_true", help="also time the compact kernel on the same ensemble")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_rule_cost.txt"))
    args = ap.parse_args()
    say = nbm.Tee(args.out)
    devices = [d for d in args.devices.split(",") if d]
    variants = [tuple(v.split(":")) for v in args.variants.split(",")] if args.variants else VARIANTS
    if "gpu" in devices:
        from numba import cuda
        try:
            ok = cuda.is_available()
        except Exception:
            ok = False
        if ok:
            idx, names = nbm.pick_device(args.gpu)
            say("GPU %d: %s" % (idx, names[idx]))
        else:
            devices.remove("gpu"); say("No GPU found: CPU only")
    if args.threads:
        nb.set_num_threads(args.threads)
    target = 60.0 if args.smoke else args.events
    pre = 3 if args.smoke else args.evolve
    nwalk = {"cpu": 256 if args.smoke else args.walkers_cpu, "gpu": 64 if args.smoke else args.walkers_gpu}
    say("CPU threads: %d. Times are nanoseconds of wall time per event (1,000 / million events per second), best of 3." % nb.get_num_threads())
    failures, loaded = [], {}
    for case in args.cases.split(","):
        name, k = case.split(":"); k = float(k)
        try:
            if name not in loaded:
                rm = rk.RuleModel.load(rb.RULES, name); loaded[name] = (rm, rm.net.x0.copy())
            rm, x0 = loaded[name]; m = rm.net
            m.x0 = np.rint(x0 * k).astype(np.int32)
            pool, tau_e, present = rb.prepare(rm, target, pre)
            cap = min(m.ns, 3 * present + 32)
            say("\n=== %s x %g: %d rules, %d patterns; up to %d species present per walker (%d slots)" % (rb.LABEL.get(name, name), k, rm.R, rm.P, present, cap))
            for device in devices:
                n = nwalk[device]; gpu = device == "gpu"
                X = pool[np.arange(n) % len(pool)]
                Eng0 = rk.GpuEngineR if gpu else rk.CpuEngineR
                # this script times the kernel as first ported (sums rewritten per species, network-long table, slots by species number)
                Eng = lambda rm_, cap_, r_, s_, st=5: Eng0(rm_, cap_, r_, s_, st, "species", "wide", "index", **({"layout": "aos"} if gpu else {}))

                def timed(e, seed=61):
                    e.segment(X[:256], 3, tau_e / 20, 1)
                    chunks = 1
                    if gpu:
                        o = e.segment(X, 60, tau_e / 20, 1)
                        chunks = max(1, int(math.ceil(3.0 * o["seconds"] * 20)))
                    best, last = float("inf"), None
                    for rnd in range(3):
                        o = e.segment(X, seed, tau_e, chunks)
                        if o["flag"] is not None:
                            raise RuntimeError("kernel flag %r" % o["flag"])
                        best = min(best, 1e9 * o["seconds"] / o["events"].sum()); last = o
                    return best, last, chunks
                # ---- A. stages
                if args.no_stages:
                    say("  %s, %d walkers." % (device.upper(), n))
                else:
                    ns = [timed(Eng(rm, cap, "table", "scan", st))[0] for st in range(6)]
                    say("  %s, %d walkers. A. stages (table rates, scan): " % (device.upper(), n)
                        + " | ".join("%s %.2f" % (STAGES[st], ns[st]) for st in range(6)))
                    parts = [ns[0]] + [ns[st] - ns[st - 1] for st in range(1, 6)]
                    say("      share of the full event: " + ", ".join("%s %.0f%%" % (lab, 100 * p / ns[5]) for lab, p in
                        zip(["clock", "rule rates", "rule choice", "species choice", "dictionary", "update"], parts)))
                # ---- B. interventions
                res = {}
                for rules, species in variants:
                    t0 = time.time()
                    e = Eng(rm, cap, rules, species)
                    res[(rules, species)] = timed(e) + (time.time() - t0,)
                ref = res[variants[0]]
                same = all(o[2] == ref[2] and (o[1]["X"] == ref[1]["X"]).all() and (o[1]["events"] == ref[1]["events"]).all() for o in res.values()) \
                    if len({o[2] for o in res.values()}) == 1 else None
                if same is None:                             # different launch splits: compare on a common split
                    outs = [Eng(rm, cap, r_, s_).segment(X[:2048], 71, tau_e, 2) for r_, s_ in variants]
                    same = all((o["X"] == outs[0]["X"]).all() and (o["events"] == outs[0]["events"]).all() for o in outs)
                if not same:
                    failures.append("%s %s" % (case, device))
                say("      B. full event: " + " | ".join("%s rates, %s %.2f (%.0f million events/s, %.2fx)"
                    % (r_, s_, res[(r_, s_)][0], 1e3 / res[(r_, s_)][0], ref[0] / res[(r_, s_)][0]) for r_, s_ in variants)
                    + " | identical results: %s" % same)
                if args.compact:
                    tc, oc, _ = timed((ck.GpuEngine5 if gpu else ck.CpuEngine5)(m, ck.capacity_for(present, m.ns, 3.0)), 161)   # its own seeds: an independent sample
                    a, b = ref[1]["events"].astype(float), oc["events"].astype(float)
                    z = (a.mean() - b.mean()) / math.sqrt(a.var() / len(a) + b.var() / len(b) + 1e-300)
                    if abs(z) >= 5.0:
                        failures.append("%s %s compact" % (case, device))
                    say("      compact kernel, same ensemble: %.2f (%.0f million events/s) | events per walker %.0f against %.0f (z %+.1f)"
                        % (tc, 1e3 / tc, b.mean(), a.mean(), z))
        except Exception:
            say("    %s: FAILED: %s" % (case, traceback.format_exc().strip().splitlines()[-1])); failures.append(case)
    say("\n%s" % ("All variants gave identical results." if not failures else "PROBLEMS: " + "; ".join(failures)))
    say("Wrote %s" % args.out)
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
        print("The run stopped with an error; the message above was saved to error_log.txt")
        code = 1
    sys.exit(code)
