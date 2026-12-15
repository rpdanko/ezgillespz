"""
Whole weighted-ensemble iterations with the rule-level engine: what is left of the kernel's speed once the hand-over,
the progress coordinate, the bins, the resampling and the gathering of the new ensemble are paid for?

For each model, device and ensemble size the loop is run twice: with the rule-level engine (with or without its bitmap:
the loop's own probe picks at iteration 3) and with the compact engine. Ensemble sizes are those of a WEBNG run
(100 walkers per bin, 10 to 300 bins). The bins are artificial (a hash of the walker's state), so that every bin
fills whatever the model; the loop's costs do not depend on what the bins mean. Walkers start from one evolved state.
Two segment lengths: about 5,000 events per walker (as in the kernel benchmarks) and about 500.

Run:  python benchmarks/we_rule_bench.py      (writes results/results_we_rule.txt)
"""
import argparse, math, os, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
import numba as nb
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import rule_kernel as rk
import rule_bench as rb
from ezgillespz import weighted_ensemble as we

HERE = os.path.dirname(os.path.abspath(__file__))


class HashBins:
    def __init__(self, nbins):
        self.nbins = int(nbins)

    def assign(self, pc):
        return pc[:, 0].astype(np.int64) % self.nbins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="fceri:1,fceri:100,egfr:1,bcr:0.1")
    ap.add_argument("--devices", default="gpu,cpu")
    ap.add_argument("--bins", default="10,30,100,300")
    ap.add_argument("--per-bin", type=int, default=100)
    ap.add_argument("--events", default="5000,500", help="events per walker per segment, about")
    ap.add_argument("--iterations", type=int, default=12, help="timed iterations at 5,000 events (more for shorter segments)")
    ap.add_argument("--evolve", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_we_rule.txt"))
    args = ap.parse_args()
    say = nbm.Tee(args.out)
    devices = [d for d in args.devices.split(",") if d]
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
    bins_list = [int(v) for v in args.bins.split(",")]
    ev_list = [float(v) for v in args.events.split(",")]
    per_bin = 4 if args.smoke else args.per_bin
    if args.smoke:
        bins_list, ev_list = bins_list[:2], [60.0]
    say("CPU threads: %d. %d walkers per bin. Rates in million events per second; times in ms per iteration." % (nb.get_num_threads(), per_bin))
    failures, summary = [], []
    for case in args.cases.split(","):
        name, k = case.split(":"); k = float(k)
        try:
            rm = rk.RuleModel.load(rb.RULES, name); m = rm.net
            m.x0 = np.rint(m.x0 * k).astype(np.int32)
            pool, tau_e, present = rb.prepare(rm, 60.0 if args.smoke else 5000.0, 3 if args.smoke else args.evolve)
            base = 60.0 if args.smoke else 5000.0
            W = np.random.default_rng(7).integers(1, 1000, size=(1, m.ns)).astype(np.float64)
            say("\n=== %s x %g: %d species, %d reactions, %d rules; %d species present per walker at the start" % (rb.LABEL.get(name, name), k, m.ns, m.nr, rm.R, int((pool[0] > 0).sum())))
            for events in ev_list:
                tau = tau_e * events / base
                iters = 3 if args.smoke else int(round(args.iterations * min(4.0, math.sqrt(5000.0 / events))))
                say("  about %.0f events per walker per segment, %d timed iterations" % (events, iters))
                for nbins in bins_list:
                    row = {}
                    for device in devices:
                        for label, kw in (("rule-level", dict(engine="auto", allow=("rule", "rule+bitmap"))), ("compact", dict(engine="compact"))):
                            sim = we.WeightedEnsemble(m, W, HashBins(nbins), per_bin, tau, device=device, rule_model=rm, start=pool[0], seed=3, **kw)
                            sim.run(5 if args.smoke else 8)                      # fill the bins, choose between the rule-level variants
                            cap0 = sim.engine.cap
                            for q in sim.timing:
                                sim.timing[q] = 0.0
                            n0 = len(sim.flux); t0 = time.perf_counter()
                            sim.run(iters)
                            wall = time.perf_counter() - t0
                            ev = sum(sim.events[n0:]); nw = float(np.mean(sim.n_walkers[n0:])); T = sim.timing
                            per = lambda q: 1e3 * T[q] / iters
                            other = 1e3 * wall / iters - per("propagate") - per("pcoord_bins") - per("resample") - per("gather")
                            row[(device, label)] = ev / wall / 1e6
                            note = "" if sim.engine.cap == cap0 else " (the engine was rebuilt for more slots while timed)"
                            say("    %5.0f walkers %s %-10s [%s]: kernel alone %7.1f | whole loop %7.1f (%3.0f%%) | per iteration %7.1f ms = kernel %.1f + hand-over %.1f + coordinate and bins %.1f + resampling %.1f + gathering %.1f + other %.1f%s"
                                % (nw, device.upper(), label, sim.engine.kind + (", " + sim.engine.eng.layout if device == "gpu" and sim.engine.kind.startswith("rule") else ""),
                                   ev / T["kernel"] / 1e6, ev / wall / 1e6, 100 * T["kernel"] / wall, 1e3 * wall / iters, per("kernel"), per("propagate") - per("kernel"),
                                   per("pcoord_bins"), per("resample"), per("gather"), other, note))
                    summary.append((rb.LABEL.get(name, name), k, events, nbins * per_bin, row))
        except Exception:
            say("    %s: FAILED: %s" % (case, traceback.format_exc().strip().splitlines()[-1])); failures.append(case)
    say("\nWhole loop, million events per second:")
    cols = [(d, l) for d in devices for l in ("rule-level", "compact")]
    say("  model, amounts, events per segment, walkers | " + " | ".join("%s %s" % (d.upper(), l) for d, l in cols) + (" | best GPU / best CPU" if len(devices) == 2 else ""))
    for name, k, events, nw, row in summary:
        line = "  %s x%g, %.0f events, %d walkers | " % (name, k, events, nw) + " | ".join("%7.1f" % row.get(c, float("nan")) for c in cols)
        if len(devices) == 2:
            line += " | %.2fx" % (max(row[("gpu", l)] for l in ("rule-level", "compact")) / max(row[("cpu", l)] for l in ("rule-level", "compact")))
        say(line)
    say("\n%s" % ("Done." if not failures else "PROBLEMS: " + "; ".join(failures)))
    say("Wrote %s" % args.out)
    return 1 if failures else 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    try:
        with np.errstate(over="ignore"):
            code = main()
    except Exception:
        tb = traceback.format_exc(); print(tb)
        open(os.path.join(RESULTS, "error_log.txt"), "w").write(tb)
        print("The run stopped with an error; the message above was saved to error_log.txt")
        code = 1
    sys.exit(code)
