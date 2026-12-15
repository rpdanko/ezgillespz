"""
Timing of the weighted-ensemble loop at realistic ensemble sizes: where does an iteration go?

For each model the bins are artificial (a hash of the walker's state), so that every bin fills and the
ensemble reaches bins x walkers-per-bin whatever the model; the loop's costs do not depend on what
the bins mean. The time of each part of an iteration is recorded.

Run:  python we_bench.py [--device gpu|cpu] [--models a,b] [--bins 300] [--per-bin 100] [--iterations 30]
"""
import argparse, json, math, os, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
import numba as nb
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import species_kernel as sk
from ezgillespz import weighted_ensemble as we

HERE = os.path.dirname(os.path.abspath(__file__))


class HashBins:
    def __init__(self, nbins):
        self.nbins = int(nbins)

    def assign(self, pc):
        return pc[:, 0].astype(np.int64) % self.nbins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="exmisa,erk_activation,Motivating_example,fceri_ji,egfr_net,fceri_gamma")
    ap.add_argument("--model-dir", default=os.path.join(ROOT, "models"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bins", type=int, default=300)
    ap.add_argument("--per-bin", type=int, default=100)
    ap.add_argument("--iterations", type=int, default=30)
    ap.add_argument("--events", type=float, default=5000.0)
    ap.add_argument("--no-sort", action="store_true")
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_we_bench.json"))
    args = ap.parse_args()
    say = nbm.Tee(os.path.splitext(args.out)[0] + ".txt")
    R = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "bins": args.bins, "per_bin": args.per_bin, "models": {}}
    say("Weighted-ensemble loop timing: up to %d bins x %d walkers, %d iterations, about %.0f events per walker per segment"
        % (args.bins, args.per_bin, args.iterations, args.events))
    for name in args.models.split(","):
        path = os.path.join(args.model_dir, name + ".net")
        if not os.path.exists(path):
            say("\n=== %s: file not found, skipped" % name); continue
        say("\n=== %s" % name)
        M = R["models"][name] = {}
        try:
            model = nbm.NetModel(open(path).read(), name)
            # segment length for the target event count, and a pilot ensemble to place the bin edges
            tau = args.events / model.propensities(model.x0)[0].sum()
            for _ in range(6):
                peak, ev_mean = nbm.choose_scale(model, tau, 5)
                if ev_mean <= 0 or 0.7 <= ev_mean / args.events <= 1.4:
                    break
                tau *= args.events / ev_mean
            # Artificial bins: a hash of the walker's state. They have no physical meaning; they fill every bin, so the
            # ensemble reaches the intended size and the bookkeeping is exercised at that size whatever the model.
            W = np.random.default_rng(7).integers(1, 1000, size=(1, model.ns)).astype(np.float64)
            sim = we.WeightedEnsemble(model, W, HashBins(args.bins), args.per_bin, tau, device=args.device, sort=not args.no_sort)
            say("    %d species, %d reactions; %d artificial bins; device %s" % (model.ns, model.nr, args.bins, sim.device))
            warm = max(8, args.iterations // 3)
            sim.run(warm)                                        # fill the bins, let the ensemble spread, choose the engine
            if getattr(sim, "probe_report", None):
                say("    engine probe (million events/s): %s" % ", ".join("%s %.1f" % (k, v / 1e6) for k, v in sim.probe_report.items()))
            for k in sim.timing:
                sim.timing[k] = 0.0
            n0 = len(sim.flux); t0 = time.perf_counter()
            sim.run(args.iterations)
            wall = time.perf_counter() - t0
            ev = sum(sim.events[n0:]); nw = np.mean(sim.n_walkers[n0:]); T = sim.timing
            per = lambda k: 1e3 * T[k] / args.iterations
            M.update({"engine": sim.engine.kind, "device": sim.device, "walkers": float(nw), "events_per_iteration": ev / args.iterations,
                      "ms_per_iteration": 1e3 * wall / args.iterations, "ms": {k: per(k) for k in T},
                      "kernel_events_per_s": ev / T["kernel"], "loop_events_per_s": ev / wall, "probe": getattr(sim, "probe_report", None)})
            say("    engine %s; %.0f walkers in %d occupied bins (%d per bin); %.2e events per iteration" % (sim.engine.kind, nw, len(np.unique(sim.last["bins"])), sim.target_count, ev / args.iterations))
            say("    per iteration: %.1f ms = kernel %.1f + hand-over to and from the kernel %.1f + progress coordinate and bins %.1f + resampling %.1f + gathering %.1f + other %.1f"
                % (1e3 * wall / args.iterations, per("kernel"), per("propagate") - per("kernel"), per("pcoord_bins"), per("resample"), per("gather"),
                   1e3 * wall / args.iterations - per("propagate") - per("pcoord_bins") - per("resample") - per("gather")))
            say("    million events per second: kernel alone %.1f, whole loop %.1f (%.0f%% of the kernel's rate)"
                % (ev / T["kernel"] / 1e6, ev / wall / 1e6, 100 * T["kernel"] / wall))
        except Exception:
            M["error"] = traceback.format_exc()
            say("    FAILED: %s" % traceback.format_exc().strip().splitlines()[-1])
        with open(args.out, "w") as f:
            json.dump(R, f, indent=1, default=float)
    say("\nWrote %s" % args.out)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    try:
        with np.errstate(over="ignore"):
            main()
    except Exception:
        tb = traceback.format_exc(); print(tb)
        open(os.path.join(RESULTS, "error_log.txt"), "w").write(tb)
        sys.exit(1)
