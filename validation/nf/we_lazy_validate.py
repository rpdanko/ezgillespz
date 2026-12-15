"""
The weighted-ensemble loop without a network (we_lazy.py), checked on multi-species models.

Weighted ensemble must leave every average unchanged: at each iteration the weighted mean of an observable equals its
mean in plain simulation at the same time. As we_rule_validate.py, with the generate-as-you-go loop as the tested side:

  reference   plain simulation from BioNetGen's generated network: many equally weighted walkers in one bin; three
              independent simulations pooled (compact kernel twice, rule-level kernel once), compared with each other first
  tested      LazyWeightedEnsemble runs binned along one observable, started from the XML model and nothing else
              (runs on one model share the lazy tables, which only grow)

z-scores of the weighted means of several observables at every iteration. As in we_rule_validate.py, batches scatter
somewhat more than a normal z-score suggests (a comparison between 3 and 5 in one batch is not evidence of a fault);
a problem is reported only beyond 5.

Run:  python validation/nf/we_lazy_validate.py [--device cpu|gpu]      (writes results/results_we_lazy_validate.txt)
"""
import argparse, math, os, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from _nfpaths import ROOT, RESULTS
from ezgillespz import MODELS_DIR
from ezgillespz import network as nbm
from ezgillespz import rule_kernel as rk
import rule_bench as rb
from ezgillespz import weighted_ensemble as we
from ezgillespz.nf import we_lazy as wl
from ezgillespz.nf import lazy_model as lz

CASES = {"fceri": (1.0, ["RecPbeta", "RecPgamma", "RecSyk", "LynFree"]), "egfr": (0.01, ["RP", "Dimers", "ShcP", "R_Grb2", "Shc_Grb"])}


class OneBin:
    nbins = 1

    def assign(self, pc):
        return np.zeros(len(pc), np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--models", default="fceri,egfr")
    ap.add_argument("--runs", type=int, default=192)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--events", type=float, default=400.0)
    ap.add_argument("--per-bin", type=int, default=16)
    ap.add_argument("--reference", type=int, default=20000)
    ap.add_argument("--tail", type=int, default=16, help="GPU: walkers left running when a segment moves to the CPU (small, so that the GPU does most of the work at these ensemble sizes)")
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_we_lazy_validate.txt"))
    args = ap.parse_args()
    say = nbm.Tee(args.out)
    say("Weighted-ensemble loop without a network (generate as you go), device %s: weighted means against plain simulation of BioNetGen's network" % args.device)
    worst = 0.0
    for name in args.models.split(","):
        k, obs = CASES[name]
        rm = rk.RuleModel.load(rb.RULES, name); m = rm.net
        m.x0 = np.rint(m.x0 * k).astype(np.int32)
        tau = args.events / m.propensities(m.x0)[0].sum()
        t0 = time.time(); refs = []
        for engine, seed in (("compact", 999), ("compact", 777), ("rule", 555)):
            ref = we.WeightedEnsemble(m, obs, OneBin(), args.reference, tau, engine=engine, device="cpu", seed=seed, rule_model=rm)
            spread = []
            ref.run(args.iterations, lambda s: spread.append((s.last["pcoord"].mean(0), s.last["pcoord"].var(0) / len(s.last["pcoord"]), s.last["pcoord"][:, 0].copy())))
            refs.append((np.array([a for a, _, _ in spread]), np.array([b for _, b, _ in spread]), spread[args.iterations // 2][2]))
        ref_mean = np.mean([r[0] for r in refs], 0); ref_var = np.mean([r[1] for r in refs], 0) / len(refs)
        common = ref_mean >= 0.5
        zr = [np.abs(((refs[i][0] - refs[j][0]) / np.sqrt(refs[i][1] + refs[j][1] + 1e-300))[common]).max() for i in range(3) for j in range(i + 1, 3)]
        worst = max(worst, float(max(zr)))
        edges = np.unique(np.quantile(refs[0][2], np.linspace(0, 1, 9)[1:-1]))
        say("\n=== %s x %g: network %d species, %d reactions (reference only); %d rules; segment of about %.0f events; reference 3 x %d walkers (%.0f s)"
            % (rb.LABEL.get(name, name), k, m.ns, m.nr, rm.R, args.events, args.reference, time.time() - t0))
        say("    the three plain simulations against each other: largest |z| %s" % ", ".join("%.1f" % v for v in zr))
        say("    bins along %s with edges %s; %d walkers per bin; observables %s" % (obs[0], " ".join("%g" % e for e in edges), args.per_bin, ", ".join(obs)))
        bins = we.RectBins([edges] + [np.array([])] * (len(obs) - 1))
        xml = os.path.join(MODELS_DIR, "nfsim", "%s_x%g.xml" % (name, k))
        t0 = time.time()
        lm = lz.LazyRuleModel(xml)
        weights = lambda s: (s.last["weights"][:, None] * s.last["pcoord"]).sum(0)
        runs = []; nw = []; tm = {}
        for r in range(args.runs):
            sim = wl.LazyWeightedEnsemble(None, obs, bins, args.per_bin, tau, lm=lm, device=args.device, seed=args.seed0 + r, tail=args.tail)
            runs.append(np.array(sim.run(args.iterations, weights))); nw.append(sim.n_walkers[-1])
            for kk, v in sim.timing.items():
                tm[kk] = tm.get(kk, 0.0) + v
        A = np.array(runs)
        mean = A.mean(0); var = A.var(0, ddof=1) / args.runs
        ok = common & ((var + ref_var) > 0)
        z = (mean - ref_mean)[ok] / np.sqrt((var + ref_var)[ok])
        worst = max(worst, float(np.abs(z).max()))
        zfull = np.where(ok, (mean - ref_mean) / np.sqrt(var + ref_var + 1e-300), 0.0)
        far = ["%s at iteration %d: %.2f against %.2f (z %+.1f)" % (obs[d], it + 1, mean[it, d], ref_mean[it, d], zfull[it, d]) for it, d in np.argwhere(np.abs(zfull) > 3)]
        last = ", ".join("%s %.2f (reference %.2f)" % (o, mean[-1, d], ref_mean[-1, d]) for d, o in enumerate(obs))
        say("    lazy loop    %d runs of about %.0f walkers: %d comparisons, root mean square z %.2f, largest |z| %.1f, beyond 3: %d | last iteration: %s (%.0f s)"
            % (args.runs, np.mean(nw), z.size, math.sqrt((z ** 2).mean()), np.abs(z).max(), int((np.abs(z) > 3).sum()), last, time.time() - t0))
        say("                 tables at the end: %d species, %d reactions, %d dictionary entries; time in all runs: %s"
            % (lm.ns, lm.stats["reactions"], lm.stats["entries"], ", ".join("%s %.1f s" % (kk, v) for kk, v in tm.items())))
        if far:
            say("                 beyond 3: " + "; ".join(far))
    verdict = ("All weighted means agree with plain simulation (no |z| above 3)." if worst <= 3.0 else
               "No fault shown: the largest |z| is %.1f (between 3 and 5 happens by chance in batches of this size; repeat with --runs, --seed0)." % worst if worst < 5.0 else
               "PROBLEM: a weighted mean is off by |z| = %.1f" % worst)
    say("\n" + verdict)
    say("Wrote %s" % args.out)
    return 0 if worst < 5.0 else 1


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    try:
        with np.errstate(over="ignore"):
            code = main()
    except Exception:
        tb = traceback.format_exc(); print(tb)
        open(os.path.join(RESULTS, "error_log.txt"), "w").write(tb)
        code = 1
    sys.exit(code)
