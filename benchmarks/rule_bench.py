"""
The rule-level population kernel (rule_kernel.py) against the compact kernel, on the CPU and on the GPU.

Three models from Gupta & Mendes (2018): FceRI (3,744 species, 58,276 reactions), EGFR (356 / 3,749) and
BCR (1,122 / 24,388), at several molecule numbers. The rule-level kernel uses only each rule's pattern sums to
compute rates (22, 39 and 59 rules) and looks the products up in a dictionary; the network BioNetGen generated
stands in for a rule engine.

The rule-level kernel runs in its fastest measured form (generated rates, net update, lean state, slots sorted by copy
number; on the GPU the memory layout is chosen from the slot capacity), with or without the bitmap, whichever a short
timing finds faster for the case.

For each model and amount:
  - an ensemble is evolved with the rule-level kernel on the CPU;
  - both kernels are timed over one further segment from those states (million events per second, best of 3);
  - the two kernels are compared (events per walker), and the rule-level kernel on the GPU must reproduce the
    CPU exactly from the same seeds.

Run:  python rule_bench.py      (writes results_rule.txt)
"""
import argparse, math, os, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
import numba as nb
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import compact_kernel as ck
from ezgillespz import rule_kernel as rk

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = os.path.join(ROOT, "models", "rules")
LABEL = {"fceri": "FceRI", "egfr": "EGFR", "bcr": "BCR"}


def prepare(rm, target, pre):
    """Evolves 256 walkers from the model's current starting state for `pre` segments of about `target` events with
    the rule-level CPU kernel, then sets the fixed-point scale of both the rule model and its network from the
    largest total rate seen. Returns the evolved states, the segment length and the largest number of species present."""
    m = rm.net
    tau = target / m.propensities(m.x0)[0].sum()
    for _ in range(6):
        peak, evm = rk.choose_scale(rm, tau, 6)
        if evm <= 0 or 0.7 <= evm / target <= 1.4:
            break
        tau *= target / evm
    pool = np.tile(m.x0, (256, 1)); tau_e = tau
    cpu_r = rk.CpuEngineR(rm, m.ns)
    for seg in range(pre):                                       # evolve; keep the segment near the target number of events
        o = cpu_r.segment(pool, 41 + seg, tau_e, 1)
        if o["flag"] == "overflow":
            rm.set_scale(rm.scale_bits - 3); cpu_r = rk.CpuEngineR(rm, m.ns); continue
        if o["flag"] is not None:
            raise RuntimeError("kernel flag %r" % o["flag"])
        pool = o["X"]; ev = float(o["events"].mean())
        if ev > 0 and not 0.7 <= ev / target <= 1.4:
            tau_e *= target / ev
    present = int((pool > 0).sum(1).max())
    peak = float(cpu_r.segment(pool, 7, tau_e, 1)["max_total"].max()) / 2.0 ** rm.scale_bits
    rm.set_scale(62 - 5 - int(math.ceil(math.log2(peak))))
    m.set_scale(62 - 5 - int(math.ceil(math.log2(peak))))        # the compact kernel reads the same network
    return pool, tau_e, present


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="fceri:1,fceri:10,fceri:100,egfr:0.01,egfr:1,bcr:0.01,bcr:0.1",
                    help="model:factor, the factor multiplying every initial amount in the model file")
    ap.add_argument("--devices", default="cpu,gpu")
    ap.add_argument("--walkers-cpu", type=int, default=16000)
    ap.add_argument("--walkers-gpu", type=int, default=64000)
    ap.add_argument("--events", type=float, default=5000.0)
    ap.add_argument("--evolve", type=int, default=200, help="segments used to evolve the starting ensemble")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_rule.txt"))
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
    if args.threads:
        nb.set_num_threads(args.threads)
    target = 60.0 if args.smoke else args.events
    pre = 3 if args.smoke else args.evolve
    nwalk = {"cpu": 256 if args.smoke else args.walkers_cpu, "gpu": 64 if args.smoke else args.walkers_gpu}
    say("CPU threads: %d. Million events per second, best of 3; ensembles evolved for %d segments of about %.0f events per walker." % (nb.get_num_threads(), pre, target))
    failures, loaded = [], {}
    for case in args.cases.split(","):
        name, k = case.split(":"); k = float(k)
        try:
            if name not in loaded:
                t0 = time.time()
                rm = rk.RuleModel.load(RULES, name)
                loaded[name] = (rm, rm.net.x0.copy())
                m = rm.net
                say("\n=== %s: %d species, %d reactions in the network; as rules: %d rules, %d reactant patterns, %d dictionary entries (read in %.0f s)"
                    % (LABEL.get(name, name), m.ns, m.nr, rm.R, rm.P, rm.n_keys, time.time() - t0))
            rm, x0 = loaded[name]; m = rm.net
            m.x0 = np.rint(x0 * k).astype(np.int32)                     # the amounts enter only through the starting state
            pool, tau_e, present = prepare(rm, target, pre)
            capR = min(m.ns, 2 * present + 16)
            capC = ck.capacity_for(present, m.ns, 3.0)
            say("  %s x %g: %d molecules; up to %d species present per walker; largest rounding of a rate constant %.1e (rules), %.1e (reactions)"
                % (LABEL.get(name, name), k, int(m.x0.sum()), present, rm.rate_rounding, m.rate_rounding))
            for device in devices:
                n = nwalk[device]; gpu = device == "gpu"
                X = pool[np.arange(n) % len(pool)]
                e_rule, probe = rk.pick_engine(rm, capR, X, tau_e, gpu)         # with or without the bitmap: whichever is faster here
                engs = {"rule": e_rule, "compact": (ck.GpuEngine5 if gpu else ck.CpuEngine5)(m, capC)}
                best, last = {}, {}
                for label, e in engs.items():
                    seed0 = 61 if label == "rule" else 161                       # independent samples
                    e.segment(X[:256], 3, tau_e / 20, 1)
                    chunks = 1
                    if gpu:                                              # launches of about a second or less
                        o = e.segment(X, 60, tau_e / 20, 1)
                        chunks = max(1, int(math.ceil(3.0 * o["seconds"] * 20)))
                    best[label] = 0.0
                    for rnd in range(3):
                        o = e.segment(X, seed0 + rnd, tau_e, chunks)
                        if o["flag"] is not None:
                            raise RuntimeError("%s kernel flag %r" % (label, o["flag"]))
                        best[label] = max(best[label], o["events"].sum() / o["seconds"] / 1e6); last[label] = o
                a, b = last["rule"]["events"].astype(float), last["compact"]["events"].astype(float)
                z = (a.mean() - b.mean()) / math.sqrt(a.var() / len(a) + b.var() / len(b) + 1e-300)
                ok = abs(z) < 5.0
                extra = ""
                if gpu:
                    oc = rk.CpuEngineR(rm, capR, species=e_rule.species).segment(X[:256], 71, tau_e, 2); og = engs["rule"].segment(X[:256], 71, tau_e, 2)
                    same = bool(oc["flag"] is None and og["flag"] is None and (oc["X"] == og["X"]).all() and (oc["events"] == og["events"]).all())
                    extra = "; GPU = CPU: %s" % same
                    ok = ok and same
                if not ok:
                    failures.append("%s x%g %s" % (name, k, device))
                say("    %-3s %6d walkers: rule-level %8.1f (%s%s) | compact %8.1f | rule-level / compact %.2f | events per walker %.0f against %.0f (z %+.1f)%s"
                    % (device.upper(), n, best["rule"], e_rule.species, ", layout " + e_rule.layout if gpu else "", best["compact"], best["rule"] / best["compact"], a.mean(), b.mean(), z, extra))
        except Exception:
            say("    %s: FAILED: %s" % (case, traceback.format_exc().strip().splitlines()[-1])); failures.append(case)
    say("\n%s" % ("All comparisons agreed." if not failures else "PROBLEMS: " + "; ".join(failures)))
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
