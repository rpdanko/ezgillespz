"""
The rule-level kernel on the GPU, changed one step at a time.

A review of the GPU port found design choices carried over from the network kernels that cost the GPU in particular.
Each is removed in turn here (the ladder), so the effect of each change is visible:

  A  as first ported: rule rates through tables, every slot scanned, sums rewritten species by species,
     a species-to-slot table as long as the network, 64-bit copy numbers, slots in order of species number
  B  + rule rates as generated code (the change tested in rule_cost.py)
  C  + the net change of the sums stored per reaction (entries that cancel are never written)
  D  + lean state: a small hash index instead of the network-long table, 32-bit copy numbers
  E  + tighter slot capacity (2 x present + 16 instead of 3 x present + 32)
  F  + slots sorted by copy number, largest first, at the start of each segment
  G  + bitmap: only the slots whose species match the pattern are visited
  H  F with the walker arrays transposed in memory (item, walker): walkers side by side read side by side
  I  G transposed likewise
  J, K  F and G with only the pattern sums and corrections transposed (what every walker reads at the same position);
        slots, hash index and bitmaps one row per walker           (second run: --steps FGHIJKLM)
  L, M  F and G with the sums and the slots transposed; hash index and bitmaps one row per walker

A to E keep the slot order, so they must give identical results; F to M use the sorted order and must give identical
results among themselves; the two groups must agree statistically, and with the compact kernel. The GPU must
reproduce the CPU exactly.

Then, for the best of F to M that was run: other ensemble sizes, and 8 live walkers per lockstep group of 32 instead of 32
(how much a group loses by waiting for its slowest member).

Run:  python rule_gpu.py      (writes results_rule_gpu.txt)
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
#          label  rules        species   update     state   tight  order    layout
LADDER = [("A", "table",     "scan",   "species", "wide", False, "index", "aos"),
          ("B", "generated", "scan",   "species", "wide", False, "index", "aos"),
          ("C", "generated", "scan",   "net",     "wide", False, "index", "aos"),
          ("D", "generated", "scan",   "net",     "lean", False, "index", "aos"),
          ("E", "generated", "scan",   "net",     "lean", True,  "index", "aos"),
          ("F", "generated", "scan",   "net",     "lean", True,  "count", "aos"),
          ("G", "generated", "bitmap", "net",     "lean", True,  "count", "aos"),
          ("H", "generated", "scan",   "net",     "lean", True,  "count", "soa"),
          ("I", "generated", "bitmap", "net",     "lean", True,  "count", "soa"),
          ("J", "generated", "scan",   "net",     "lean", True,  "count", "sums"),
          ("K", "generated", "bitmap", "net",     "lean", True,  "count", "sums"),
          ("L", "generated", "scan",   "net",     "lean", True,  "count", "slots"),
          ("M", "generated", "bitmap", "net",     "lean", True,  "count", "slots")]
CPU_STEPS = "BFG"
WHAT = {"A": "as first ported", "B": "+ generated rates", "C": "+ net change of sums", "D": "+ lean state", "E": "+ tighter capacity",
        "F": "+ slots sorted by copy number", "G": "+ bitmap", "H": "F transposed", "I": "G transposed",
        "J": "F, only the sums transposed", "K": "G, only the sums transposed", "L": "F, sums and slots transposed", "M": "G, sums and slots transposed"}


def z_of(a, b):
    a, b = a.astype(float), b.astype(float)
    return (a.mean() - b.mean()) / math.sqrt(a.var() / len(a) + b.var() / len(b) + 1e-300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="fceri:1,fceri:100,egfr:0.01,egfr:1,bcr:0.1")
    ap.add_argument("--devices", default="gpu,cpu")
    ap.add_argument("--steps", default="ABCDEFGHI")
    ap.add_argument("--walkers-cpu", type=int, default=16000)
    ap.add_argument("--walkers-gpu", type=int, default=64000)
    ap.add_argument("--sizes", default="16000,128000", help="further GPU ensemble sizes for the best step")
    ap.add_argument("--events", type=float, default=5000.0)
    ap.add_argument("--evolve", type=int, default=200)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_rule_gpu.txt"))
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
    sizes = [128] if args.smoke else [int(v) for v in args.sizes.split(",") if v]
    say("CPU threads: %d. Million events per second, best of 3; nanoseconds of wall time per walker-event in brackets." % nb.get_num_threads())
    failures, loaded = [], {}
    for case in args.cases.split(","):
        name, k = case.split(":"); k = float(k)
        try:
            if name not in loaded:
                rm = rk.RuleModel.load(rb.RULES, name); loaded[name] = (rm, rm.net.x0.copy())
            rm, x0 = loaded[name]; m = rm.net
            m.x0 = np.rint(x0 * k).astype(np.int32)
            pool, tau_e, present = rb.prepare(rm, target, pre)
            caps = {False: min(m.ns, 3 * present + 32), True: min(m.ns, 2 * present + 16)}
            say("\n=== %s x %g: %d rules, %d patterns, %d species in the network; up to %d species present per walker" % (rb.LABEL.get(name, name), k, rm.R, rm.P, m.ns, present))
            for device in devices:
                n = nwalk[device]; gpu = device == "gpu"
                X = pool[np.arange(n) % len(pool)]

                def engine(step):
                    _, rules, species, update, state, tight, order, layout = step
                    if gpu:
                        return rk.GpuEngineR(rm, caps[tight], rules, species, 5, update, state, order, layout)
                    return rk.CpuEngineR(rm, caps[tight], rules, species, 5, update, state, order)

                def timed(e, Xr, chunks, seed=61):
                    e.segment(Xr[:256], 3, tau_e / 20, 1)
                    best, last = float("inf"), None
                    for rnd in range(3):
                        o = e.segment(Xr, seed, tau_e, chunks)
                        if o["flag"] is not None:
                            raise RuntimeError("kernel flag %r" % o["flag"])
                        best = min(best, 1e9 * o["seconds"] / o["events"].sum()); last = o
                    return best, last

                steps = [s for s in LADDER if s[0] in args.steps and (gpu or (s[0] in CPU_STEPS))]
                chunks = 1
                if gpu:                                      # launches of about a second or less, set by the slowest step, the same for all
                    e0 = engine(steps[0]); e0.segment(X[:256], 3, tau_e / 20, 1)
                    o = e0.segment(X, 60, tau_e / 20, 1)
                    chunks = max(1, int(math.ceil(3.0 * o["seconds"] * 20)))
                say("  %s, %d walkers, %d launch(es) per segment" % (device.upper(), n, chunks))
                res = {}
                for s in steps:
                    e = engine(s); res[s[0]] = timed(e, X, chunks) + (e.bytes_per_walker(),)
                    ref = res[steps[0][0]][0]
                    say("    %s  %-30s %7.1f  (%6.2f ns)  %5.2fx   %6d bytes per walker" % (s[0], WHAT[s[0]], 1e3 / res[s[0]][0], res[s[0]][0], ref / res[s[0]][0], res[s[0]][2]))
                # ---- checks
                same = lambda a, b: bool((res[a][1]["X"] == res[b][1]["X"]).all() and (res[a][1]["events"] == res[b][1]["events"]).all())
                g1 = [s[0] for s in steps if s[6] == "index"]; g2 = [s[0] for s in steps if s[6] == "count"]
                id1 = all(same(g1[0], q) for q in g1[1:]) if g1 else True
                id2 = all(same(g2[0], q) for q in g2[1:]) if g2 else True
                tc, oc = timed((ck.GpuEngine5 if gpu else ck.CpuEngine5)(m, ck.capacity_for(present, m.ns, 3.0)), X, chunks, 161)   # its own seeds: an independent sample
                zs = [z_of(res[g[0]][1]["events"], oc["events"]) for g in (g1, g2) if g]
                ok = id1 and id2 and all(abs(z) < 5.0 for z in zs)
                extra = ""
                if gpu and g2:                               # the GPU against the CPU, same seeds, sorted order
                    s = next(q for q in steps if q[0] == g2[-1]); s_cpu = (s[0], s[1], s[2], s[3], s[4], s[5], s[6], "aos")
                    og = engine(s).segment(X[:256], 71, tau_e, 2)
                    oh = rk.CpuEngineR(rm, caps[s[5]], s_cpu[1], s_cpu[2], 5, s_cpu[3], s_cpu[4], s_cpu[6]).segment(X[:256], 71, tau_e, 2)
                    eq = bool(og["flag"] is None and oh["flag"] is None and (og["X"] == oh["X"]).all() and (og["events"] == oh["events"]).all())
                    extra = "; GPU (%s) = CPU: %s" % (s[0], eq); ok = ok and eq
                if not ok:
                    failures.append("%s %s" % (case, device))
                say("    compact kernel, same ensemble  %7.1f  (%6.2f ns)" % (1e3 / tc, tc))
                say("    checks: %s; events per walker against the compact kernel: z %s%s"
                    % ("; ".join("%s identical: %s" % ("".join(q), v) for q, v in ((g1, id1), (g2, id2)) if q), ", ".join("%+.1f" % z for z in zs), extra))
                # ---- the best sorted step: other ensemble sizes, and fewer live walkers per lockstep group
                if gpu and g2:
                    bl = min(g2, key=lambda q: res[q][0]); s = next(q for q in steps if q[0] == bl); e = engine(s)
                    line = []
                    for n2 in sizes:
                        try:
                            X2 = pool[np.arange(n2) % len(pool)]
                            t2, _ = timed(e, X2, max(1, int(math.ceil(chunks * n2 / n))))
                            line.append("%d walkers %.1f (%.2f ns)" % (n2, 1e3 / t2, t2))
                        except Exception as ex:
                            line.append("%d walkers: %s" % (n2, str(ex).splitlines()[0][:60]))
                    say("    step %s at other ensemble sizes: %s" % (bl, " | ".join(line)))
                    X8 = np.zeros_like(X); live = (np.arange(n) % 32) < 8
                    X8[live] = pool[np.arange(int(live.sum())) % len(pool)]
                    o8 = None
                    for rnd in range(3):
                        o = e.segment(X8, 61, tau_e, chunks)
                        if o["flag"] is not None:
                            raise RuntimeError("kernel flag %r" % o["flag"])
                        if o8 is None or o["seconds"] < o8["seconds"]:
                            o8 = o
                    r8 = o8["events"].sum() / o8["seconds"] / 1e6
                    say("    step %s with 8 live walkers per lockstep group (the other 24 idle): %.1f million events/s; wall time per group and event: %.0f ns with 8 live, %.0f ns with 32"
                        % (bl, r8, 8e3 / r8, 32 * res[bl][0]))
        except Exception:
            say("    %s: FAILED: %s" % (case, traceback.format_exc().strip().splitlines()[-1])); failures.append(case)
    say("\n%s" % ("All checks passed." if not failures else "PROBLEMS: " + "; ".join(failures)))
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
