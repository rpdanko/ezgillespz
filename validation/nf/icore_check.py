"""
The indexed core (lazy_model core_pick="indexed"): each walker keeps chunk sums over every pattern's list of core
species (32 entries per chunk), so a species pick scans the chunk sums and then one chunk, instead of the whole list.
The running totals are the plain scan's, so the same species is chosen: the indexed kernels must give exactly the
walkers and dictionaries of the linear ones.

  1. identity: CPU linear, CPU indexed, GPU linear, GPU indexed: identical walkers and dictionaries (several models,
     core sizes, lane counts, event budgets)
  2. speed, whole cell: walkers evolved to t = 3, 10 and 20 s (8,192 on the GPU, states kept in icore_state_t*.npz so a
     second run starts from them), compacted with the commonest species first (afresh for every run, so each starts
     from the same dictionary), then 65,536 copies on the GPU (core
     1,024 / 2,048 / 4,096 / 8,192, linear against indexed, warm segments of 0.1 s) and 16,384 on the CPU

  python validation/nf/icore_check.py [--parts 1] [--walkers 2000]        (writes results/results_icore_check.txt)
  (part 2, whole-cell speed, needs the development repository's gpu_audit.py and tcr_scan_bench.py)
"""
import argparse, math, os, sys, time, traceback, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
HERE = os.path.dirname(os.path.abspath(__file__))
from _nfpaths import ROOT, RESULTS
from ezgillespz import MODELS_DIR
import numpy as np
from ezgillespz import network as nbm


def run(model, n, ev_per, core, budget, device="cpu", lanes=8, seed=3, pick="linear"):
    from ezgillespz.nf import lazy_model as lz
    lm = lz.LazyRuleModel(os.path.join(MODELS_DIR, "nfsim", "%s.xml" % model))
    a0 = lm.total_rate(lm.x0); lm.set_scale(62 - 14 - int(math.ceil(math.log2(a0))))
    S, out, info = None, [], []
    for seg, cap in enumerate((96, 320)):
        eng = lz.LazyCpuEngine(lm, cap, rules="incr", species="scan", core=core, core_pick=pick) if device == "cpu" else \
            lz.LazyGpuEngine(lm, cap, rules="incr", species="scan", lanes=lanes, core=core, core_pick=pick)
        if S is None:
            S = eng.start(n)
        SID, CNT, N = S
        if SID.shape[1] < cap:
            SID = np.pad(SID, ((0, 0), (0, cap - SID.shape[1]))); CNT = np.pad(CNT, ((0, 0), (0, cap - CNT.shape[1])))
        o = eng.segment(SID, CNT, N, seed + seg, ev_per / a0, chunks=1, defer=True, budget=budget)
        if o["flag"] is not None:
            raise RuntimeError("%s: flag %s" % (model, o["flag"]))
        S = (o["SID"], o["CNT"], o["N"]); out += [o["SID"], o["CNT"], o["N"], o["events"], o["max_total"]]
        info.append(o["launches"])
        if seg == 0:                                             # a compaction with the commonest species first, as the runner does
            lm, [S], _ = lz.compact(lm, [S], order="copies")
    return out + [np.array([lm.ns, lm.stats["entries"]])], info


CASES = [("fceri_x1", 4, 64, 0), ("fceri_x1", 8, 256, 300), ("egfr_x1", 8, 8, 0), ("egfr_x1", 4, 4, 250), ("bcr_x0.1", 8, 16, 300),
         ("tcr", 8, 64, 0), ("tcr", 8, 256, 300), ("tcr", 16, 1024, 0), ("tcr", 4, 32, 500), ("tcr", 8, 4096, 0), ("tcr", 2, 100, 0)]


def part1(say, n=2000, ev=4000.0, gpu=True, cases=None):
    say("1. identity: CPU linear / CPU indexed%s, %d walkers, %g events per walker per segment, 2 segments (compacted between)"
        % (" / GPU linear / GPU indexed" if gpu else "", n, ev))
    bad = 0
    for model, lanes, core, budget in (cases or CASES):
        try:
            ref, _ = run(model, n, ev, core, budget, "cpu", pick="linear")
            res = [("CPU indexed", run(model, n, ev, core, budget, "cpu", pick="indexed")[0])]
            if gpu:
                res += [("GPU linear", run(model, n, ev, core, budget, "gpu", lanes, pick="linear")[0]),
                        ("GPU indexed", run(model, n, ev, core, budget, "gpu", lanes, pick="indexed")[0])]
            same = [len(ref) == len(b) and all(np.array_equal(x, y) for x, y in zip(ref, b)) for _, b in res]
            bad += not all(same)
            say("   %-9s lanes %2d, core %4d, budget %3d: %s (dictionary %d species, events %d)"
                % (model, lanes, core, budget, ", ".join("%s %s" % (nm, "identical" if s else "DIFFERENT") for (nm, _), s in zip(res, same)),
                   int(ref[-1][0]), int(ref[3].sum() + ref[8].sum())))
        except Exception:
            bad += 1
            say("   %-9s lanes %d core %d: FAILED %s" % (model, lanes, core, traceback.format_exc().strip().splitlines()[-1][:200]))
    say("   " + ("ALL IDENTICAL" if bad == 0 else "%d CASES DIFFER OR FAILED" % bad))
    return bad


def states(say, xml):
    """Whole-cell walkers at t = 3, 10, 20 s (8,192, evolved on the GPU with core 1,024), from disk when kept."""
    import tcr_scan_bench as tsb, gpu_audit as ga          # development repository: part 2 runs there
    from ezgillespz.nf import lazy_model as lz
    looks = (3.0, 10.0, 20.0)
    paths = [os.path.join(HERE, "icore_state_t%g.npz" % t) for t in looks]
    if all(os.path.exists(p) for p in paths):
        for t, p in zip(looks, paths):
            yield t, ga.load_state(p, xml)
        return
    lm = lz.LazyRuleModel(xml)
    state, t = None, 0.0
    for look, p in zip(looks, paths):
        t1 = time.perf_counter()
        say("   evolving 8,192 walkers on the GPU (core 1,024) from t = %g to %g s ..." % (t, look))
        r = tsb.run_ours(lm, 8192, look - t, 0.5, "gpu", 1000 + int(t * 10), kw=dict(core=1024), gc_cap=2_000_000, start=state, t0_label=t)
        lm, state, t = r["lm"], r["state"], look
        say("   ... %.0f s" % (time.perf_counter() - t1))
        ga.save_state(p, lm, state, lm.scale_bits)
        yield look, (lm, state)


def part2(say):
    import gpu_audit as ga                                   # development repository: part 2 runs there
    from ezgillespz.nf import tcr_fx, lazy_model as lz
    xml = tcr_fx.make(1.0)[0]
    say("2. speed, whole cell: linear against indexed core pick (warm segments of 0.1 s; GPU 65,536 walkers, CPU 16,384)")
    tau, n = 0.1, 65536
    b = max(1000, int(min(1e5, 1.5e8 / n)))
    for t, (lm, state) in states(say, xml):
        fresh = lambda: lz.compact(lm, [state], order="copies")          # every run starts from the same compacted dictionary
        lmc, [st0], info = fresh()
        C = int(st0[0].shape[1]); N0 = st0[2]
        say("\n   t = %g s: walkers hold %.0f species on average (%d at most); %d species held by some walker; %d slots"
            % (t, N0.mean(), N0.max(), info["after"], C))
        for core in (1024, 4096):
            DC = min(core, lmc.ns)
            tb = lz.icore_tables(lmc, DC)
            ln = np.diff(tb[0])
            say("     core %d: core-list entries %d (longest pattern list %d), chunk sums %d per walker (%.0f MB for %d walkers; core counts %.0f MB)"
                % (core, int(tb[0][-1]), int(ln.max()), int(tb[3][-1]), tb[3][-1] * 8 * n / 1e6, n, DC * 4 * n / 1e6))
        say("  %-44s | %7s | %7s | %6s | ..." % ("run", "walkers", "wall s", "M ev/s"))
        for core, pick in ((1024, "linear"), (1024, "indexed"), (2048, "linear"), (2048, "indexed"), (4096, "linear"), (4096, "indexed"), (8192, "indexed")):
            try:
                lmc, [st0], _ = fresh()
                stg = ga.tile(st0, n)
                free0 = gpu_free()
                ga.gpu_seg(lmc, C, stg, tau, 1, budget=b, core=core, core_pick=pick)
                o, wall, audit = ga.gpu_seg(lmc, C, stg, tau, 1, budget=b, core=core, core_pick=pick)
                ga.report(say, "GPU, core %d %s (warm)" % (core, pick), n, o, wall, audit)
                say("      (GPU memory free before the run: %.1f GB; dictionary after it: %d species)" % (free0 / 1e9, lmc.ns))
            except Exception:
                say("   GPU core %d %s FAILED: %s" % (core, pick, traceback.format_exc().strip().splitlines()[-1][:200]))
            stg = None; gpu_free()
        for core, pick in ((1024, "linear"), (1024, "indexed"), (4096, "linear"), (4096, "indexed")):
            try:
                lmc, [st0], _ = fresh()
                stc = ga.tile(st0, 16384)
                eng = lz.LazyCpuEngine(lmc, C, rules="incr", species="scan", core=core, core_pick=pick)
                eng.segment(*stc, 4242, tau)
                tt = time.perf_counter(); o = eng.segment(*stc, 4242, tau); w = time.perf_counter() - tt
                say("   CPU (16 threads), 16,384 walkers, core %4d %-7s (warm): %.1f M events/s" % (core, pick, float(o["events"].sum()) / w / 1e6))
            except Exception:
                say("   CPU core %d %s FAILED: %s" % (core, pick, traceback.format_exc().strip().splitlines()[-1][:200]))


def gpu_free():
    """Free GPU memory after releasing what earlier runs left (Numba frees device arrays lazily; on Windows a card
    that runs short pages to system memory and slows down instead of failing)."""
    import gc
    from numba import cuda
    gc.collect()
    ctx = cuda.current_context()
    ctx.deallocations.clear()
    return ctx.get_memory_info()[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="12")
    ap.add_argument("--walkers", type=int, default=2000)
    ap.add_argument("--events", type=float, default=4000.0)
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args()
    if os.environ.get("NUMBA_ENABLE_CUDASIM") == "1":
        from ezgillespz.nf import coop_rule_kernel
        coop_rule_kernel.install_simulator_warp_functions()
    say = nbm.Tee(os.path.join(RESULTS, "results_icore_check.txt"))
    say("Indexed core. %s" % time.strftime("%Y-%m-%d %H:%M"))
    for k, fn in (("1", lambda s: part1(s, args.walkers, args.events, not args.cpu_only)), ("2", part2)):
        if k in args.parts:
            t0 = time.perf_counter()
            try:
                fn(say)
            except Exception:
                say("  part %s FAILED: %s" % (k, traceback.format_exc().strip().splitlines()[-1][:200]))
            say("   (part %s: %.0f s)" % (k, time.perf_counter() - t0))
    say("Finished %s." % time.strftime("%Y-%m-%d %H:%M"))
    return 0


if __name__ == "__main__":
    with np.errstate(over="ignore", invalid="ignore"):
        sys.exit(main())
