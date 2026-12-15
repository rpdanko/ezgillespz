"""
Where the time goes for energy models: each model and its mass-action twin on the lazy rule-level kernel (CPU),
walkers from the seeds to t_end, twice (cold: the dictionary fills; warm: it is full). Per pass: wall seconds, kernel
seconds, dictionary-fill seconds (the Rust engine), the rest (Python: setups, sorting, launches), launches, walker
misses, and at the end the dictionary's species and reactions and the kernel rule count.

  python validation/nf/energy_profile.py name=xml[:t_end] ... [--walkers 256]
  (an xml path that does not exist is looked up in nf_energy.zip's profile/ and speed/ folders, e.g.
   c300=chain300.xml:3 ctx=ctx_x100/ctx_x100.xml:4)
"""
import os, sys, time, json, argparse, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
from _nfpaths import ROOT, RESULTS, energy
import numpy as np


def run(lm, eng, n, t_end, seed, seg):
    from ezgillespz.nf import lazy_model as lz
    SID, XC, N = eng.start(n)
    t = 0.0; k = 0
    tot = {"wall": 0.0, "kernel": 0.0, "engine": 0.0, "launches": 0, "misses": 0, "events": 0.0, "setups": 0}
    t0 = time.perf_counter()
    shape0 = lm.shape_version
    while t < t_end * (1 - 1e-12):
        step = min(seg, t_end - t)
        o = eng.segment(SID, XC, N, seed + 7919 * k, step, chunks=1, defer=True, budget=0)
        if o["flag"] is not None:
            raise RuntimeError(o["flag"])
        SID, XC, N = o["SID"], o["CNT"], o["N"]
        tot["kernel"] += o["kernel_seconds"]; tot["engine"] += o["engine_seconds"]
        tot["launches"] += o["launches"]; tot["misses"] += o["walker_misses"]
        tot["events"] += float(np.asarray(o["events"], np.float64).sum())
        t += step; k += 1
    tot["wall"] = time.perf_counter() - t0
    tot["shape_changes"] = lm.shape_version - shape0
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--walkers", type=int, default=256)
    ap.add_argument("--segments", type=int, default=20)
    args = ap.parse_args()
    from ezgillespz.nf import lazy_model as lz
    print("%-16s %5s %6s | %-5s %8s %8s %8s %8s %6s %7s %6s %10s %9s" % ("model", "rules", "spec", "pass", "wall s", "kernel", "fill", "other",
          "launch", "misses", "shapes", "events", "Mev/s"))
    for spec in args.models:
        name, rest = spec.split("=", 1)
        xml, t_end = rest.rsplit(":", 1) if rest.count(":") and rest.rsplit(":", 1)[1].replace(".", "", 1).isdigit() else (rest, "1")
        t_end = float(t_end)
        if not os.path.exists(xml):
            for sub in ("profile", "speed"):
                if os.path.exists(os.path.join(energy(), sub, xml)):
                    xml = os.path.join(energy(), sub, xml); break
        t_load = time.perf_counter()
        lm = lz.LazyRuleModel(xml); lm.auto_scale()
        t_load = time.perf_counter() - t_load
        C = max(32, 1 << (len(lm.x0) - 1).bit_length())
        eng = lz.LazyCpuEngine(lm, C, rules="incr", species="scan")
        for pss, seed in (("cold", 11), ("warm", 977)):
            r = run(lm, eng, args.walkers, t_end, seed, t_end / args.segments)
            other = r["wall"] - r["kernel"] - r["engine"]
            print("%-16s %5d %6d | %-5s %8.2f %8.2f %8.2f %8.2f %6d %7d %6d %10.3g %9.2f" % (
                name, lm.R, lm.stats.get("species", lm.ns), pss, r["wall"], r["kernel"], r["engine"], other, r["launches"], r["misses"],
                r["shape_changes"], r["events"], r["events"] / max(r["kernel"], 1e-9) / 1e6))
        print("%-16s load %.2f s; dictionary %s" % ("", t_load, {k: v for k, v in lm.stats.items() if k in ("species", "reactions", "engine_seconds")}))
        try:
            tm = lm.eng.lazy_timing(); dt_ = lm.eng.lazy_timing_detail()
            print("%-16s fill: planning %.2f, rule application %.2f, interning %.2f, new species' counts %.2f, tables %.2f s; calls %d"
                  % ("", tm[0], tm[1], tm[2], tm[3], tm[4], tm[5]))
            print("%-16s       tables detail: intern %.2f, product sets %.2f, weights+checks+rows %.2f, add %.2f, insert %.2f s"
                  % ("", *dt_[:5]))
        except Exception as e:
            print("timing unavailable:", e)


if __name__ == "__main__":
    main()
