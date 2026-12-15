"""
Options of the compact kernel, measured: item-major (transposed) per-walker arrays on the GPU, unsigned indices, and
slots sorted by copy number at hand-over (compact_kernel.py's docstring explains each; docs/RESULTS.md §12).

For each model and device every variant is timed from the same evolved ensemble with the same seeds (best of 3,
rounds interleaved), and checked:
  - variants without sorting must give exactly the walkers of the kernel as it is;
  - every GPU variant must give exactly the walkers of the same variant on the CPU (same seeds, 256 walkers);
  - variants with sorting give different trajectories from the same distribution: the final mean count of every
    species with a mean of at least 1, and the mean number of events, are compared with the kernel as it is
    (z-scores; with a few hundred species a largest |z| near 3.5 is normal; a problem is reported beyond 5).
The time of the sort itself (host, all CPU threads) is reported separately and is not in the event rates.

Models: the networks where the compact kernel is the kernel of choice, one with functional rate laws, and
rule-derived networks at the amounts used by tools_bench.py ("rules:egfr:1"). The .net models are evolved for --evolve
segments (20) and the rule-derived ones for --evolve-rules segments (200, as in tools_bench.py): how many species a
walker holds depends on how far it has evolved (EGFR x1: about 24 after 20 segments, about 290 after 200).

Variants are named by their parts joined with "+": "base" (no option), "u" (unsigned indices), "sort", and a layout
from compact_kernel.LAYOUTS ("sums", "scan", "slots", "core", "all"). "base" is the kernel with signed indices on both
devices (the CPU engine's default is now unsigned).

Run:  python benchmarks/compact_variants_bench.py      (writes results/results_compact_variants.txt)
"""
import argparse, math, os, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
import numba as nb
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import species_kernel as sk
from ezgillespz import compact_kernel as ck

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")
RULES = os.path.join(ROOT, "models", "rules")
TOT = {"fceri": ["Lig_tot", "Rec_tot", "Lyn_tot", "Syk_tot"], "egfr": ["egf_tot", "egfr_tot", "Grb2_tot", "Shc_tot", "Sos_tot", "Grb2_Sos_tot"], "bcr": ["p1"]}


def load(spec):
    """'egfr_net' -> models/egfr_net.net; 'rules:egfr:1' -> the rule-derived network with its amounts times 1."""
    if spec.startswith("rules:"):
        _, name, k = spec.split(":")
        m = nbm.NetModel(open(os.path.join(RULES, name + "_pat.net")).read(), "%s x%s" % (name, k))
        m.x0 = np.rint(m.x0 * float(k)).astype(np.int32)
        return m
    return nbm.NetModel(open(os.path.join(MODELS, spec + ".net")).read(), spec)


def parse(spec):
    """'base', 'u', 'sort+u+scan', ... -> engine options."""
    opt = {"layout": "rows", "unsigned": False, "sort": False}
    for tok in spec.split("+"):
        if tok in ("base", ""):
            continue
        elif tok == "u":
            opt["unsigned"] = True
        elif tok == "sort":
            opt["sort"] = True
        elif tok in ck.LAYOUTS:
            opt["layout"] = tok
        else:
            raise ValueError("unknown variant part %r (use u, sort, %s)" % (tok, ", ".join(ck.LAYOUTS)))
    return opt


def engine(m, cap, device, spec):
    o = parse(spec)
    if device == "gpu":
        return ck.GpuEngine5(m, cap, **o)
    if o["layout"] != "rows":
        raise ValueError("layouts are a GPU option: %s" % spec)
    return ck.CpuEngine5(m, cap, unsigned=o["unsigned"], sort=o["sort"])


def zmax_sorted(Xa, Xb, Ea, Eb):
    """Largest |z| between two ensembles' mean counts (species with a mean of at least 1), the number of such
    species, and z for the mean number of events."""
    ma, mb = Xa.mean(0), Xb.mean(0)
    keep = (ma >= 1) | (mb >= 1)
    se = np.sqrt(Xa[:, keep].var(0) / len(Xa) + Xb[:, keep].var(0) / len(Xb))
    z = np.where(se > 0, (ma[keep] - mb[keep]) / np.where(se > 0, se, 1), 0.0)
    ze = (Ea.mean() - Eb.mean()) / math.sqrt(Ea.var() / len(Ea) + Eb.var() / len(Eb) + 1e-300)
    return float(np.abs(z).max()) if z.size else 0.0, int(keep.sum()), float(ze)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="fceri_ji,egfr_net,multisite_phos,fceri_gamma,fceri_ji_fn,rules:egfr:1,rules:bcr:0.1")
    ap.add_argument("--devices", default="gpu,cpu")
    ap.add_argument("--gpu-variants", default="base,u,sums,scan,slots,all,sort,sort+u,sort+u+scan,sort+u+slots")
    ap.add_argument("--cpu-variants", default="base,u,sort,sort+u")
    ap.add_argument("--walkers-cpu", type=int, default=16000)
    ap.add_argument("--walkers-gpu", type=int, default=64000)
    ap.add_argument("--events", type=float, default=5000.0)
    ap.add_argument("--evolve", type=int, default=20, help="segments of evolution before timing (.net models)")
    ap.add_argument("--evolve-rules", type=int, default=200, help="segments of evolution before timing (rule-derived networks)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_compact_variants.txt"))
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
    target = 60.0 if args.smoke else args.events
    pre = 2 if args.smoke else args.evolve
    nwalk = {"cpu": 256 if args.smoke else args.walkers_cpu, "gpu": 64 if args.smoke else args.walkers_gpu}
    variants = {"gpu": args.gpu_variants.split(","), "cpu": args.cpu_variants.split(",")}
    for d in variants:
        if variants[d][0] != "base":
            variants[d] = ["base"] + [v for v in variants[d] if v != "base"]
    say("CPU threads: %d. Million events per second, best of 3; evolved ensembles, about %.0f events per walker per segment."
        % (nb.get_num_threads(), target))
    say("Variants: u = unsigned indices; sums / scan / slots / all = which per-walker arrays are transposed; sort = slots in order of copy number.")
    failures, table = [], []
    for spec in args.models.split(","):
        try:
            m = load(spec)
            pilot = (lambda m_: ck.CpuEngine5(m_, ck.capacity_for(m_.ns, m_.ns))) if m.has_functions else (lambda m_: sk.CpuEngine3(m_, 6))
            if spec.startswith("rules:"):                    # every species may appear: the pilot has a slot for each
                pilot = lambda m_: ck.CpuEngine5(m_, ck.capacity_for(m_.ns, m_.ns))
                pre = 2 if args.smoke else args.evolve_rules
            else:
                pre = 2 if args.smoke else args.evolve
            tau = target / m.propensities(m.x0)[0].sum()
            for _ in range(6):
                peak, evm = nbm.choose_scale(m, tau, 5, pilot)
                if evm <= 0 or 0.7 <= evm / target <= 1.4:
                    break
                tau *= target / evm
            nbm.choose_scale(m, (pre + 2) * tau, 5, pilot)
            t0 = time.time()
            if spec.startswith("rules:"):                    # these grow many species: evolve segment by segment, as
                pool = np.tile(m.x0, (256, 1))               # rule_bench.prepare does: capacity following, the segment
                for seg in range(pre):                       # kept near the target number of events, the scale lowered
                    cap0 = ck.capacity_for(int((pool > 0).sum(1).max()), m.ns, 2.0)      # if the total rate outgrows it
                    o = ck.CpuEngine5(m, cap0).segment(pool, 41 + seg, tau, 1)
                    if o["flag"] == "overflow":
                        m.set_scale(m.scale_bits - 3); continue
                    if o["flag"] is not None:
                        raise RuntimeError("evolving: kernel flag %r" % o["flag"])
                    pool = o["X"]; ev = float(o["events"].mean())
                    if ev > 0 and not 0.7 <= ev / target <= 1.4:
                        tau *= target / ev
                cap0 = ck.capacity_for(int((pool > 0).sum(1).max()), m.ns, 2.0)        # scale from the evolved state
                peak = float(ck.CpuEngine5(m, cap0).segment(pool, 7, tau, 1)["max_total"].max()) / 2.0 ** m.scale_bits
                m.set_scale(62 - 5 - int(math.ceil(math.log2(peak))))
            else:
                pool = pilot(m).segment(np.tile(m.x0, (256, 1)), 41, pre * tau, 4)["X"]
            present = int((pool > 0).sum(1).max())
            cap = ck.capacity_for(present, m.ns, 3.0)
            say("\n=== %s: %d species, %d reactions%s; evolved %d segments: up to %d species present per walker, capacity %d slots (%.0f s)"
                % (m.name, m.ns, m.nr, ", %d with functional rates" % int((m.rfun >= 0).sum()) if m.has_functions else "", pre, present, cap, time.time() - t0))
            for device in devices:
                n = nwalk[device]
                X = pool[np.arange(n) % len(pool)]
                gpu = device == "gpu"
                engs = {}
                for v in variants[device]:
                    engs[v] = engine(m, cap, device, v)
                    engs[v].segment(X[:256], 3, tau / 20, 1)            # compile and warm up
                chunks = 1                                              # every variant runs with the same split into launches
                if gpu:
                    o = engs["base"].segment(X, 60, tau / 20, 1)
                    chunks = max(2, int(math.ceil(3.0 * o["seconds"] * 20)))
                best, last = {v: 0.0 for v in engs}, {}
                for rnd in range(3):
                    for v, e in engs.items():
                        o = e.segment(X, 61, tau, chunks)
                        if o["flag"] is not None:
                            raise RuntimeError("variant %s: kernel flag %r" % (v, o["flag"]))
                        best[v] = max(best[v], o["events"].sum() / o["seconds"] / 1e6); last[v] = o
                ref = last["base"]
                say("  %s, %d walkers, %d launch%s per segment:" % (device.upper(), n, chunks, "es" if chunks > 1 else ""))
                for v, e in engs.items():
                    o = last[v]; notes = []
                    if not e.sort:
                        same = bool(np.array_equal(o["X"], ref["X"]) and np.array_equal(o["events"], ref["events"]))
                        notes.append("identical to base: %s" % same)
                        if not same:
                            failures.append("%s %s %s: differs from base" % (m.name, device, v))
                    else:
                        zx, ns_, ze = zmax_sorted(o["X"].astype(np.float64), ref["X"].astype(np.float64), o["events"].astype(np.float64), ref["events"].astype(np.float64))
                        ts = o.get("sort_seconds")
                        if ts is None:                                   # the CPU engine sorts inside its set-up: time the sort alone
                            SID, CNT, N = e.pack(X); t0 = time.perf_counter(); ck.sort_slots(SID, CNT, N); ts = time.perf_counter() - t0
                        notes.append("vs base: largest |z| %.1f over %d species, events z %+.1f; sort %.0f ms" % (zx, ns_, ze, 1e3 * ts))
                        if zx > 5 or abs(ze) > 5:
                            failures.append("%s %s %s: |z| %.1f / %.1f" % (m.name, device, v, zx, ze))
                    if gpu:                                             # the same variant on the CPU, same seeds
                        oc = parse(v)
                        a = ck.CpuEngine5(m, cap, unsigned=oc["unsigned"], sort=oc["sort"]).segment(X[:256], 71, tau, 2); b = e.segment(X[:256], 71, tau, 2)
                        gc = bool(np.array_equal(a["X"], b["X"]) and np.array_equal(a["events"], b["events"]))
                        notes.append("GPU = CPU: %s" % gc)
                        if not gc:
                            failures.append("%s gpu %s: GPU != CPU" % (m.name, v))
                    say("    %-14s %8.1f  (%+5.0f%%)   %s" % (v, best[v], 100 * (best[v] / best["base"] - 1), "; ".join(notes)))
                    table.append((m.name, device, v, best[v], best[v] / best["base"]))
        except Exception:
            say("    FAILED: %s" % traceback.format_exc().strip().splitlines()[-1]); failures.append(spec)
    say("\nSpeed-up against the kernel as it is (best of 3):")
    for device in devices:
        vs = variants[device]
        say("  %s   %-22s | %s" % (device.upper(), "model", " | ".join("%12s" % v for v in vs)))
        for name in dict.fromkeys(r[0] for r in table if r[1] == device):
            row = {r[2]: r[4] for r in table if r[0] == name and r[1] == device}
            say("        %-22s | %s" % (name, " | ".join("%11.2fx" % row[v] if v in row else "%12s" % "-" for v in vs)))
    say("\n%s" % ("Every check passed." if not failures else "PROBLEMS: " + "; ".join(failures)))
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
        print("The run stopped with an error; the message above was saved to results/error_log.txt")
        code = 1
    sys.exit(code)
