"""
Scaling sweep: throughput against ensemble size, from a few hundred walkers up to what the GPU's memory holds.

Answers three questions per GPU: how many walkers it takes to fill it (saturation), where it overtakes all the CPU
cores of its node (break-even), and the largest ensemble that fits. The RTX 5060 numbers in docs/RESULTS.md stop at
256,000 walkers (net_bench) or 1,000,000 (cross_bench); a 40-96 GB datacenter GPU holds far more.

Per model: the fixed-point scale and segment length come from gg.prepare(); an evolved pool of walkers is made on the
CPU (`--pre-segments` segments of about `--events` events, as net_bench does); larger ensembles repeat the pool. Each
kernel is then timed on the GPU at doubling ensemble sizes (best of `--repeats`), stopping when the next size would
need more than `--gpu-memory-fraction` of free GPU memory, more than `--max-seconds`, or fails to allocate. The same
kernels are timed on all CPU threads at a few sizes for the break-even.

`--max-launch-seconds` splits a segment into launches that each take about that long (1 s keeps a desktop GPU's
display watchdog quiet and matches the RTX 5060 runs); 0 = one launch per segment, which is what a datacenter GPU
allows. Run both to see what the split costs.

Run:  python benchmarks/scaling_bench.py [--models exmisa,fceri_ji] [--kernels auto] [--smoke]
"""
import argparse, json, math, os, sys, time, traceback
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
from _paths import ROOT, RESULTS
import numpy as np
import numba as nb

import ezgillespz as gg
from ezgillespz import compact_kernel as ck, species_kernel as sk, codegen_kernel as cg, network as nw
from ezgillespz.network import choose_scale, Tee

GENERATED_MAX_REACTIONS = 400


class Flagged(Exception):
    pass


def host_available_bytes():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 8 * 2 ** 30


def gpu_free_bytes():
    try:
        from numba import cuda
        free, total = cuda.current_context().get_memory_info()
        return free, total
    except Exception:
        return 4 * 2 ** 30, 4 * 2 ** 30


def kernels_for(model, wanted):
    if wanted != "auto":
        return wanted.split(",")
    ks = ["compact"]
    if model.nr <= GENERATED_MAX_REACTIONS:
        ks.insert(0, "generated")
    if not model.has_functions:
        ks.append("species-centred")
    return ks


def make(kind, model, device, cap):
    if kind == "generated":
        return cg.GpuEngineG(model) if device == "gpu" else cg.CpuEngineG(model)
    if kind == "compact":
        return ck.GpuEngine5(model, cap) if device == "gpu" else ck.CpuEngine5(model, cap)
    if kind == "species-centred":
        return sk.GpuEngine3(model, 6) if device == "gpu" else sk.CpuEngine3(model, 6)
    if kind == "reaction-centred":
        return nw.GpuEngine2(model, 6) if device == "gpu" else nw.CpuEngine2(model, 6)
    raise ValueError(kind)


def check(o):
    flag = o.get("flag") or ck.flag_of(o["events"])
    if flag:
        raise Flagged(flag)
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="exmisa,Motivating_example,fceri_ji,fceri_gamma")
    ap.add_argument("--kernels", default="auto", help="comma-separated, or auto (generated up to 400 reactions, compact, species-centred)")
    ap.add_argument("--events", type=float, default=5000.0, help="events per walker per segment, about")
    ap.add_argument("--pre-segments", type=int, default=20, help="segments that evolve the starting pool")
    ap.add_argument("--pool", type=int, default=1024, help="distinct evolved walkers; larger ensembles repeat them")
    ap.add_argument("--min-walkers", type=int, default=512)
    ap.add_argument("--max-walkers", type=int, default=0, help="0: until memory or time runs out")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-seconds", type=float, default=60.0, help="skip a size projected to take longer than this per repeat")
    ap.add_argument("--max-launch-seconds", type=float, default=1.0, help="0: one launch per segment")
    ap.add_argument("--gpu-memory-fraction", type=float, default=0.8)
    ap.add_argument("--host-memory-fraction", type=float, default=0.4)
    ap.add_argument("--no-cpu", action="store_true", help="skip the CPU baseline")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes, for testing the script")
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_scaling.json"))
    args = ap.parse_args()
    if args.smoke:
        args.events, args.pre_segments, args.pool, args.min_walkers = 50.0, 2, 32, 8
        args.max_walkers = args.max_walkers or 64
        args.repeats = 1
    say = Tee(os.path.splitext(args.out)[0] + ".txt")
    import env_report
    nthreads = nb.config.NUMBA_NUM_THREADS
    gpu = gg.gpu_available()
    R = {"version": 1, "settings": vars(args), "env": env_report.collect(gpu=gpu), "models": {}}

    def save():
        with open(args.out, "w") as f:
            json.dump(R, f, indent=1, default=float)

    dev0 = ((R["env"].get("gpu") or {}).get("numba_devices") or [{}])[0]
    say("scaling_bench: GPU %s (%.1f GB); CPU %s, %d threads; launch cap %s"
        % (dev0.get("name", "none"), dev0.get("memory_total_GB", 0), R["env"]["cpu"].get("model", "?"), nthreads,
           ("%.1f s" % args.max_launch_seconds) if args.max_launch_seconds > 0 else "none (one launch per segment)"))
    if not gpu:
        say("No GPU visible: only the CPU baseline will run.")
    save()

    for name in args.models.split(","):
        M = R["models"][name] = {}
        say("\n=== %s" % name)
        try:
            model = gg.load_net(name)
            headroom = 5
            for attempt in range(4):
                try:
                    # segment length and scale from the initial state, then a scale that covers the whole evolution
                    tau = gg.prepare(model, args.events, headroom_bits=headroom)
                    t_pre = tau * args.pre_segments
                    evolve = lambda m_: ck.CpuEngine5(m_, ck.capacity_for(m_.ns, m_.ns))
                    choose_scale(model, t_pre + 2 * tau, headroom, evolve)
                    long_ = evolve(model)
                    sd = 1000 * (sum(map(ord, name)) % 997)
                    pool = check(long_.segment(gg.tile(model.x0, args.pool), 41 + sd, t_pre, 4))["X"]
                    tau_e = tau
                    for _ in range(4):                    # same target events per walker from the evolved state
                        o = check(long_.segment(pool[:min(args.pool, 256)], 43 + sd, tau_e, 1))
                        ev = float(o["events"].mean())
                        if ev <= 0 or 0.7 <= ev / args.events <= 1.4:
                            break
                        tau_e *= args.events / ev
                    peak = float(o["max_total"].max()) / 2.0 ** model.scale_bits
                    bits = 62 - headroom - int(math.ceil(math.log2(max(peak, 1e-300))))
                    model.set_scale(bits)
                    break
                except (Flagged, OverflowError):
                    headroom += 6
                    say("  fixed-point overflow while preparing; retrying with %d bits of headroom" % headroom)
            else:
                raise RuntimeError("could not prepare the evolved ensemble")
            present = int(max((pool > 0).sum(1).max(), (model.x0 > 0).sum()))
            cap = ck.capacity_for(present, model.ns, 2.0)
            M.update({"species": model.ns, "reactions": model.nr, "tau": tau_e, "scale_bits": model.scale_bits,
                      "pool": args.pool, "pre_segments": args.pre_segments, "slots": cap,
                      "events_per_walker": ev, "cpu": {}, "gpu": {}})
            say("  %d species, %d reactions; evolved pool of %d after %d segments; tau %.4g (~%.0f events per walker); "
                "scale 2^%d; %d slots" % (model.ns, model.nr, args.pool, args.pre_segments, tau_e, ev, model.scale_bits, cap))
            pool_rows = lambda n: np.arange(n) % len(pool)
            kinds = kernels_for(model, args.kernels)

            # ---- CPU baseline, all threads
            cpu_best = 0.0
            if not args.no_cpu:
                sizes_cpu = [args.min_walkers] if args.smoke else sorted({max(256, nthreads * 16), max(1024, nthreads * 64)})
                for kind in kinds:
                    if kind == "generated" and model.nr > GENERATED_MAX_REACTIONS:
                        continue
                    eng = make(kind, model, "cpu", cap)
                    eng.segment(gg.tile(model.x0, 8), 1, tau_e / 50)                    # compile
                    rows = M["cpu"][kind] = []
                    for n in sizes_cpu:
                        best = None
                        for r in range(args.repeats):
                            o = check(eng.segment(np.ascontiguousarray(pool[pool_rows(n)]), 7 + r + sd, tau_e))
                            if best is None or o["seconds"] < best["seconds"]:
                                best = o
                        rate = float(best["events"].sum()) / best["seconds"]
                        rows.append({"walkers": n, "seconds": best["seconds"], "events": int(best["events"].sum()),
                                     "events_per_s": rate})
                        cpu_best = max(cpu_best, rate)
                        say("  CPU %-16s %9d walkers: %10.2f M events/s" % (kind, n, rate / 1e6))
                    del eng
                    save()
                M["cpu_best_events_per_s"] = cpu_best

            # ---- GPU, doubling sizes
            if gpu:
                for kind in kinds:
                    rows = M["gpu"][kind] = []
                    try:
                        eng = make(kind, model, "gpu", cap)
                        eng.segment(gg.tile(model.x0, 64), 1, tau_e / 200)             # compile and warm up
                        bpw = eng.bytes_per_walker()
                        dense_bpw = model.ns * 4 * (1 if kind == "compact" else 3)       # host copies of the counts
                        probe_n = min(256, args.min_walkers)

                        def run(n, seed, tau_, chunks):
                            if kind == "compact":
                                return check(eng.segment(pool, seed, tau_, chunks, rows=pool_rows(n), dense_out=False))
                            return check(eng.segment(np.ascontiguousarray(pool[pool_rows(n)]), seed, tau_, chunks))

                        o = run(probe_n, 2, tau_e / 20, 1)
                        walker_s = max(o["seconds"], 1e-6) / max(o["events"].mean(), 1.0) * ev   # one walker, whole segment
                        rate = None
                        n = args.min_walkers
                        while True:
                            if args.max_walkers and n > args.max_walkers:
                                break
                            free, total = gpu_free_bytes()
                            if n * bpw > free * args.gpu_memory_fraction:
                                say("  GPU %-16s %9d walkers: stop, needs %.1f GB of %.1f GB free" % (kind, n, n * bpw / 2 ** 30, free / 2 ** 30))
                                M.setdefault("stopped", {})[kind] = "gpu memory"; break
                            if n * dense_bpw > host_available_bytes() * args.host_memory_fraction:
                                say("  GPU %-16s %9d walkers: stop, host memory" % (kind, n))
                                M.setdefault("stopped", {})[kind] = "host memory"; break
                            est = walker_s * 1.5 if rate is None else max(walker_s * 1.5, n * ev * 1.3 / rate)
                            if est > args.max_seconds:
                                say("  GPU %-16s %9d walkers: stop, projected %.0f s per repeat" % (kind, n, est))
                                M.setdefault("stopped", {})[kind] = "time"; break
                            chunks = 1 if args.max_launch_seconds <= 0 else max(1, int(math.ceil(est / args.max_launch_seconds)))
                            try:
                                best = None
                                for r in range(args.repeats):
                                    o = run(n, 100 + n + r + sd, tau_e, chunks)
                                    if best is None or o["seconds"] < best["seconds"]:
                                        best = o
                            except Flagged:
                                raise
                            except Exception as e:                    # out of memory, launch failure
                                say("  GPU %-16s %9d walkers: stop, %s" % (kind, n, repr(e)[:120]))
                                M.setdefault("stopped", {})[kind] = repr(e)[:200]; break
                            r_ = float(best["events"].sum()) / best["seconds"]
                            rate = r_ if rate is None else max(rate, r_)
                            rows.append({"walkers": n, "launches": chunks, "seconds": best["seconds"],
                                         "events": int(best["events"].sum()), "events_per_s": r_,
                                         "bytes_per_walker": bpw, "gpu_memory_GB": n * bpw / 2 ** 30})
                            say("  GPU %-16s %9d walkers: %10.2f M events/s%s, %d launches, %.2f s, %.2f GB"
                                % (kind, n, r_ / 1e6, (" (%5.1fx CPU)" % (r_ / cpu_best)) if cpu_best else "", chunks,
                                   best["seconds"], n * bpw / 2 ** 30))
                            save()
                            n *= 2
                        del eng
                    except Flagged as e:
                        say("  GPU %-16s flagged walkers (%s): this kernel is skipped for this model" % (kind, e))
                        M.setdefault("stopped", {})[kind] = "flag: %s" % e
                    except Exception:
                        M.setdefault("errors", {})[kind] = traceback.format_exc()
                        say("  GPU %-16s FAILED: %s" % (kind, traceback.format_exc().strip().splitlines()[-1]))
                    # summary for this kernel
                    if rows:
                        peak = max(rows, key=lambda r: r["events_per_s"])
                        sat = next(r for r in rows if r["events_per_s"] >= 0.9 * peak["events_per_s"])
                        be = next((r["walkers"] for r in rows if cpu_best and r["events_per_s"] > cpu_best), None)
                        M.setdefault("summary", {})[kind] = {"peak_events_per_s": peak["events_per_s"], "peak_walkers": peak["walkers"],
                                                       "walkers_at_90pct_of_peak": sat["walkers"], "break_even_walkers": be,
                                                       "largest_walkers": rows[-1]["walkers"]}
                        say("  GPU %-16s peak %.2f M events/s at %d walkers; 90%% of peak from %d; beats the CPU node from %s; largest run %d"
                            % (kind, peak["events_per_s"] / 1e6, peak["walkers"], sat["walkers"], be if be else "-", rows[-1]["walkers"]))
                    save()
        except Exception:
            M["error"] = traceback.format_exc()
            say("  FAILED: %s" % M["error"].strip().splitlines()[-1])
        save()
    say("\nWrote %s" % args.out)


if __name__ == "__main__":
    main()
