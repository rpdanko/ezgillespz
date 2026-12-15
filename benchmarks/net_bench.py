"""
GPU port of bngsim's exact stochastic solver for generated reaction networks, with a benchmark
against bngsim itself.

bngsim (https://github.com/lanl/bngsim, MIT) runs Gillespie's direct method two ways:
  - 64 reactions or fewer: recompute every propensity each event and scan them in order
  - larger networks: a dependency graph (recompute only the reactions a firing affects) and a
    sum tree (pick the next reaction in O(log N))
This file implements the second scheme for the GPU, one thread per walker, with each walker's
counts, propensities and sum tree in GPU memory. Propensities are 64-bit fixed-point integers,
so tree updates are exact additions and the choice of reaction is exact. The first scheme is
the register kernel in ssa_bench.py.

Propensities follow BioNetGen: rate constant times a falling factorial for repeated reactants.
Rate laws: constants (mass action) and BioNetGen functions of observables (see NetModel).

Every engine is measured twice: from the model's initial state ("start"), and from an ensemble that
has already run for a number of segments ("evolved"). The two differ a great deal: at the start a few
hub species hold all the molecules and most events touch thousands of reactions; later the events are
mostly one-reactant reactions of small complexes, and a dependency-graph method such as bngsim's
speeds up many-fold.

Three of our kernels are compared: reaction-centred (net_bench.py), species-centred (species_kernel.py,
state for every species of the network) and compact (compact_kernel.py, state only for the species
that are present).

Run:  python net_bench.py            (writes results_net5.json / .txt in the results folder)
      python net_bench.py --quick
"""
import argparse, json, math, os, platform, sys, time, traceback
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
from _paths import ROOT, RESULTS
import numpy as np
import numba as nb
from numba import cuda
from ezgillespz import species_kernel as sk
from ezgillespz import compact_kernel as ck
from ezgillespz.network import (NetModel, CpuEngine2, GpuEngine2, choose_scale, bngsim_segment_stats,
                                   bngsim_parallel, Tee, pick_device, zmax)

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="exmisa,erk_activation,Motivating_example,metapop_sir_100,fceri_ji,egfr_net,multisite_phos,fceri_gamma")
    ap.add_argument("--model-dir", default=os.path.join(ROOT, "models"))
    ap.add_argument("--events", type=float, default=None, help="target reaction events per walker per segment")
    ap.add_argument("--device", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--no-bngsim", action="store_true")
    ap.add_argument("--max-launch-seconds", type=float, default=1.0)
    ap.add_argument("--gpu-memory-fraction", type=float, default=0.75)
    ap.add_argument("--max-seconds", type=float, default=30.0, help="skip GPU measurements projected to take longer")
    ap.add_argument("--pre-segments", type=int, default=None, help="segments run before the 'evolved' measurements (default 20)")
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_net5.json"))
    args = ap.parse_args()
    say = Tee(os.path.splitext(args.out)[0] + ".txt")
    target_ev = args.events or (200.0 if args.smoke else (2000.0 if args.quick else 5000.0))
    nthreads = nb.config.NUMBA_NUM_THREADS
    limit = args.max_launch_seconds
    pre = args.pre_segments if args.pre_segments is not None else (3 if args.smoke else 20)
    R = {"version": 5, "pre_segments": pre, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "platform": platform.platform(),
         "python": sys.version.split()[0], "numba": nb.__version__, "numpy": np.__version__,
         "cpu": platform.processor(), "cpu_threads": nthreads, "models": {}}

    def save():
        with open(args.out, "w") as f:
            json.dump(R, f, indent=1, default=float)

    have_bngsim = False
    if not args.no_bngsim:
        try:
            import bngsim
            have_bngsim = True; R["bngsim"] = bngsim.__version__
        except Exception as e:
            R["bngsim_error"] = repr(e)
    say("Python %s, numba %s, numpy %s, CPU threads %d, %s" % (R["python"], R["numba"], R["numpy"], nthreads, R["platform"]))
    say("bngsim: %s" % (R.get("bngsim") or "not available (%s)" % R.get("bngsim_error", "skipped")))

    gpu = not args.no_gpu
    if gpu:
        try:
            idx, names = pick_device(args.device)
            info = {"index": idx, "name": names[idx]}
            try:
                free, total = cuda.current_context().get_memory_info()
                info["memory_total_GB"] = total / 2 ** 30; info["memory_free_GB"] = free / 2 ** 30
            except Exception:
                info["memory_free_GB"] = 4.0
            R["gpu"] = info
            say("GPU %d: %s, %.1f GB free" % (idx, names[idx], info["memory_free_GB"]))
        except Exception as e:
            say("No usable CUDA GPU: %r" % (e,)); R["gpu_error"] = repr(e); gpu = False
    save()

    for name in args.models.split(","):
        path = os.path.join(args.model_dir, name + ".net")
        if not os.path.exists(path):
            say("\n=== %s: file not found, skipped" % name); continue
        say("\n=== %s" % name)
        M = R["models"][name] = {}
        try:
            model = NetModel(open(path).read(), name)
            model.headroom_bits = 5
            model.slot_margin = 2.0
            sd = 1000 * (sum(ord(ch) for ch in name) % 997)       # different random streams for each model
            class Overflow(Exception):
                pass

            class Capacity(Exception):
                pass

            def check(o):
                flag = o.get("flag", None)
                if flag == "capacity":
                    raise Capacity()
                if flag == "badsel" or (o["events"] == sk.BADSEL).any():
                    raise RuntimeError("a selection ran off its list")
                if flag == "overflow" or (o["events"] < 0).any():
                    raise Overflow()
                return o

            def process():
                # segment length: aim for target_ev events per walker (measured by a float-rate pilot of the first events)
                a0 = model.propensities(model.x0)[0].sum()
                tau = target_ev / a0
                for _ in range(6):                             # refine: rates change as the system leaves its initial state
                    peak, ev_mean = choose_scale(model, tau, model.headroom_bits)
                    if ev_mean <= 0 or 0.7 <= ev_mean / target_ev <= 1.4:
                        break
                    tau *= target_ev / ev_mean
                t_pre = tau * pre
                bits = {"start": model.scale_bits}
                # Each regime gets its own fixed-point scale, as a production run would re-choose it for each segment.
                # First a scale that covers the whole approach to the evolved state, used only to prepare that state.
                # (Engines read the model's scale when they run, so none is used after the scale changes.)
                choose_scale(model, t_pre + 2 * tau, model.headroom_bits, lambda m_: sk.CpuEngine3(m_, 6))
                long3 = sk.CpuEngine3(model, 6)
                long3.segment(np.tile(model.x0, (8, 1)), 1, tau / 50, 1)
                # the evolved ensemble: independent walkers run for `pre` segments; larger ensembles repeat this pool
                pool_n = 64 if args.smoke else 1024
                pool = check(long3.segment(np.tile(model.x0, (pool_n, 1)), 41 + sd, t_pre, 4))["X"]
                tau_e = tau
                for _ in range(4):                             # segment length for the evolved ensemble: same target event count
                    o = check(long3.segment(pool[:min(pool_n, 256)], 43 + sd, tau_e, 1))
                    ev_e = float(o["events"].mean())
                    if ev_e <= 0 or 0.7 <= ev_e / target_ev <= 1.4:
                        break
                    tau_e *= target_ev / ev_e
                peak_e = float(o["max_total"].max()) / 2.0 ** model.scale_bits
                bits["evolved"] = 62 - model.headroom_bits - int(math.ceil(math.log2(max(peak_e, 1e-300))))
                big = model.nr > 20000
                n_ref_e = 32 if (args.smoke or big) else 96
                ref_e = check(long3.segment(np.tile(model.x0, (n_ref_e, 1)), 51 + sd, t_pre, 4))["X"] if have_bngsim else None
                del long3
                # slots per walker for the compact kernel: the most species any evolved walker holds, with a margin
                present_max = int(max((pool > 0).sum(1).max(), (model.x0 > 0).sum()))
                cap = ck.capacity_for(present_max, model.ns, model.slot_margin)
                M.update({"species": model.ns, "reactions": model.nr, "mean_dependents": model.mean_dependents,
                          "max_dependents": model.max_dependents, "slots": cap, "present_max_pool": present_max,
                          "memory_KB_per_walker": {"v2": (model.tree(6)[3] * 8 + model.ns * 4 + model.nwords * 8) / 1024.0,
                                                   "v4": sk.Layout3(model, 6).bytes_per_walker() / 1024.0,
                                                   "v5": ck.CpuEngine5(model, cap).bytes_per_walker() / 1024.0}})
                say("    %d species, %d reactions; a firing touches %.1f reactions on average (max %d)"
                    % (model.ns, model.nr, model.mean_dependents, model.max_dependents))
                say("    memory per walker: reaction-centred %.1f KB, species-centred %.1f KB, compact %.1f KB (%d slots; at most %d species present in the evolved pool)"
                    % (M["memory_KB_per_walker"]["v2"], M["memory_KB_per_walker"]["v4"], M["memory_KB_per_walker"]["v5"], cap, present_max))
                x0row = np.ascontiguousarray(model.x0[None, :])
                regimes = (("start", "start of the run", x0row, lambda n: np.zeros(n, np.int64), tau, 0.0),
                           ("evolved", "evolved, after %d segments" % pre, pool, lambda n: np.arange(n) % pool_n, tau_e, t_pre))
                for key, title, Xd, rows_of, rtau, rpre in regimes:
                    Xr = lambda n: np.ascontiguousarray(Xd[rows_of(n)])
                    model.set_scale(bits[key])
                    cpu2, cpu3, cpu5 = CpuEngine2(model, 6), sk.CpuEngine3(model, 6), ck.CpuEngine5(model, cap)
                    for e_ in (cpu2, cpu3, cpu5):
                        e_.segment(np.tile(model.x0, (8, 1)), 1, tau / 50, 1)
                    G = M[key] = {"tau": rtau, "t_pre": rpre, "scale_bits": model.scale_bits, "rate_rounding": model.rate_rounding}
                    # ---- CPU, all threads: our three kernels; same code as on the GPU
                    n_cpu = 64 if args.smoke else max(nthreads * 16, 256)
                    G["cpu"] = {}
                    for ver, eng in (("v2", cpu2), ("v4", cpu3), ("v5", cpu5)):
                        best = None
                        for rep in range(1 if args.smoke else 3):                      # best of three: single timings vary a lot
                            o = check(eng.segment(Xr(n_cpu), 7 + sd, rtau, 1))
                            if best is None or o["seconds"] < best["seconds"]:
                                best = o
                        G["cpu"][ver] = {"walkers": n_cpu, "seconds": best["seconds"], "events": int(best["events"].sum()),
                                         "events_per_s": best["events"].sum() / best["seconds"], "consistent": best["consistent"]}
                    ev_r = G["events_per_walker"] = float(best["events"].mean())
                    G["species_present"] = float((Xr(min(pool_n, 256)) > 0).sum(1).mean())
                    say("  -- %s: %.0f species present per walker; segment length %.4g -> about %.0f events per walker; fixed point 2^%d, rate constants rounded by at most %.1e"
                        % (title, G["species_present"], rtau, ev_r, model.scale_bits, model.rate_rounding))
                    say("    CPU, %d threads: reaction-centred %.2f M events/s, species-centred %.2f M, compact %.2f M; internal state consistent after run: %s"
                        % (nthreads, G["cpu"]["v2"]["events_per_s"] / 1e6, G["cpu"]["v4"]["events_per_s"] / 1e6, G["cpu"]["v5"]["events_per_s"] / 1e6,
                           G["cpu"]["v2"]["consistent"] and G["cpu"]["v4"]["consistent"] and G["cpu"]["v5"]["consistent"]))

                    # ---- bngsim: statistical reference for this segment, then its speed on every core
                    if have_bngsim:
                        n_ref = n_ref_e if rpre > 0 else (32 if (args.smoke or big) else (200 if args.quick else 400))
                        bs = bngsim_segment_stats(path, rpre, rtau, n_ref, nthreads, seed=11 + sd)
                        ev_b = float(bs["counts"].sum(1).mean())
                        oc = check(cpu5.segment(ref_e if rpre > 0 else np.tile(model.x0, (n_ref, 1)), 21 + sd, rtau, 1, count=True))
                        n_ref = len(oc["X"])
                        zs, oks = zmax(oc["X"].astype(float), bs["final"])
                        zc, okc = zmax(oc["counts"].astype(float), bs["counts"])
                        c = G["cpu_vs_bngsim"] = {
                            "kernel": "v5", "replicates": n_ref, "species_compared": int(oks.sum()), "species_max_abs_z": float(np.abs(zs).max()),
                            "species_frac_abs_z_gt_3": float((np.abs(zs[oks]) > 3).mean()) if oks.any() else 0.0,
                            "reactions_compared": int(okc.sum()), "reactions_max_abs_z": float(np.abs(zc).max()),
                            "reactions_frac_abs_z_gt_3": float((np.abs(zc[okc]) > 3).mean()) if okc.any() else 0.0,
                            "events_kernel": float(oc["events"].mean()), "events_bngsim": ev_b,
                            "events_z": float(zmax(oc["events"][:, None].astype(float), bs["counts"].sum(1)[:, None])[0][0])}
                        per = 2 if (args.smoke or big) else (4 if rpre > 0 else 8)
                        ta = bngsim_parallel(path, rtau, per, nthreads, seed=5 + sd, t_pre=rpre)
                        t1 = bngsim_parallel(path, rtau, per, 1, seed=6, t_pre=rpre)
                        G["bngsim"] = {"backend": ta["backend"], "events_per_replicate": ev_b,
                                       "all_threads_events_per_s": ta["replicates_per_s"] * ev_b,
                                       "all_threads_events_per_s_with_call_overhead": ta["replicates_per_s_gross"] * ev_b,
                                       "one_thread_events_per_s": t1["replicates_per_s"] * ev_b,
                                       "call_overhead_ms": t1["call_overhead_ms"]}
                        say("    CPU, bngsim %s (%s propensities): %.2f M events/s on %d processes, %.2f M on one; its fixed cost per call (%.2f ms) is excluded"
                            % (R["bngsim"], ta["backend"], G["bngsim"]["all_threads_events_per_s"] / 1e6, nthreads,
                               G["bngsim"]["one_thread_events_per_s"] / 1e6, G["bngsim"]["call_overhead_ms"]))
                        say("    compact kernel vs bngsim, %d replicates each: events per replicate %.1f vs %.1f (z %+.1f); species counts: %d compared, max |z| %.1f, %.2f%% beyond 3; firing counts: %d reactions, max |z| %.1f, %.2f%% beyond 3"
                            % (n_ref, c["events_kernel"], ev_b, c["events_z"], c["species_compared"], c["species_max_abs_z"], 100 * c["species_frac_abs_z_gt_3"],
                               c["reactions_compared"], c["reactions_max_abs_z"], 100 * c["reactions_frac_abs_z_gt_3"]))
                    save()
                    if not gpu:
                        continue

                    # ---- GPU
                    G["gpu"] = []
                    best_cpu = max(G["cpu"]["v2"]["events_per_s"], G["cpu"]["v4"]["events_per_s"], G["cpu"]["v5"]["events_per_s"],
                                   G.get("bngsim", {}).get("all_threads_events_per_s", 0.0))
                    free = R["gpu"]["memory_free_GB"] * 2 ** 30 * args.gpu_memory_fraction
                    sizes = [64] if args.smoke else ([1000, 8000] if args.quick else [1000, 4000, 16000, 64000, 256000])
                    one = sizes[min(2, len(sizes) - 1)]
                    npr = 64 if args.smoke else 256
                    labels = {"v5": "compact         ", "v4": "species-centred ", "v2": "reaction-centred"}
                    for ver, which in (("v5", sizes), ("v4", sizes), ("v2", [one])):
                        eng = ck.GpuEngine5(model, cap) if ver == "v5" else (sk.GpuEngine3(model, 6) if ver == "v4" else GpuEngine2(model, 6))
                        cpu_twin = cpu5 if ver == "v5" else cpu3

                        def run(n, seed, rtau_, chunks, dense=False):
                            if ver == "v5":                      # the compact kernel takes distinct rows plus an index, never a dense ensemble
                                return check(eng.segment(Xd, seed, rtau_, chunks, rows=rows_of(n), dense_out=dense))
                            return check(eng.segment(Xr(n), seed, rtau_, chunks))
                        eng.segment(np.tile(model.x0, (64, 1)), 1, tau / 200, 1)                            # compile, warm up
                        o = run(npr, 2, rtau / 50, 1)                                                       # probe one walker's speed
                        per_walker = max(o["events"].mean(), 1.0) / max(o["seconds"], 1e-6)
                        if ver != "v2":
                            # the GPU must reproduce the same kernel on CPU walker for walker (same seeds; only log() may differ)
                            ch = max(1, int(math.ceil(ev_r / per_walker * 1.5 / limit)))
                            oc = check(cpu_twin.segment(Xr(npr), 31 + sd, rtau, ch))
                            og = run(npr, 31 + sd, rtau, ch, dense=True)
                            G["gpu_matches_cpu_" + ver] = float((oc["X"] == og["X"]).all(1).mean())
                            say("    GPU %s vs the same kernel on CPU, same seeds: %.2f%% of %d walkers end in the identical state"
                                % (labels[ver].strip(), 100 * G["gpu_matches_cpu_" + ver], npr))
                        rate = None
                        label = labels[ver]
                        for n in which:
                            if n * eng.bytes_per_walker() > free:
                                say("    GPU %s, %6d walkers: skipped, needs %.1f GB" % (label, n, n * eng.bytes_per_walker() / 2 ** 30)); continue
                            est = ev_r / per_walker * 1.5
                            if rate is not None:
                                est = max(est, n * ev_r * 1.3 / rate)
                            if est > args.max_seconds:
                                say("    GPU %s, %6d walkers: skipped, projected %.0f s" % (label, n, est)); continue
                            chunks = max(1, int(math.ceil(est / limit)))
                            o = run(n, 100 + n + sd, rtau, chunks)
                            r_ = o["events"].sum() / o["seconds"]; rate = r_ if rate is None else max(rate, r_)
                            G["gpu"].append({"kernel": ver, "walkers": n, "launches": chunks, "seconds": o["seconds"],
                                             "init_seconds": o["init_seconds"], "events": int(o["events"].sum()), "events_per_s": r_,
                                             "MB_per_walker": eng.bytes_per_walker() / 2 ** 20, "present_max": o.get("present_max")})
                            say("    GPU %s, %6d walkers: %9.2f M events/s (%5.1fx best CPU), %d launches, %.2f s"
                                % (label, n, r_ / 1e6, r_ / best_cpu, chunks, o["seconds"]))
                            save()
                        del eng
                    top = lambda v: max([r["events_per_s"] for r in G["gpu"] if r["kernel"] == v], default=None)
                    t5, t4, t2 = top("v5"), top("v4"), top("v2")
                    if t5 or t4:
                        tb = max(t5 or 0.0, t4 or 0.0)
                        G["summary"] = {"gpu_compact_events_per_s": t5, "gpu_species_events_per_s": t4, "gpu_reaction_events_per_s": t2,
                                        "gpu_best_events_per_s": tb, "best_cpu_events_per_s": best_cpu, "speedup_vs_best_cpu": tb / best_cpu}

            for attempt in range(4):
                try:
                    process(); break
                except (Overflow, OverflowError):
                    model.headroom_bits += 6
                    say("    total rate exceeded the fixed-point range; retrying with %d bits of headroom" % model.headroom_bits)
                    for k in list(M):
                        del M[k]
                except Capacity:
                    model.slot_margin *= 2.0
                    say("    a walker needed more slots than the compact kernel was given; retrying with twice the margin")
                    for k in list(M):
                        del M[k]
            else:
                raise RuntimeError("fixed-point overflow even with %d bits of headroom" % model.headroom_bits)
        except Exception as e:
            M["error"] = traceback.format_exc()
            say("    FAILED: %s" % traceback.format_exc().strip().splitlines()[-1])
        save()

    f = lambda v: ("%.2f" % (v / 1e6)) if v else "-"
    for key, title in (("start", "from the start of the run"), ("evolved", "evolved, after %d segments" % pre)):
        say("\nSummary, %s (million events per second; CPU columns use all %d threads)" % (title, nthreads))
        say("    %-18s %9s | %8s %9s %9s %9s | %9s %9s %9s | %11s %12s %13s" % ("model", "reactions", "bngsim", "CPU react", "CPU spec", "CPU comp",
            "GPU react", "GPU spec", "GPU comp", "GPU/bngsim", "GPU/best CPU", "comp/spec GPU"))
        for name, M in R["models"].items():
            G = M.get(key)
            if not G or "cpu" not in G or "v5" not in G["cpu"]:
                continue
            b_ = G.get("bngsim", {}).get("all_threads_events_per_s"); s_ = G.get("summary", {})
            g_ = s_.get("gpu_best_events_per_s"); g5 = s_.get("gpu_compact_events_per_s"); g4 = s_.get("gpu_species_events_per_s")
            say("    %-18s %9d | %8s %9s %9s %9s | %9s %9s %9s | %11s %12s %13s" % (name, M["reactions"], f(b_), f(G["cpu"]["v2"]["events_per_s"]),
                f(G["cpu"]["v4"]["events_per_s"]), f(G["cpu"]["v5"]["events_per_s"]), f(s_.get("gpu_reaction_events_per_s")), f(g4), f(g5),
                ("%.0fx" % (g_ / b_)) if (g_ and b_) else "-", ("%.1fx" % s_["speedup_vs_best_cpu"]) if s_ else "-",
                ("%.2fx" % (g5 / g4)) if (g5 and g4) else "-"))
    say("    'react' is the reaction-centred kernel, 'spec' the species-centred one, 'comp' the compact one (only present species stored).")
    say("    GPU spec and GPU comp are each the best over ensemble sizes; GPU react is one measurement. GPU/bngsim and GPU/best CPU use the")
    say("    faster of the two; best CPU is the fastest of bngsim and our three kernels on all threads.")
    save()
    say("\nWrote %s" % args.out)


if __name__ == "__main__":
    try:
        with np.errstate(over="ignore"):
            code = main() or 0
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        with open(os.path.join(RESULTS, "error_log.txt"), "w") as f:
            f.write(tb)
        print("The benchmark stopped with an error; the message above was saved to error_log.txt")
        code = 1
    sys.exit(code)
