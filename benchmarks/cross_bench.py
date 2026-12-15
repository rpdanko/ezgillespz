"""
Crossover benchmark: up to what network size does the generated-code kernel (state in registers,
every propensity recomputed each event, code written per model) beat the general kernels on the GPU?

Every engine runs one segment of about 5,000 events per walker from the same evolved ensemble
(independent walkers run for 20 segments, repeated to fill larger ensembles and ordered by total
reaction rate, so that walkers sharing a lockstep group fire at similar rates).

Run:  python cross_bench.py        (writes results_cross.json / .txt in the results folder)
"""
import argparse, json, math, os, sys, time, traceback
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
import numba as nb
from numba import cuda
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import species_kernel as sk
from ezgillespz import compact_kernel as ck
from ezgillespz import codegen_kernel as cg

HERE = os.path.dirname(os.path.abspath(__file__))
F = np.float32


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="exmisa,erk_activation,sir_ring_20,sir_ring_40,Motivating_example,metapop_sir_100")
    ap.add_argument("--model-dir", default=os.path.join(ROOT, "models"))
    ap.add_argument("--events", type=float, default=None)
    ap.add_argument("--pre-segments", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--max-launch-seconds", type=float, default=1.0)
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--gpu-memory-fraction", type=float, default=0.6)
    ap.add_argument("--cpu-generated-limit", type=int, default=400, help="largest reaction count for which the generated kernel is also compiled for the CPU")
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_cross.json"))
    args = ap.parse_args()
    say = nbm.Tee(os.path.splitext(args.out)[0] + ".txt")
    target_ev = args.events or (60.0 if args.smoke else 5000.0)
    pre = args.pre_segments if args.pre_segments is not None else (3 if args.smoke else 20)
    limit = args.max_launch_seconds
    nthreads = nb.config.NUMBA_NUM_THREADS
    R = {"version": 1, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "numba": nb.__version__, "numpy": np.__version__,
         "cpu_threads": nthreads, "pre_segments": pre, "models": {}}

    def save():
        with open(args.out, "w") as f:
            json.dump(R, f, indent=1, default=float)

    gpu = not args.no_gpu
    free_gb = 0.0
    if gpu:
        idx, names = nbm.pick_device(args.device)
        try:
            free, total = cuda.current_context().get_memory_info()
            free_gb = free / 2 ** 30
        except Exception:
            free_gb = 4.0
        R["gpu"] = {"name": names[idx], "memory_free_GB": free_gb}
        say("GPU %d: %s, %.1f GB free; numba %s; CPU threads %d" % (idx, names[idx], free_gb, nb.__version__, nthreads))
    say("Rates are million events per second. 'generated' is the generated-code kernel; the general kernels are 'compact',")
    say("'species-centred' and 'reaction-centred'.")

    for name in args.models.split(","):
        path = os.path.join(args.model_dir, name + ".net")
        if not os.path.exists(path):
            say("\n=== %s: file not found, skipped" % name); continue
        say("\n=== %s" % name)
        M = R["models"][name] = {}
        try:
            model = nbm.NetModel(open(path).read(), name)
            model.headroom_bits = 5
            model.slot_margin = 2.0
            sd = 1000 * (sum(ord(ch) for ch in name) % 997)

            def process():
                a0 = model.propensities(model.x0)[0].sum()
                tau = target_ev / a0
                for _ in range(6):
                    peak, ev_mean = nbm.choose_scale(model, tau, model.headroom_bits)
                    if ev_mean <= 0 or 0.7 <= ev_mean / target_ev <= 1.4:
                        break
                    tau *= target_ev / ev_mean
                t_pre = tau * pre
                nbm.choose_scale(model, t_pre + 2 * tau, model.headroom_bits, lambda m_: sk.CpuEngine3(m_, 6))
                long3 = sk.CpuEngine3(model, 6)
                pool_n = 64 if args.smoke else 1024
                pool = check(long3.segment(np.tile(model.x0, (pool_n, 1)), 41 + sd, t_pre, 4))["X"]
                tau_e = tau
                for _ in range(4):
                    o = check(long3.segment(pool[:min(pool_n, 256)], 43 + sd, tau_e, 1))
                    ev_e = float(o["events"].mean())
                    if ev_e <= 0 or 0.7 <= ev_e / target_ev <= 1.4:
                        break
                    tau_e *= target_ev / ev_e
                peak_e = float(o["max_total"].max()) / 2.0 ** model.scale_bits
                del long3
                model.set_scale(62 - model.headroom_bits - int(math.ceil(math.log2(max(peak_e, 1e-300)))))
                # walkers ordered by total rate, so that a lockstep group holds walkers that fire at similar rates
                order = np.argsort(model.propensities(pool).sum(1), kind="stable")
                rows_sorted = lambda n: order[(np.arange(n) * pool_n) // n]
                rows_plain = lambda n: np.arange(n) % pool_n
                present_max = int(max((pool > 0).sum(1).max(), (model.x0 > 0).sum()))
                cap = ck.capacity_for(present_max, model.ns, model.slot_margin)
                M.update({"species": model.ns, "reactions": model.nr, "tau": tau_e, "events_per_walker": ev_e,
                          "species_present": float((pool > 0).sum(1).mean()), "scale_bits": model.scale_bits, "rate_rounding": model.rate_rounding})
                say("    %d species, %d reactions; %.0f species present per walker; segment length %.4g -> about %.0f events per walker; fixed point 2^%d, rate constants rounded by at most %.1e"
                    % (model.ns, model.nr, M["species_present"], tau_e, ev_e, model.scale_bits, model.rate_rounding))

                # ---- CPU, all threads
                n_cpu = 64 if args.smoke else max(nthreads * 16, 256)
                cpu = {"compact": ck.CpuEngine5(model, cap), "reaction-centred": nbm.CpuEngine2(model, 6)}
                if model.nr <= args.cpu_generated_limit:
                    cpu["generated"] = cg.CpuEngineG(model)
                    M["cpu_generated_compile_s"] = cpu["generated"].compile_seconds
                M["cpu"] = {}
                for key, eng in cpu.items():
                    eng.segment(np.tile(model.x0, (8, 1)), 1, tau / 50, 1)
                    best = None
                    for rep in range(1 if args.smoke else 3):
                        o = check(eng.segment(pool[rows_sorted(n_cpu)], 7 + sd, tau_e, 1))
                        if best is None or o["seconds"] < best["seconds"]:
                            best = o
                    M["cpu"][key] = best["events"].sum() / best["seconds"]
                say("    CPU, %d threads: %s" % (nthreads, ", ".join("%s %.1f" % (k, v / 1e6) for k, v in M["cpu"].items()))
                    + ("" if "generated" in cpu else " (generated kernel not compiled for the CPU above %d reactions)" % args.cpu_generated_limit))
                save()
                if not gpu:
                    return

                # ---- GPU
                free = free_gb * 2 ** 30 * args.gpu_memory_fraction
                sizes = [64] if args.smoke else [4000, 16000, 64000, 256000, 1000000]
                npr = 64 if args.smoke else 256
                nst = 64 if args.smoke else 4000
                M["gpu"] = []
                ref = check(cpu["compact"].segment(pool, 21 + sd, tau_e, 1, rows=rows_plain(nst)))     # statistical reference: compact kernel on CPU
                for key in ("generated", "compact", "species-centred", "reaction-centred"):
                    t0 = time.perf_counter()
                    if key == "generated":
                        eng = cg.GpuEngineG(model)
                    elif key == "compact":
                        eng = ck.GpuEngine5(model, cap)
                    elif key == "species-centred":
                        eng = sk.GpuEngine3(model, 6)
                    else:
                        eng = nbm.GpuEngine2(model, 6)

                    def run(rows, seed, rtau, chunks, dense=False):
                        if key == "compact":
                            return check(eng.segment(pool, seed, rtau, chunks, rows=rows, dense_out=dense))
                        return check(eng.segment(pool[rows], seed, rtau, chunks))
                    run(rows_plain(64), 1, tau_e / 200, 1)                                             # compile, warm up
                    t_compile = time.perf_counter() - t0
                    o = run(rows_sorted(npr), 2, tau_e / 50, 1)                                        # probe one walker's speed
                    per_walker = max(o["events"].mean(), 1.0) / max(o["seconds"], 1e-6)
                    notes = []
                    if key == "generated":
                        ch = max(1, int(math.ceil(ev_e / per_walker * 1.5 / limit)))
                        og = run(rows_plain(nst), 22 + sd, tau_e, ch)
                        ze = nbm.zmax(og["events"][:, None].astype(float), ref["events"][:, None].astype(float))[0][0]
                        zs, oks = nbm.zmax(og["X"].astype(float), ref["X"].astype(float))
                        M["generated_vs_compact"] = {"walkers": nst, "events_z": float(ze), "species_compared": int(oks.sum()),
                                                     "species_max_abs_z": float(np.abs(zs).max()), "species_beyond_3": int((np.abs(zs[oks]) > 3).sum())}
                        notes.append("against the compact kernel on CPU, %d walkers each: events z %+.1f; %d species compared, max |z| %.1f, %d beyond 3"
                                     % (nst, ze, oks.sum(), np.abs(zs).max(), (np.abs(zs[oks]) > 3).sum()))
                        if "generated" in cpu:
                            oc = check(cpu["generated"].segment(pool[rows_plain(npr)], 31 + sd, tau_e, ch))
                            og = run(rows_plain(npr), 31 + sd, tau_e, ch)
                            M["generated_gpu_matches_cpu"] = float((oc["X"] == og["X"]).all(1).mean())
                            notes.append("GPU vs the same kernel on CPU, same seeds: %.2f%% of %d walkers identical" % (100 * M["generated_gpu_matches_cpu"], npr))
                    say("    GPU %-16s set-up and compile %.0f s%s" % (key + ":", t_compile, "".join("; " + s for s in notes)))
                    rate = None
                    for n in sizes:
                        if n * eng.bytes_per_walker() > free:
                            say("    GPU %-16s %7d walkers: skipped, needs %.1f GB" % (key, n, n * eng.bytes_per_walker() / 2 ** 30)); continue
                        est = ev_e / per_walker * 1.5
                        if rate is not None:
                            est = max(est, n * ev_e * 1.3 / rate)
                        if est > args.max_seconds:
                            say("    GPU %-16s %7d walkers: skipped, projected %.0f s" % (key, n, est)); continue
                        chunks = max(1, int(math.ceil(est / limit)))
                        o = run(rows_sorted(n), 100 + n + sd, tau_e, chunks)
                        r_ = o["events"].sum() / o["seconds"]; rate = r_ if rate is None else max(rate, r_)
                        rec = {"kernel": key, "walkers": n, "order": "sorted", "launches": chunks, "seconds": o["seconds"], "events_per_s": r_}
                        extra = ""
                        if n == sizes[min(2, len(sizes) - 1)]:                                          # the same size in plain (unsorted) order
                            o2 = run(rows_plain(n), 100 + n + sd, tau_e, chunks)
                            rec["events_per_s_unsorted"] = o2["events"].sum() / o2["seconds"]
                            extra = "; unsorted %.1f" % (rec["events_per_s_unsorted"] / 1e6)
                        M["gpu"].append(rec)
                        say("    GPU %-16s %7d walkers: %9.1f%s  (%d launches, %.2f s)" % (key, n, r_ / 1e6, extra, chunks, o["seconds"]))
                        save()
                    del eng
                top = lambda k: max([r["events_per_s"] for r in M["gpu"] if r["kernel"] == k], default=None)
                gen = top("generated"); others = {k: top(k) for k in ("compact", "species-centred", "reaction-centred") if top(k)}
                if gen and others:
                    bk = max(others, key=others.get)
                    M["summary"] = {"generated": gen, "best_general": others[bk], "best_general_kernel": bk, "ratio": gen / others[bk],
                                    "best_cpu": max(M["cpu"].values())}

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
                raise RuntimeError("could not find a workable fixed-point scale or slot capacity")
        except Exception:
            M["error"] = traceback.format_exc()
            say("    FAILED: %s" % traceback.format_exc().strip().splitlines()[-1])
        save()

    say("\nSummary, evolved ensembles, best over ensemble sizes (million events per second)")
    say("    %-20s %9s | %11s %13s %-18s %9s | %14s" % ("model", "reactions", "generated", "best general", "(which)", "ratio", "best CPU, all"))
    for name, M in R["models"].items():
        s_ = M.get("summary")
        if not s_:
            continue
        say("    %-20s %9d | %11.1f %13.1f %-18s %8.2fx | %14.1f" % (name, M["reactions"], s_["generated"] / 1e6, s_["best_general"] / 1e6,
            "(" + s_["best_general_kernel"] + ")", s_["ratio"], s_["best_cpu"] / 1e6))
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
