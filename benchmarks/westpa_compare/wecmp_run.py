"""Runs WESTPA on one comparison case with bngsim or NFsim as the propagator, and reports where each iteration's time went.
The files in sim/ are copied into the run folder (WESTPA's system, propagators and plugins). Needs WESTPA, bngsim and
h5py; the recorded runs used Linux (the NFsim propagator reads its memory use from /proc).

  python wecmp_run.py --run DIR --prop bngsim --case cases/fceri_x1.npz --events 5000 --bins 10 --iters 4 --workers 2
  python wecmp_run.py --run DIR --iters 6 --go-on          (continues the same run to iteration 6)
  python wecmp_run.py --run DIR --case cases/exmisa_x1.npz --voronoi Atot,Btot --iters 30     (WEBNG's adaptive Voronoi setup)
"""
import argparse, json, os, shutil, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = """---
west:
  system:
    driver: system.System
    module_path: $WEST_SIM_ROOT
  propagation:
    max_total_iterations: %(iters)d
    max_run_wallclock: 72:00:00
    propagator: %(propagator)s
    gen_istates: false
    block_size: %(block)d
  data:
    west_data_file: west.h5
    datasets:
      - name: pcoord
      - name: final_state
        compression: 1
  plugins:
%(plugins)s
"""


def report(run, workers):
    import h5py
    stamps = {}
    for line in open(os.path.join(run, "timing.log")):
        n, name, t = line.split(); stamps.setdefault(int(n), {})[name] = float(t)
    rows = []
    with h5py.File(os.path.join(run, "west.h5"), "r") as f:
        for n in sorted(stamps):
            s = stamps[n]
            if "finalize_iteration" not in s:
                continue
            g = f["iterations/iter_%08d" % n]
            idx = g["seg_index"][:]
            ev = int(g["auxdata/events"][:].sum())
            end = stamps[n + 1]["prepare_iteration"] if n + 1 in stamps and "prepare_iteration" in stamps[n + 1] and stamps[n + 1]["prepare_iteration"] - s["finalize_iteration"] < 5.0 else s["finalize_iteration"]
            total = end - s["prepare_iteration"]
            prop = s["post_propagation"] - s["pre_propagation"]
            rows.append(dict(n=n, walkers=len(idx), events=ev, total=total, prop=prop, seg=float(idx["walltime"].sum()), we=s["post_we"] - s["pre_we"],
                             before=s["pre_propagation"] - s["prepare_iteration"], after=end - s["post_we"], between=s["pre_we"] - s["post_propagation"]))
        size = os.path.getsize(os.path.join(run, "west.h5"))
    print("iteration | walkers | events per walker | whole iteration s | propagation s (simulator alone: sum over segments %d workers) | reading parents' states s | resampling and storing the segments s | preparing the next s | whole loop, million events/s | simulator alone, us per event | everything but the simulator, ms per walker" % workers)
    for r in rows:
        print("%5d | %6d | %7.0f | %8.2f | %8.2f (%.2f) | %6.2f | %6.2f | %6.2f | %8.3f | %6.2f | %6.3f"
              % (r["n"], r["walkers"], r["events"] / r["walkers"], r["total"], r["prop"], r["seg"] / workers, r["before"], r["we"] + r["between"], r["after"],
                 r["events"] / r["total"] / 1e6, 1e6 * r["seg"] / max(r["events"], 1), 1e3 * (r["total"] - r["seg"] / workers) / r["walkers"]))
    print("west.h5: %.1f MB after %d iterations" % (size / 2 ** 20, len(rows)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--prop", default="bngsim")
    ap.add_argument("--case")
    ap.add_argument("--events", type=float, default=5000.0)
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--per-bin", type=int, default=100)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--voronoi", default="", help="adaptive Voronoi binning on these observables (WEBNG's setup), e.g. Atot,Btot; default: artificial bins")
    ap.add_argument("--max-centers", type=int, default=300)
    ap.add_argument("--go-on", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    run = os.path.abspath(args.run)
    bindir = os.path.dirname(sys.executable)
    if args.go_on or args.report_only:
        env_extra = json.load(open(os.path.join(run, "env.json")))
        workers, prop = env_extra.pop("_workers"), env_extra.pop("_prop")
        if args.go_on:
            cfg = open(os.path.join(run, "west.cfg")).read().splitlines()
            cfg = [("    max_total_iterations: %d" % args.iters) if l.strip().startswith("max_total_iterations") else l for l in cfg]
            open(os.path.join(run, "west.cfg"), "w").write("\n".join(cfg) + "\n")
    else:
        case = np.load(args.case, allow_pickle=True)
        tau = float(case["tau_e"]) * args.events / 5000.0
        if os.path.exists(run):
            shutil.rmtree(run)
        os.makedirs(run)
        for f in os.listdir(os.path.join(HERE, "sim")):
            if f.endswith(".py"):
                shutil.copy(os.path.join(HERE, "sim", f), run)
        prop, workers = args.prop, (args.workers if args.prop == "bngsim" else 1)
        plugins = "    - plugin: timing_plugin.TimingDriver\n" + ("    - plugin: restart_plugin.RestartDriver\n" if prop == "bngsim" else "")
        if args.voronoi:                                  # WEBNG's adaptive Voronoi plugin entry, as webng setup writes it
            plugins += ("    - plugin: westpa.westext.adaptvoronoi.AdaptiveVoronoiDriver\n      av_enabled: true\n      dfunc_method: system_voronoi.dfunc\n"
                        "      walk_count: %d\n      max_centers: %d\n      center_freq: 1\n" % (args.per_bin, args.max_centers))
        cfg_driver = "system_voronoi.System" if args.voronoi else "system.System"
        open(os.path.join(run, "west.cfg"), "w").write((CFG.replace("driver: system.System", "driver: " + cfg_driver)) % dict(iters=args.iters, block=10 if prop == "bngsim" else 10 ** 7, plugins=plugins,
             propagator="bngsim_propagator.BngsimPropagator" if prop == "bngsim" else "nfsim_propagator.NfsimPropagator"))
        env_extra = {"WEST_SIM_ROOT": run, "WE_CASE": os.path.abspath(args.case), "WE_TAU": repr(tau), "WE_BINS": str(args.bins), "WE_PER_BIN": str(args.per_bin)}
        if args.voronoi:
            env_extra["WE_OBS"] = args.voronoi
        json.dump(dict(env_extra, _workers=workers, _prop=prop), open(os.path.join(run, "env.json"), "w"))
    env = dict(os.environ, **env_extra); env["PATH"] = bindir + os.pathsep + env["PATH"]
    exe = lambda n: shutil.which(n, path=env["PATH"])
    if not args.report_only:
        if not args.go_on:
            with open(os.path.join(run, "init.log"), "w") as log:
                subprocess.run([exe("w_init"), "--bstate", "start,1", "--segs-per-state", str(args.per_bin), "--work-manager=serial"], cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        t0 = time.time()
        wm = ["--work-manager", "processes", "--n-workers", str(workers)] if prop == "bngsim" else ["--work-manager", "serial"]
        with open(os.path.join(run, "run.log"), "a") as log:
            code = subprocess.run([exe("w_run")] + wm, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        print("w_run: %.1f s, exit code %d" % (time.time() - t0, code))
        if code != 0:
            print(open(os.path.join(run, "run.log")).read()[-3000:])
    print("%s, tau %s, %s, %s walkers per bin, %d worker(s)" % (prop, env_extra["WE_TAU"], ("adaptive Voronoi bins on " + env_extra["WE_OBS"]) if env_extra.get("WE_OBS") else (env_extra["WE_BINS"] + " artificial bins"), env_extra["WE_PER_BIN"], workers))
    report(run, workers)
    if os.path.exists(os.path.join(run, "nfsim_open.log")):
        print(open(os.path.join(run, "nfsim_open.log")).read().strip())


if __name__ == "__main__":
    main()
