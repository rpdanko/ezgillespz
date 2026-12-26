"""
The network-free engine against NFsim on the corpus, as the current reading, on two bases (manuscript v2, Q3).

The one-thread run (results/archive_jrf_2026-12/speed_bench_rtx5070ti_c5719a9_fnlayout) had other jobs on the same
machine for 90 of its models. Which rows are the current reading:
  timed before or after CI                          the run's own rows
  timed under CI (or at its edge), not NEW          the 19 Oct run of the same commit (19oct_speed_bench.json)
  timed under CI, NEW (failed on 19 Oct)            the quiet re-run of 22 Oct (quiet_speed_bench.json)
A model's row (GPU, CPU and NFsim) comes whole from one source; if that source lacks a usable GPU or NFsim figure the
run's own row is kept (counted below).

Two bases for NFsim's trajectories per hour:
  printed   NFsim's events per second / OUR events per trajectory (speed_bench.py as run: the ratio of event rates)
  own time  NFsim's own CPU seconds per trajectory to t_end (traj_to_tend_s x its parallel runs): what a user of NFsim
            pays, whatever either tool counts as an event
Check: the printed basis on the run's own rows must give the run's printed means (321.0x, 61.8x over 86 models).

  python nf_speed_current.py        (reads the recorded files, writes results_nf_speed_current.txt and .json, the
                                     per-model ratios, in the results folder)
"""
import json, math, os, re, statistics, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common

HERE = _common.RESULTS
RUN = os.path.join(_common.SPEED_RUN, "speed_bench.json")
REF = os.path.join(_common.SPEED_RUN, "19oct_speed_bench.json")
QUIET = os.path.join(_common.SPEED_RUN, "quiet_speed_bench.json")
OVERLAP = os.path.join(_common.ROOT, "results", "archive_paper_v2", "results_ci_overlap.txt")


def load(path):
    return json.load(open(path, encoding="utf-8"))


def usable(r):
    tph = (r or {}).get("traj_per_hour") or {}
    nf = (r or {}).get("nfsim") or {}
    return "error" not in (r or {}) and bool(tph.get("gpu")) and bool(tph.get("nfsim")) and not nf.get("error")


def ratios(r):
    tph, nf = r["traj_per_hour"], r["nfsim"]
    own = 3600.0 * nf["procs"] / nf["traj_to_tend_s"]
    return {"gpu_printed": tph["gpu"] / tph["nfsim"], "cpu_printed": (tph.get("cpu") or float("nan")) / tph["nfsim"],
            "gpu_own": tph["gpu"] / own, "cpu_own": (tph.get("cpu") or float("nan")) / own}


def gm(xs):
    xs = [x for x in xs if x == x]
    return math.exp(sum(map(math.log, xs)) / len(xs)), len(xs)


def stats(rows, key):
    xs = sorted(r[key] for r in rows if r[key] == r[key])
    g, n = gm(xs)
    return g, statistics.median(xs), xs[0], xs[-1], n


def main():
    run, ref, quiet = load(RUN), load(REF), load(QUIET)
    when = {}
    for line in open(OVERLAP, encoding="utf-8"):
        m = re.match(r"^\s*\d+ (pre|edge|CI|post)\s+(NEW )?\s*(\S+)", line)
        if m:
            when[m.group(3)] = (m.group(1), bool(m.group(2)))
    own_rows, cur_rows, src_count, kept = [], [], {"run": 0, "19 Oct": 0, "quiet re-run": 0}, 0
    for tag, r in run.items():
        if usable(r):
            own_rows.append(dict(tag=tag, **ratios(r)))
        w, new = when.get(tag, ("?", False))
        src, cand = "run", r
        if w in ("CI", "edge"):
            src, cand = ("quiet re-run", quiet.get(tag)) if new else ("19 Oct", ref.get(tag))
            if not usable(cand):
                if usable(r):
                    kept += 1
                src, cand = "run", r
        if usable(cand):
            src_count[src] += 1
            cur_rows.append(dict(tag=tag, src=src, **ratios(cand)))
    L = ["nf_speed_current.py   %s" % time.strftime("%Y-%m-%d %H:%M"),
         "Question: the network-free engine against NFsim on the corpus (one GPU thread per trajectory), as the current "
         "reading, with NFsim's trajectories per hour as printed and on NFsim's own time (manuscript v2, Q3)",
         "Sources: %s (the run), %s (19 Oct, same commit), %s (quiet re-run of 22 Oct); rows chosen as the docstring says"
         % tuple(os.path.basename(p) for p in (RUN, REF, QUIET)),
         "kernel copy: the package at c5719a99a88c + fn-auto-layout.patch cc8f550cec72 (the run's header); NFsim 1.14.3; RTX 5070 Ti, "
         "Ryzen 7 9700X 16 threads", ""]
    fmt = "  %-38s geometric mean %6.1fx, median %6.1fx, range %.3gx-%.4gx over %d models"
    for name, rows in (("the run's own rows", own_rows), ("current reading", cur_rows)):
        L.append("%s:" % name)
        for key, label in (("gpu_printed", "GPU / NFsim, printed basis"), ("cpu_printed", "CPU / NFsim, printed basis"),
                           ("gpu_own", "GPU / NFsim, NFsim's own time"), ("cpu_own", "CPU / NFsim, NFsim's own time")):
            L.append(fmt % ((label,) + stats(rows, key)))
    L.append("current reading's rows: %s; under-CI models whose replacement row was unusable, run's row kept: %d"
             % (", ".join("%s %d" % kv for kv in src_count.items()), kept))
    g, n = gm([r["gpu_printed"] for r in own_rows])
    c, _ = gm([r["cpu_printed"] for r in own_rows])
    ok = n == 86 and abs(g - 321.0) < 0.5 and abs(c - 61.8) < 0.05
    L.append("check: printed basis on the run's own rows = %.1fx / %.1fx over %d models (printed: 321x / 61.8x over 86)" % (g, c, n))
    L.append("VERDICT: %s" % ("PASS" if ok else "FAIL"))
    out = os.path.join(HERE, "results_nf_speed_current.txt")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"current": cur_rows, "run_own_rows": own_rows}, open(out.replace(".txt", ".json"), "w"), indent=1)
    print("\n".join(L))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
