"""
NFsim's whole-machine throughput MEASURED, against the figure the manuscript computed.

The manuscript's network-free benchmark (speed_bench.json of results/archive_jrf_2026-12/
speed_bench_rtx5070ti_c5719a9_fnlayout; 321x / 61.8x over 86 models) computed NFsim's trajectories per hour from per-core reactions/s x processes / our events per
trajectory, and shortened runs needing more than ~2e7 reactions (27 of 86), extrapolating them to t_end. Here every
NFsim process runs to the model's t_end and the wall clock is read.

Per model: P concurrent NFsim processes (P = the number the recorded run held in memory, its 'procs'), each to t_end,
distinct seeds, the same binary and flags as the recorded run (BioNetGen 0.8.7 bng-win NFsim.exe, -cb -bscb,
-oSteps 1). Then P processes to t_end x 1e-9 (start-up: reading the XML, building the molecules).
  measured tr/h, steady   = P x 3600 / mean per-process wall    (a finished process is replaced at once)
  measured tr/h, batch    = P x 3600 / batch wall                (all P start together, the slowest ends the batch)
  ... each also with the mean start-up wall subtracted (the manuscript leaves start-up untimed for every tool)
against
  A published             speed_bench.json traj_per_hour.nfsim
  B NFsim-native          P x 3600 / NFsim's own CPU s per trajectory (stored in the same file)
and the extrapolation itself: NFsim's reactions to t_end against reactions_per_run / T x t_end of the shortened run.

Subset (fixed rule, printed in the header): the 86 models with a published ratio; those whose recorded NFsim CPU time
to t_end exceeds --max-s (default 1500 s per process) are listed as not measured. Of the rest, every extrapolated model
is taken if there are at most --n-ext of them, otherwise --n-ext spread evenly over the published GPU/NFsim ratio; and
--n-full models NFsim ran to t_end, spread evenly over the ratio.

  python nfsim_throughput.py [--smoke] [--n-ext 12] [--n-full 10] [--max-s 1500] [--only tag ...]
  -> results_nfsim_throughput[_smoke].txt / .json ; VERDICT line (PASS: every model measured; the ratio and spread
     are the result, not a gate - JUDGE if any measured/A ratio is outside 0.5-2)
"""
import argparse, glob, json, math, os, re, statistics, subprocess, sys, tempfile, time, hashlib
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common

HERE = _common.RESULTS
RUN = _common.SPEED_RUN
NFSIM = _common.nfsim()
_NF = re.compile(r"You just simulated\s+(\d+)\s+reactions in\s+([0-9.eE+-]+)s")


def corpus_dir():
    return _common.corpus()


def nf_run(job):
    xml, T, seed, gml, limit = job
    with tempfile.TemporaryDirectory() as d:
        cmd = [NFSIM, "-xml", xml, "-o", os.path.join(d, "o.gdat"), "-sim", repr(float(T)), "-oSteps", "1",
               "-seed", str(seed), "-cb", "-bscb"]
        if gml:
            cmd += ["-gml", str(int(gml))]
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=d, timeout=limit)
        except subprocess.TimeoutExpired:
            return {"error": "limit %.0f s" % limit}
        wall = time.perf_counter() - t0
    m = _NF.search(p.stdout)
    if not m:
        tail = [l for l in (p.stdout + p.stderr).splitlines() if l.strip()]
        return {"error": (tail[-1] if tail else "exit %s" % p.returncode)[:200], "wall": wall}
    return {"reactions": int(m.group(1)), "cpu_s": float(m.group(2)), "wall": wall}


def batch(xml, T, P, gml, limit, seed0):
    with ThreadPoolExecutor(P) as ex:
        t0 = time.perf_counter()
        rs = list(ex.map(nf_run, [(xml, T, seed0 + 7 * i, gml, limit) for i in range(P)]))
        return rs, time.perf_counter() - t0


def spread(xs, k):
    """k items spread evenly over a list already sorted."""
    if k >= len(xs):
        return list(xs)
    return [xs[round(i * (len(xs) - 1) / (k - 1))] for i in range(k)] if k > 1 else [xs[len(xs) // 2]]


def geo(v):
    v = [x for x in v if x and x > 0]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="2 small models, 2 processes, to t_end")
    ap.add_argument("--n-ext", type=int, default=12)
    ap.add_argument("--n-full", type=int, default=10)
    ap.add_argument("--max-s", type=float, default=1500.0)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    R = json.load(open(os.path.join(RUN, "speed_bench.json")))
    pub = []
    for tag, r in R.items():
        nf = r.get("nfsim") or {}
        tph = r.get("traj_per_hour") or {}
        if "error" in r or nf.get("error") or not (tph.get("gpu") and tph.get("nfsim")):
            continue
        pub.append(dict(tag=tag, r=r, nf=nf, ratio=tph["gpu"] / tph["nfsim"], cpu_s=nf["traj_to_tend_s"],
                        ext=bool(nf.get("extrapolated"))))
    pub.sort(key=lambda x: x["ratio"])
    too_long = [x for x in pub if x["cpu_s"] > a.max_s]
    ok = [x for x in pub if x["cpu_s"] <= a.max_s]
    if a.only:
        sel = [x for x in pub if x["tag"] in a.only]
    elif a.smoke:
        sel = sorted(ok, key=lambda x: x["cpu_s"])[:2]
    else:
        sel = spread([x for x in ok if x["ext"]], a.n_ext) + spread([x for x in ok if not x["ext"]], a.n_full)
    cdir = corpus_dir()
    suf = "_smoke" if a.smoke else ""
    out = open(os.path.join(HERE, "results_nfsim_throughput%s.txt" % suf), "w")

    def say(s=""):
        print(s, flush=True); out.write(s + "\n"); out.flush()

    sha = hashlib.sha256(open(NFSIM, "rb").read()).hexdigest()[:16]
    say("# nfsim_throughput.py %s | machine %s | NFsim %s (sha256 %s..., BioNetGen 0.8.7 bng-win, -cb -bscb -oSteps 1)"
        % (time.strftime("%Y-%m-%d %H:%M"), os.environ.get("COMPUTERNAME", "?"), NFSIM, sha))
    say("# reference: %s (package c5719a9 + fn-auto-layout; 86 models with a published ratio). NFsim alone is run here;"
        " our tr/h are the reference file's." % os.path.join(RUN, "speed_bench.json"))
    say("# subset rule: --max-s %g, --n-ext %d, --n-full %d%s; not measured (recorded CPU s/traj > max-s): %s"
        % (a.max_s, a.n_ext, a.n_full, " SMOKE" if a.smoke else "",
           ", ".join("%s (%.0f s)" % (x["tag"], x["cpu_s"]) for x in too_long) or "none"))
    say("%-40s %3s %3s %9s %9s | %8s %8s %8s %8s %8s %8s | %6s %6s %6s | %6s" % (
        "model", "ext", "P", "A tr/h", "B tr/h", "start s", "wall s", "st tr/h", "st-su", "bat tr/h", "bat-su",
        "st/A", "su/A", "bat/A", "rx/est"))
    rows = []
    for x in sel:
        tag, r, nf = x["tag"], x["r"], x["nf"]
        xs = sorted(glob.glob(os.path.join(cdir, tag, "*.xml")))
        if not xs:
            say("%-40s xml not found" % tag); continue
        xml = xs[0]
        P = 2 if a.smoke else int(nf.get("procs") or 16)
        gml = nf.get("gml")
        t_end = r["t_end"]
        limit = max(600.0, 4.0 * x["cpu_s"] + 300.0)
        su, su_wall = batch(xml, t_end * 1e-9, P, gml, 600.0, 5001)
        su_s = statistics.mean([s["wall"] for s in su if "wall" in s]) if su else 0.0
        rs, bw = batch(xml, t_end, P, gml, limit, 101)
        good = [q for q in rs if "error" not in q]
        A = r["traj_per_hour"]["nfsim"] * (P / (nf.get("procs") or 16) if a.smoke else 1.0)
        B = P * 3600.0 / x["cpu_s"]
        row = dict(tag=tag, ext=x["ext"], P=P, A=A, B=B, startup_s=su_s, errors=[q["error"] for q in rs if "error" in q],
                   runs=rs, batch_wall=bw, gpu_tph=r["traj_per_hour"]["gpu"], cpu_tph=r["traj_per_hour"].get("cpu"))
        if len(good) < P:
            say("%-40s %3s %3d  %d of %d runs failed: %s" % (tag[:40], "yes" if x["ext"] else "", P, P - len(good), P,
                                                          "; ".join(row["errors"])[:120]))
            rows.append(row); continue
        mw = statistics.mean(q["wall"] for q in good)
        st, st_su = P * 3600.0 / mw, P * 3600.0 / max(mw - su_s, 1e-9)
        bt, bt_su = P * 3600.0 / bw, P * 3600.0 / max(bw - su_s, 1e-9)
        rx = statistics.mean(q["reactions"] for q in good)
        est = nf["reactions_per_run"] / nf["T"] * t_end
        sudom = mw < 3.0 * su_s                         # start-up is a third of a run or more: the subtraction is noise
        row.update(mean_wall=mw, steady=st, steady_su=None if sudom else st_su, batchr=bt, batch_su=None if sudom else bt_su,
                   startup_dominated=sudom, rx_to_tend=rx, rx_est=est, cpu_s_to_tend=statistics.mean(q["cpu_s"] for q in good))
        rows.append(row)
        f = lambda v: "su-dom" if v is None else "%.3g" % v
        d = lambda v: None if v is None else v / A
        say("%-40s %3s %3d %9s %9s | %8s %8s %8s %8s %8s %8s | %6s %6s %6s | %6s" % (
            tag[:40], "yes" if x["ext"] else "", P, f(A), f(B), f(su_s), f(mw), f(st), f(row["steady_su"]), f(bt),
            f(row["batch_su"]), f(st / A), f(d(row["steady_su"])), f(bt / A), f(rx / est)))
        json.dump(rows, open(os.path.join(HERE, "results_nfsim_throughput%s.json" % suf), "w"), indent=1)
    say()
    done = [q for q in rows if "steady" in q]
    for lab, sub in (("all measured", done), ("extrapolated in the paper", [q for q in done if q["ext"]]),
                     ("ran to t_end in the paper", [q for q in done if not q["ext"]])):
        if not sub:
            continue
        for k, name in (("steady", "measured steady / A"), ("steady_su", "measured steady - start-up / A"),
                        ("batchr", "measured batch / A")):
            v = [q[k] / q["A"] for q in sub if q[k]]
            if not v:
                continue
            say("%-26s (%2d) %-32s geo %.3g  median %.3g  range %.3g-%.3g" % (lab, len(v), name, geo(v),
                statistics.median(v), min(v), max(v)))
        v = [q["rx_to_tend"] / q["rx_est"] for q in sub]
        say("%-26s (%2d) %-32s geo %.3g  median %.3g  range %.3g-%.3g" % (lab, len(sub), "NFsim reactions / extrapolated",
            geo(v), statistics.median(v), min(v), max(v)))
        for dev in ("gpu", "cpu"):
            k = dev + "_tph"
            pa = [q[k] / q["A"] for q in sub if q[k]]
            mi = [q[k] / q["steady"] for q in sub if q[k]]
            ms = [q[k] / q["steady_su"] for q in sub if q[k] and q["steady_su"]]
            pas = [q[k] / q["A"] for q in sub if q[k] and q["steady_su"]]
            say("%-26s %s/NFsim geo: published %.3g, measured incl. start-up %.3g (n %d); start-up excluded %.3g vs published %.3g (n %d)"
                % (lab, dev.upper(), geo(pa), geo(mi), len(mi), geo(ms), geo(pas), len(ms)))
        say("%-26s start-up dominated (no start-up-excluded figure): %d" % (lab, sum(q["startup_dominated"] for q in sub)))
    failed = [q["tag"] for q in rows if "steady" not in q]
    far = [q["tag"] for q in done if q["steady_su"] and not 0.5 <= q["steady_su"] / q["A"] <= 2.0]
    verdict = "FAIL" if failed or not done else ("JUDGE" if far else "PASS")
    say("models measured %d of %d selected; failed: %s; start-up-excluded measured/A outside 0.5-2: %s"
        % (len(done), len(rows), ", ".join(failed) or "none", ", ".join(far) or "none"))
    say("VERDICT: %s" % verdict)
    out.close()
    return 0 if verdict != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
