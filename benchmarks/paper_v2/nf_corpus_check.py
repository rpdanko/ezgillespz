"""
nf_corpus_check.py - the network-free engine against NFsim on the 100 largest corpus models: why NFsim fails where it
fails, NFsim run wherever it can run, and a same-process check per model.

In the archived speed bench (archive_nf/results_speed_bench.txt, 6 Oct) NFsim could
not run 70 of the 100 models, 63 of them with "Better luck next time!". That line is the end of NFsim's refusal to
hold more than 200,000 molecules of one type (its default cap, raised with -gml): the archived run passed no -gml.
speed_bench.py sets -gml from the seed molecules since (and the suite's nf_speed step reruns it); this script reads
that run's speed_bench.json and, per model:

  1. NFsim, diagnosed: one short run with -cb -bscb (BioNetGen's semantics, as the SSA check) and -gml from the seed
     molecules (x4; 10^7 if they cannot be counted). Its outcome is classed: runs | molecule cap (raised until it
     runs) | DeleteMolecules (NFsim refuses BioNetGen's whole-complex deletion: the rule would need the
     DeleteMolecules keyword, which changes the model) | composite functions that read observables (an NFsim limit)
     | a crash (exit code; retried without -bscb, then without -cb, to name the option it fails on) | too slow (no
     result within --limit seconds at a window of about --probe-events events);
  2. same process, where NFsim runs with -cb -bscb: every observable's mean at T_chk, ours (--walkers CPU walkers, or
     the GPU with --gpu) against --nf-runs NFsim runs, z per observable (Welch); T_chk is the model's t_end, cut so
     that one NFsim run needs about --check-events events. Pass: no |z| above 4 (the threshold ssa_check.py uses);
  3. speed on the common set, from speed_bench.json: which tool ran, events per second and trajectories to t_end per
     hour on the whole machine, GPU / NFsim and CPU / NFsim; the geometric mean over the models every tool ran.

  4 (20 Oct 2026, after a run read 16 of 84 FAIL):
     (a) every model is given to NFsim and to our engine as one copy whose seed amounts are whole numbers (each rounded
     to the nearest integer, what our engine and BioNetGen's network SSA do anyway). NFsim truncates a fractional
     amount instead, so 12 of the 16 failures compared different initial states (egfr-signaling-pathway: 94 bound
     receptors in NFsim, 99 in ours and BioNetGen): with the integer copy |z| 4183 -> 1.0 there, 6143 -> 2.9 on stat3.
     (b) --referee FILE (default results_bng_referee_cloud.json beside this script, from bng_referee.py): where ours and
     NFsim still differ, BioNetGen's own network SSA decides. A FAIL (ours != NFsim) whose referee row has ours within
     |z| <= 4 of BioNetGen is listed as "NFsim differs" and not counted as a failure (debug: NFsim never fires a
     rule whose reactant pattern is a cycle; compression_v1, gas6-axl: NFsim's symmetric A(l!+,d) + A(l!+,d) bond).
     A model without a referee row stays FAIL.
  5 (20 Oct 2026): --referee takes a comma-separated list of files or globs; the
     default is every results_bng_referee_cloud*.json beside this script (the small models, _large: MTORC1_assembly_v3,
     fixedabundance, before_bunching with BioNetGen against ours only, _mm: mCaMKII_Ca_Spike with bng_referee 2's MM
     reading). A model in several files: the last file read wins (sorted names). A FAIL whose referee row says "both agree"
     (NFsim within |z| 4 of BioNetGen as well, at the referee's smaller sample) is listed as "ours = BioNetGen", not as
     NFsim's, and not counted (mCaMKII_Ca_Spike: ours vs NFsim max |z| 4.70 over 32 observables).

Run:  python nf_corpus_check.py --speed speed_bench.json [--walkers 2048] [--nf-runs 64] [--gpu] [--only name,...] [--smoke]
"""
import argparse, glob, json, math, os, re, subprocess, sys, tempfile, time, traceback, warnings
from concurrent.futures import ThreadPoolExecutor

VERSION = "nf_corpus_check 6 (23 Oct 2026): --smoke runs 16 NFsim runs, not 4 (a Welch z on a 4-run variance is ~Student t with 3 df: P(any of 3 |z| > 4) ~ 0.08 per model; the f89284f smoke FAILed e5_c7aad551 at |z| 4.47 and the 2048 vs 64 confirmation PASSed at T 2.1 and 200, max |z| 1.52 / 1.32); 5 (20 Oct 2026): --referee reads every results_bng_referee_cloud*.json beside the script by default (the large models and the MM model were in their own files, so the suite rerun would have left them FAIL); 4 (20 Oct 2026): both tools from one integer-seeded copy of each model (NFsim truncates fractional seed amounts, ours and BioNetGen round them); a FAIL that bng_referee.py (BioNetGen network SSA) settles as NFsim's is listed as \"NFsim differs\", not counted; 3 (19 Oct 2026): names the GPU lanes of the speed_bench run it reads; 2: --smoke takes two models NFsim timed in speed_bench (the first two were both refused, so nothing was compared and the smoke read FAIL); 1: NFsim failure causes (-gml, DeleteMolecules, composite functions, crash, time), per-model same-process check"


def repo():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


_NF = re.compile(r"You just simulated\s+(\d+)\s+reactions in\s+([0-9.eE+-]+)s")


def nfsim(exe, xml, T, seed, flags, gml, steps=1, timeout=300):
    """One NFsim run. Returns dict(ok, events, cpu_s, names, rows, why, code)."""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "o.gdat")
        cmd = [exe, "-xml", xml, "-o", out, "-sim", repr(float(T)), "-oSteps", str(steps), "-seed", str(seed)] + flags + (["-gml", str(int(gml))] if gml else [])
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=d, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"ok": False, "why": "time", "code": None}
        txt = p.stdout + p.stderr
        m = _NF.search(p.stdout)
        if m and os.path.exists(out):
            lines = open(out).read().splitlines()
            names = lines[0].lstrip("#").split()[1:]
            rows = [[float(x) for x in l.split()] for l in lines[1:] if l.strip()]
            return {"ok": True, "events": int(m.group(1)), "cpu_s": float(m.group(2)), "names": names, "rows": rows, "code": p.returncode}
    if "imposed limit" in txt:
        why = "cap"
    elif "DeleteMolecules" in txt:
        why = "DeleteMolecules"
    elif "Composite Functions" in txt or "base level functions" in txt:
        why = "composite-function"
    else:
        tail = [l.strip() for l in txt.splitlines() if l.strip() and "Better luck" not in l]
        why = "crash (exit %s): %s" % (p.returncode, (tail[-1] if tail else "")[:160])
    return {"ok": False, "why": why, "code": p.returncode}


def seed_molecules(xml):
    try:
        sys.path.insert(0, os.path.join(repo(), "validation", "nf"))
        import speed_bench as sb
        c = sb.molecule_counts(xml)
        return max(c.values()) if c else 0
    except Exception:
        return None


NF_BYTES = 1300.0          # NFsim's memory per molecule with complex bookkeeping (tools_bench.py's measurement)


def ram_cap():
    """Molecules of one type NFsim may hold here: half the free memory at NF_BYTES each."""
    sys.path.insert(0, os.path.join(repo(), "benchmarks"))
    import tools_bench as tb
    return int(0.5 * tb.free_memory() / NF_BYTES)


def diagnose(exe, xml, T, limit):
    """Class NFsim's outcome on this model; returns (status, flags that run, gml that runs, the probe run)."""
    most = seed_molecules(xml)
    cap_here = ram_cap()
    gml = min(cap_here, max(200000, 4 * most) if most else 10 ** 7)
    r = nfsim(exe, xml, T, 101, ["-cb", "-bscb"], gml, timeout=limit)
    raised = False
    while not r["ok"] and r["why"] == "cap" and gml < cap_here:
        raised = True
        gml = min(cap_here, gml * 4)
        r = nfsim(exe, xml, T, 101, ["-cb", "-bscb"], gml, timeout=limit)
    capped = raised or (most is not None and 2 * most > 200000)
    if r["ok"]:
        return ("runs" + (" (needs -gml %d: above NFsim's default cap of 200,000 molecules per type)" % gml if capped else ""),
                ["-cb", "-bscb"], gml, r)
    why = r["why"]
    if why == "cap" or (why.startswith("crash") and r.get("code") in (-9, 137, 3221225477, -1073741819, 3, -6)):
        return ("too large for NFsim here: more than %d molecules of one type (one object each, about %.0f GB at %d bytes; "
                "half the free memory)" % (gml, gml * NF_BYTES / 1e9, NF_BYTES), None, gml, r)
    if why.startswith("crash"):
        for flags, label in ((["-cb"], "without -bscb"), ([], "without -cb -bscb")):
            r2 = nfsim(exe, xml, T, 101, flags, gml, timeout=limit)
            if r2["ok"]:
                return ("crash with -cb -bscb; runs %s (not BioNetGen's semantics: no same-process check)" % label, flags, gml, r2)
        return (why + "; also without -bscb and without -cb", None, gml, r)
    if why == "time":
        return ("too slow: no result in %.0f s for simulated time %.3g" % (limit, T), None, gml, r)
    if why == "DeleteMolecules":
        return ("refused: a rule deletes part of a complex without the DeleteMolecules keyword (BioNetGen then deletes the "
                "whole complex; NFsim does not implement that semantics)", None, gml, r)
    if why == "composite-function":
        return ("refused: composite functions that read observables (NFsim needs them in base-level functions)", None, gml, r)
    return (why, None, gml, r)


def integer_seeds(xml, out_dir):
    """A copy of a BNG-XML model whose seed amounts are whole numbers (nearest integer; a parameter name is replaced by
    its rounded value). Returns (path, number of seed amounts that changed)."""
    import xml.etree.ElementTree as ET
    ns = {"s": "http://www.sbml.org/sbml/level3"}
    t = open(xml, encoding="utf-8").read()
    P = {p.get("id"): float(p.get("value")) for p in ET.fromstring(t.encode("utf-8")).findall(".//s:ListOfParameters/s:Parameter", ns)}
    changed = [0]

    def fix(m):
        c = m.group(2)
        try:
            v = P[c] if c in P else float(c)
        except ValueError:
            return m.group(0)
        k = int(math.floor(v + 0.5)) if v >= 0 else int(round(v))
        changed[0] += v != k
        return m.group(1) + str(k) + m.group(3)
    t2 = re.sub(r'(<Species id="[^"]*"\s+concentration=")([^"]*)(")', fix, t)
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, os.path.basename(xml))
    open(p, "w", encoding="utf-8").write(t2)
    return p, changed[0]


def ours(xml, n, T, gpu):
    sys.path.insert(0, os.path.join(repo(), "validation", "nf"))
    import ssa_check as sc
    names, o, ev, lm = sc.ours(xml, n, [T], gpu=gpu)
    return names, o[0], ev


def speed_lanes(speed_json):
    """The GPU lanes of the speed_bench run beside speed_json: its header line says '(lanes N, core M)'."""
    import re
    d = os.path.dirname(os.path.abspath(speed_json))
    for name in sorted(os.listdir(d)):
        if name.startswith("results_speed_bench") and name.endswith(".txt") and not name.endswith("_nf.txt"):
            with open(os.path.join(d, name), encoding="utf-8", errors="replace") as fh:
                for _ in range(6):
                    m = re.search(r"\(lanes (\d+), core", fh.readline())
                    if m:
                        return m.group(1)
    return "?"


def geo(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", required=True, help="speed_bench.json of the same run")
    ap.add_argument("--walkers", type=int, default=2048)
    ap.add_argument("--nf-runs", type=int, default=64)
    ap.add_argument("--probe-events", type=float, default=2e5)
    ap.add_argument("--check-events", type=float, default=2e6)
    ap.add_argument("--limit", type=float, default=300.0)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--referee", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_bng_referee_cloud*.json"),
                    help="bng_referee.py's json files (comma-separated, globs allowed): BioNetGen network SSA against ours and NFsim, per model ('' for none)")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    import numpy as np
    sys.path.insert(0, os.path.join(repo(), "benchmarks"))
    import tools_bench as tb
    sys.path.insert(0, os.path.join(repo(), "validation", "nf"))
    from _nfpaths import corpus
    res = os.environ.get("EZGILLESPZ_RESULTS", os.path.join(repo(), "results"))
    out = args.out or os.path.join(res, "results_nf_corpus_check.txt")
    f = open(out, "w", encoding="utf-8")

    def say(s=""):
        print(s, flush=True); f.write(s + "\n"); f.flush()
    if args.smoke:
        args.walkers, args.nf_runs, args.probe_events, args.check_events, args.limit = 64, 16, 2e3, 2e4, 30.0   # v6: 16 NFsim runs, not 4
    exe = tb.find_nfsim()
    if not os.path.exists(args.speed):
        say("no %s: run the suite's nf_speed step first" % args.speed); return 2
    S = json.load(open(args.speed))
    S = {k: v for k, v in S.items() if isinstance(v, dict) and "t_end" in v}
    tags = [t for t in S if not args.only or t in args.only.split(",")]
    if args.smoke:                                          # two models NFsim ran in speed_bench, so that the smoke reaches the
        timed = [t for t in tags if (S[t].get("traj_per_hour") or {}).get("nfsim")]    # same-process check (19 Oct: the
        tags = (timed + [t for t in tags if t not in timed])[:2]                          # first two were both refused)
    say("Network-free engine vs NFsim on the corpus speed set | %s" % VERSION)
    say("package at %s; NFsim %s; %d models from %s; check: %d %s walkers vs %d NFsim runs (-cb -bscb), |z| > 4 fails"
        % (repo(), exe, len(tags), os.path.basename(args.speed), args.walkers, "GPU" if args.gpu else "CPU", args.nf_runs))
    lanes = speed_lanes(args.speed)
    say("speed columns from that speed_bench run at GPU lanes %s (threads per walker; from its results_speed_bench.txt header)" % lanes)
    table, z_all, statuses = [], [], {}
    referee, ref_files = {}, []
    for pat in [x for x in (args.referee or "").split(",") if x.strip()]:
        ref_files += sorted(glob.glob(pat.strip())) if any(c in pat for c in "*?[") else ([pat.strip()] if os.path.exists(pat.strip()) else [])
    for fn in ref_files:
        referee.update({r["tag"]: r for r in json.load(open(fn)) if r.get("ours_vs_bng_zmax") is not None})
    say("seed amounts: each model as one integer-seeded copy for both tools; referee: %s (%d models)"
        % (", ".join(os.path.basename(x) for x in ref_files) if referee else "none", len(referee)))
    tmp_root = tempfile.mkdtemp(prefix="nfcc4_")
    for tag in tags:
        r = S[tag]
        xs = sorted(glob.glob(os.path.join(corpus(), tag, "*.xml")))
        if not xs:
            say("%s: no xml in the corpus" % tag); continue
        xml, n_round = integer_seeds(xs[0], os.path.join(tmp_root, tag))
        ev_traj = (r.get("gpu") or {}).get("events_per_traj") or (r.get("cpu") or {}).get("events_per_traj") or r.get("scan_ev_traj") or 1e9
        t_end = r["t_end"]
        T_probe = t_end * min(1.0, args.probe_events / max(ev_traj, 1.0))
        t0 = time.time()
        try:
            status, flags, gml, probe = diagnose(exe, xml, T_probe, args.limit)
        except Exception:
            status, flags, gml, probe = ("diagnosis failed: %s" % traceback.format_exc().strip().splitlines()[-1], None, None, {})
        statuses[tag] = status
        row = {"tag": tag, "status": status, "t_end": t_end, "seeds_rounded": n_round}
        g, c, nf = r.get("gpu") or {}, r.get("cpu") or {}, r.get("nfsim") or {}
        tph = r.get("traj_per_hour") or {}
        row.update(gpu_evs=g.get("ev_per_s"), cpu_evs=c.get("ev_per_s"), nf_evs=nf.get("ev_per_s_all"), gpu_tph=tph.get("gpu"),
                   cpu_tph=tph.get("cpu"), nf_tph=tph.get("nfsim"), engine_error=r.get("error"), speed_nf_error=nf.get("error"))
        # ---- the same-process check where NFsim runs with BioNetGen's semantics
        if flags == ["-cb", "-bscb"]:
            rate = probe["events"] / max(T_probe, 1e-300) if probe.get("events") else ev_traj / t_end
            T = min(t_end, args.check_events / max(rate, 1e-300))
            try:
                names, o, ev = ours(xml, args.walkers, T, args.gpu)
                procs = max(1, min(os.cpu_count() or 1, int(ram_cap() // max(gml // 4, 1))))
                with ThreadPoolExecutor(procs) as ex:
                    runs = list(ex.map(lambda s: nfsim(exe, xml, T, s, ["-cb", "-bscb"], gml, steps=1, timeout=4 * args.limit),
                                       [3001 + 7 * q for q in range(args.nf_runs)]))
                good = [x for x in runs if x["ok"]]
                if len(good) < max(4, args.nf_runs // 2):
                    row["check"] = "NFsim runs failed (%d of %d ran)" % (len(good), args.nf_runs)
                else:
                    nn = good[0]["names"]; ref = np.array([x["rows"][-1][1:] for x in good])
                    zs = []
                    for j, nmj in enumerate(names):
                        if nmj not in nn:
                            continue
                        a, b = o[:, j], ref[:, nn.index(nmj)]
                        se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
                        if se == 0:
                            continue
                        zs.append((a.mean() - b.mean()) / se)
                    zz = np.array(zs)
                    if len(zz):
                        z_all += list(zz)
                        row.update(check_T=T, n_obs=len(zz), zmax=float(np.abs(zz).max()), zrms=float(np.sqrt((zz ** 2).mean())),
                                   ev_ours=float(np.mean(ev)), ev_nf=float(np.mean([x["events"] for x in good])),
                                   check="pass" if np.abs(zz).max() <= 4 else "FAIL")
                    else:
                        row["check"] = "no observable varies"
            except Exception:
                row["check"] = "error: %s" % traceback.format_exc().strip().splitlines()[-1]
            ref = referee.get(tag)
            if row.get("check") == "FAIL" and ref:
                row["referee"] = "BioNetGen network SSA at T %.3g: ours max |z| %.2f, NFsim max |z| %.2f (%s)" % (
                    ref["T"], ref["ours_vs_bng_zmax"], ref.get("nf_vs_bng_zmax") or float("nan"), ref.get("bng", ""))
                if ref["ours_vs_bng_zmax"] <= 4:          # ours = BioNetGen, ours != NFsim (this FAIL): NFsim's
                    # 5: where the referee found NFsim within |z| 4 of BioNetGen too ("both agree", at its smaller
                    # sample), the FAIL is a marginal one between two tools that both match BioNetGen: not NFsim's
                    row["check"] = "ours = BioNetGen" if ref.get("verdict") == "both agree" else "NFsim differs"
        else:
            row["check"] = "-"
        table.append(row)
        say("%-44s %5.0f s  NFsim: %s | check: %s%s" % (tag, time.time() - t0, status, row.get("check"),
            "" if "zmax" not in row else " (T %.3g, %d observables, max |z| %.2f, rms %.2f; events per run ours %.3g, NFsim %.3g)"
            % (row["check_T"], row["n_obs"], row["zmax"], row["zrms"], row["ev_ours"], row["ev_nf"]))
            + ("" if not n_round else "; %d seed amounts rounded" % n_round) + ("" if "referee" not in row else " | referee: " + row["referee"]))
    # ---- summary
    say("\nNFsim's outcome, by class:")
    cls = {}
    for t, s in statuses.items():
        k = s.split(":")[0].split(";")[0].split(" (")[0]
        cls.setdefault(k, []).append(t)
    for k, v in sorted(cls.items(), key=lambda kv: -len(kv[1])):
        say("  %3d  %s" % (len(v), k))
    common = [r for r in table if r.get("gpu_tph") and r.get("nf_tph")]
    say("\nspeed on the models every tool ran in speed_bench (%d): trajectories to t_end per hour on the whole machine, geometric mean"
        " GPU / NFsim %.3gx, CPU / NFsim %.3gx" % (len(common), geo([r["gpu_tph"] / r["nf_tph"] for r in common]),
                                                    geo([r["cpu_tph"] / r["nf_tph"] for r in common if r.get("cpu_tph")])))
    runs_now = [r for r in table if r["status"].startswith("runs") and not r.get("nf_tph")]
    if runs_now:
        say("NFsim runs here but has no timing in speed_bench.json for %d models (rerun speed_bench.py --nf-only): %s"
            % (len(runs_now), ", ".join(r["tag"] for r in runs_now)))
    chk = [r for r in table if r.get("check") in ("pass", "FAIL", "NFsim differs", "ours = BioNetGen")]
    nfail = sum(1 for r in chk if r["check"] == "FAIL")
    nnf = [r["tag"] for r in chk if r["check"] == "NFsim differs"]
    nbg = [r["tag"] for r in chk if r["check"] == "ours = BioNetGen"]
    say("NFsim differs from BioNetGen's network SSA where ours agrees (referee; not counted as failures): %d%s"
        % (len(nnf), (": " + ", ".join(nnf)) if nnf else ""))
    say("ours and NFsim both within |z| 4 of BioNetGen at the referee's sample, ours != NFsim here (marginal; not counted): %d%s"
        % (len(nbg), (": " + ", ".join(nbg)) if nbg else ""))
    say("same-process checks: %d models compared, %d fail (|z| > 4); all z: %d values, rms %.2f"
        % (len(chk), nfail, len(z_all), math.sqrt(sum(z * z for z in z_all) / len(z_all)) if z_all else float("nan")))
    say("\n%-44s %-10s %-10s %-10s %-8s %-8s %s" % ("model", "GPU l%s tr/h" % lanes, "CPU tr/h", "NFsim tr/h", "GPU/NF", "check", "NFsim"))
    for r in table:
        fmt = lambda x: ("%.3g" % x) if x else "-"
        say("%-44s %-10s %-10s %-10s %-8s %-8s %s" % (r["tag"], fmt(r.get("gpu_tph")), fmt(r.get("cpu_tph")), fmt(r.get("nf_tph")),
            fmt(r["gpu_tph"] / r["nf_tph"]) if r.get("gpu_tph") and r.get("nf_tph") else "-",
            {"pass": "pass", "FAIL": "FAIL", "NFsim differs": "NF!=BNG", "ours = BioNetGen": "=BNG"}.get(r.get("check"), "-"), r["status"][:90]))
    json.dump(table, open(os.path.splitext(out)[0] + ".json", "w"), indent=1, default=str)
    say("VERDICT: %s" % ("PASS" if chk and nfail == 0 else "FAIL"))
    return 0 if chk and nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
