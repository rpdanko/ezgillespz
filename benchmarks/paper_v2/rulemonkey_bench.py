r"""
RuleMonkey benchmark.

What is benchmarked: RuleMonkey 3.x (richardposner/RuleMonkey, the C++17 rewrite of Colvin et al. 2010), as bngsim embeds
it - from rerun 4 bngsim 0.19.0 = RuleMonkey 3.13.0 (reruns 1-3: bngsim 0.16.0 = RuleMonkey 3.10.1)
(bngsim.RuleMonkeySession, the "nf_exact" backend), one simulation per process. NFsim's own -rm mode is not
used: NFsim 2.0 disabled it (RuleWorld/nfsim #116, wrong results / crashes).

Models and reference: the same as nfsim_throughput.py - the 86 corpus models with a published GPU/NFsim ratio in
results/archive_jrf_2026-12/speed_bench_rtx5070ti_c5719a9_fnlayout (speed_bench.json), the same subset rule (--max-s, --n-ext, --n-full),
the same P (the recorded NFsim run's process count) and t_end, block same-complex binding on (NFsim ran -cb -bscb;
RuleMonkeySession's default). Our tr/h (GPU, CPU) are the reference file's; NFsim's measured tr/h are
results_nfsim_throughput.json's where that run measured the model, otherwise the published figure (marked 'pub').

Per model:
  speed      P RuleMonkey processes, each one run to t_end, distinct seeds, all at once; each times its own
             start-up (session + initialize: reading the XML, building molecules) and its simulation.
             tr/h steady = P x 3600 / mean per-process (start-up + sim); tr/h sim = P x 3600 / mean sim (start-up excluded,
             as the manuscript leaves start-up untimed for every tool). events/s per core = RuleMonkey's own step count.
  agreement  (models whose recorded NFsim CPU s / trajectory <= --agree-max-s) NFsim (bng-win 0.8.7, -cb -bscb) P runs to
             t_end alongside; each observable at t_end: Welch z of RuleMonkey vs NFsim means; flagged if
             |z| > z_Bonferroni(0.01 / number of observables). A flag is a disagreement between the two outside
             engines, reported, not a failure of this run; P runs give a coarse test (catches gross errors only).

  guard (8 Dec 2026)  a RuleMonkey run that fires <= 1 event or whose clock stops short of t_end is an error; a batch
             with any such run is retried once (row "stuck_first_try" keeps the first try's runs).
  no molecule limit (8 Dec 2026)  the stuck runs were RuleMonkey's GLOBAL molecule_limit set to NFsim's PER-TYPE -gml:
             a model starting above it fires 1 event and returns. RuleMonkey now runs with no limit; NFsim keeps -gml.
  rerun 4 (9 Dec 2026, after the diagnosis of rerun 3)
    version  RuleMonkey 3.10.1 (bngsim 0.16.0) with block_same_complex_binding=True never fired sensitivity's ONE-pattern
             ring-closure rules (docked kinase's catalytic site binding its substrate): pS* ~0 vs NFsim 350-3840 at t 61.2.
             RuleMonkey 3.13.0 (bngsim 0.19.0), same flag, agrees (|z| <= 1.3); its changelog fixes ring rules that never
             fired, bond-split checks and the Fixed-species clamp. Hence the move to bngsim 0.19.0. Blocking stays on
             (RuleMonkey's strict-BNGL default; 3.13 deprecates off). Models with a one-pattern AddBond rule (row
             "ring_rules": n) always get the agreement arm, whatever their NFsim cost.
    seed counts  RuleMonkey (and ours) round non-integer seed counts, NFsim truncates them (synaptic-plasticity: AMPAR 100
             vs 99 for the whole run). The agreement arm now gives NFsim a copy of the XML with seed counts rounded
             (row "seeds_rounded": n), so both engines start from the same state. Timing runs are unchanged.
    limits   from NFsim's MEASURED wall time per trajectory (results_nfsim_throughput.json mean_wall, else its batch_wall),
             not the recorded extrapolated CPU s (MTORC1: 731 recorded vs 1265 measured): max(3600, 8 x base + 600) s.
             RuleMonkey took ~4-7x NFsim's time on MTORC1 / MAPK / eff_val (16 processes on 8 physical cores).
    skipped  --skip (default fixedabundance_a2a478e0): RuleMonkey holds its clamped (Fixed) species exactly (NFsim lets
             it drift, z 13 at t 0.05) at ~180 events/s (3.10.1) / ~670 events/s (3.13.0) vs NFsim's 6e5 - ~16 h to
             t_end on 3.13.0; reported as a row, not run.

  python rulemonkey_bench.py [--smoke] [--n-ext 21] [--n-full 10] [--max-s 1500] [--agree-max-s 120] [--only tag ...]
  -> results_rulemonkey_bench[_smoke].txt / .json ; VERDICT PASS (every selected model measured), JUDGE (measured,
     but an agreement flag or a RuleMonkey failure on some models), FAIL (nothing measured)
"""
import argparse, glob, json, math, os, statistics, sys, time, hashlib, traceback
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nfsim_throughput as nt                      # corpus unpacker, NFsim runner, reference paths

HERE = nt.HERE

RUN, NFSIM = nt.RUN, nt.NFSIM


def ring_rules(xml):
    """Rules with ONE reactant pattern and an AddBond (ring closure inside one complex). RuleMonkey 3.10.1 never fired
    these under block_same_complex_binding; 3.13.0 does. Such models always get the agreement arm (rerun 4, 9 Dec 2026)."""
    import xml.etree.ElementTree as ET
    tl = lambda e: e.tag.split("}")[-1]
    n = 0
    for rr in ET.parse(xml).getroot().iter():
        if tl(rr) != "ReactionRule":
            continue
        rps = sum(1 for e in rr.iter() if tl(e) == "ReactantPattern")
        if rps == 1 and any(tl(e) == "AddBond" for e in rr.iter()):
            n += 1
    return n


def rounded_seed_xml(xml, d):
    """Copy of xml in d with every Species concentration given as its rounded count (RuleMonkey's and our convention;
    NFsim truncates). Returns (path, number of seeds whose count changed from NFsim's truncation)."""
    import re
    text = open(xml, encoding="utf-8").read()
    params = dict(re.findall(r'<Parameter id="([^"]+)"[^>]*\bvalue="([^"]+)"', text))
    changed = [0]

    def fix(m):
        c = m.group(2)
        try:
            v = float(c)
        except ValueError:
            v = float(params.get(c, "nan"))
        if v != v:
            return m.group(0)
        n = int(round(v))
        if n != int(v):
            changed[0] += 1
        return '%s"%d"' % (m.group(1), n)
    out = re.sub(r'(<Species id="[^"]+"\s+concentration=)"([^"]+)"', fix, text)
    p = os.path.join(d, os.path.basename(xml))
    open(p, "w", encoding="utf-8").write(out)
    return p, changed[0]


def _rm_child(job, q):
    xml, t_end, seed, gml, bscb = job
    try:
        import warnings
        warnings.simplefilter("ignore")
        from bngsim import RuleMonkeySession
        t0 = time.perf_counter()
        # no molecule_limit (8 Dec 2026, release): RuleMonkey's limit is GLOBAL (all molecules), NFsim's -gml is PER TYPE;
        # passing NFsim's gml made RuleMonkey stop silently after 1 event on models whose total start count exceeds it
        # (Lin_TCR, RAS_module, IgE_v3, MAPK_v1). gml stays in the job tuple for the NFsim agreement arm only.
        s = RuleMonkeySession(xml, molecule_limit=None, block_same_complex_binding=bscb)
        s.initialize(seed)
        init = time.perf_counter() - t0
        t0 = time.perf_counter()
        res = s.simulate(0.0, float(t_end), 2)
        sim = time.perf_counter() - t0
        names = list(s.get_observable_names())
        vals = [float(v) for v in s.get_observable_values()]
        n = int(res.solver_stats["n_steps"])
        t_now = float(s.current_time)                      # where RuleMonkey's clock stopped (guard, 8 Dec)
        s.destroy()
        q.put({"seed": seed, "init_s": init, "sim_s": sim, "events": n, "t_reached": t_now, "obs": dict(zip(names, vals))})
    except Exception:
        q.put({"seed": seed, "error": traceback.format_exc().strip().splitlines()[-1][:200]})


def rm_batch(xml, t_end, P, gml, limit, seed0, bscb=True):
    """P RuleMonkey processes at once; any still running after `limit` s is terminated and counted as an error."""
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    seeds = [seed0 + 7 * i for i in range(P)]
    ps = [ctx.Process(target=_rm_child, args=((xml, t_end, s, gml, bscb), q)) for s in seeds]
    t0 = time.perf_counter()
    for p in ps:
        p.start()
    out, end = [], time.time() + limit
    while len(out) < P and time.time() < end:
        try:
            out.append(q.get(timeout=min(5.0, max(0.1, end - time.time()))))
        except Exception:
            if not any(p.is_alive() for p in ps) and q.empty():
                break
    for p in ps:
        if p.is_alive():
            p.terminate()
        p.join(5)
    got = {r["seed"] for r in out}
    out += [{"seed": s, "error": "limit %.0f s" % limit} for s in seeds if s not in got]
    return out, time.perf_counter() - t0


def stuck_runs(rs, t_end):
    """Guard (8 Dec 2026): an earlier run had 4 models where all 16 RuleMonkey runs returned after
    1 event in milliseconds (not reproduced since). A run that
    fired <= 1 event, or whose clock stopped short of t_end, is turned into an error in place; returns copies of them."""
    bad = []
    for q in rs:
        if "error" in q:
            continue
        tr = q.get("t_reached")
        if q["events"] <= 1 or (tr is not None and tr < t_end * (1.0 - 1e-9)):
            q["error"] = "stopped early: %d event(s), clock at %s of t_end %g" % (q["events"], tr, t_end)
            bad.append(dict(q))
    return bad


def nf_final(xml, t_end, P, gml, limit, seed0):
    """NFsim (-cb -bscb) P runs to t_end; observables at the last row of each .gdat."""
    import subprocess, tempfile
    from concurrent.futures import ThreadPoolExecutor

    def one(seed):
        with tempfile.TemporaryDirectory() as d:
            g = os.path.join(d, "o.gdat")
            cmd = [NFSIM, "-xml", xml, "-o", g, "-sim", repr(float(t_end)), "-oSteps", "1", "-seed", str(seed), "-cb", "-bscb"]
            if gml:
                cmd += ["-gml", str(int(gml))]
            try:
                subprocess.run(cmd, capture_output=True, text=True, cwd=d, timeout=limit)
            except subprocess.TimeoutExpired:
                return {"error": "limit"}
            if not os.path.exists(g):
                return {"error": "no gdat"}
            lines = [l for l in open(g) if l.strip()]
            head = lines[0].lstrip("#").split()
            last = [float(v) for v in lines[-1].split()]
            return {"obs": dict(zip(head[1:], last[1:])), "t": last[0]}
    with ThreadPoolExecutor(P) as ex:
        return list(ex.map(one, [seed0 + 7 * i for i in range(P)]))


def zcrit(alpha):
    """two-sided normal critical value, by bisection on erfc."""
    lo, hi = 0.0, 40.0
    for _ in range(200):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if math.erfc(m / math.sqrt(2)) > alpha else (lo, m)
    return hi


def agree(rm, nf):
    names = sorted(set(rm[0]["obs"]) & set(nf[0]["obs"]))
    if not names:
        return None
    zc = zcrit(0.01 / len(names)); worst = (0.0, None); flags = []
    for k in names:
        a = [r["obs"][k] for r in rm]; b = [r["obs"][k] for r in nf]
        ma, mb = statistics.mean(a), statistics.mean(b)
        va = statistics.variance(a) if len(a) > 1 else 0.0
        vb = statistics.variance(b) if len(b) > 1 else 0.0
        se = math.sqrt(va / len(a) + vb / len(b))
        if se == 0:
            z = 0.0 if ma == mb else float("inf")
        else:
            z = (ma - mb) / se
        if abs(z) > abs(worst[0]):
            worst = (z, k)
        if abs(z) > zc:
            flags.append("%s rm %.4g nf %.4g z %.2g" % (k, ma, mb, z))
    return {"n_obs": len(names), "z_crit": zc, "worst_z": worst[0], "worst_obs": worst[1], "flags": flags}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="2 smallest models, 2 processes, to t_end")
    ap.add_argument("--n-ext", type=int, default=21)
    ap.add_argument("--n-full", type=int, default=10)
    ap.add_argument("--max-s", type=float, default=1500.0)
    ap.add_argument("--agree-max-s", type=float, default=120.0)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip", nargs="*", default=["fixedabundance_a2a478e0"],
                    help="selected but not run (reported as a row): RuleMonkey known too slow there (rerun 4 diagnosis)")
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
        sel = nt.spread([x for x in ok if x["ext"]], a.n_ext) + nt.spread([x for x in ok if not x["ext"]], a.n_full)
    nfm, nfw = {}, {}
    pj = os.path.join(HERE, "results_nfsim_throughput.json")
    if os.path.exists(pj):
        nfj = json.load(open(pj))
        nfm = {q["tag"]: q for q in nfj if q.get("steady")}
        # measured NFsim wall s per trajectory (rerun 4 limits): mean_wall, else the batch's wall
        nfw = {q["tag"]: (q.get("mean_wall") or q.get("batch_wall")) for q in nfj if q.get("mean_wall") or q.get("batch_wall")}
    cdir = nt.corpus_dir()
    suf = "_smoke" if a.smoke else ""
    out = open(os.path.join(HERE, "results_rulemonkey_bench%s.txt" % suf), "w")

    def say(s=""):
        print(s, flush=True); out.write(s + "\n"); out.flush()

    import bngsim
    sha = hashlib.sha256(open(NFSIM, "rb").read()).hexdigest()[:16]
    say("# rulemonkey_bench.py %s (rerun 4) | machine %s | RuleMonkey 3.x via bngsim %s (%s), block same-complex binding on,"
        " (RuleMonkey's strict-BNGL default)"
        % (time.strftime("%Y-%m-%d %H:%M"), os.environ.get("COMPUTERNAME", "?"), bngsim.__version__, os.path.dirname(bngsim.__file__)))
    say("# agreement arm: NFsim %s (sha256 %s..., -cb -bscb), seed counts rounded as RuleMonkey does, on models with recorded"
        " NFsim CPU s/traj <= %g and on every ring-closure model" % (NFSIM, sha, a.agree_max_s))
    say("# RuleMonkey limit per model: max(3600, 8 x NFsim measured wall s/traj + 600) s; skipped: %s"
        % (", ".join(a.skip) or "none"))
    say("# reference: %s (package c5719a9 + fn-auto-layout). Our tr/h are the reference file's; NFsim tr/h measured = "
        "results_nfsim_throughput.json (28 Nov 2026) where present, else published ('pub')." % os.path.join(RUN, "speed_bench.json"))
    say("# subset rule: --max-s %g, --n-ext %d, --n-full %d%s; not measured (recorded NFsim CPU s/traj > max-s): %s"
        % (a.max_s, a.n_ext, a.n_full, " SMOKE" if a.smoke else "",
           ", ".join("%s (%.0f s)" % (x["tag"], x["cpu_s"]) for x in too_long) or "none"))
    say("%-40s %3s %3s | %8s %8s %9s %9s %9s | %9s %4s %9s %9s | %7s %7s %7s | %s" % (
        "model", "ext", "P", "init s", "sim s", "RM ev/s", "RM tr/h", "RM-su", "NF tr/h", "src", "GPU tr/h", "CPU tr/h",
        "RM/NF", "GPU/RM", "CPU/RM", "agreement"))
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
        if tag in (a.skip or []):
            say("%-40s %3s %3d  skipped (--skip): RuleMonkey ~670 events/s here (clamped species), ~16 h to t_end"
                % (tag[:40], "yes" if x["ext"] else "", P))
            rows.append(dict(tag=tag, ext=x["ext"], P=P, t_end=t_end, skipped=True))
            continue
        nring = ring_rules(xml)
        bscb = True                                   # 3.13.0 fires ring closures under it (rerun 4 probe)
        base = max(nfw.get(tag) or 0.0, x["cpu_s"])
        limit = max(3600.0, 8.0 * base + 600.0)
        rs, bw = rm_batch(xml, t_end, P, gml, limit, 101, bscb)
        stuck_first = stuck_runs(rs, t_end)
        if stuck_first:                                    # guard (8 Dec): one fresh retry of the whole batch
            say("%-40s guard: %d of %d runs stopped early (%s); retrying the batch once"
                % (tag[:40], len(stuck_first), P, stuck_first[0]["error"]))
            rs, bw = rm_batch(xml, t_end, P, gml, limit, 101, bscb)
            stuck_runs(rs, t_end)
        good = [q for q in rs if "error" not in q]
        if tag in nfm and not a.smoke:
            NF, src = nfm[tag]["steady"], "meas"
        else:
            NF, src = r["traj_per_hour"]["nfsim"] * (P / (nf.get("procs") or 16) if a.smoke else 1.0), "pub"
        row = dict(tag=tag, ext=x["ext"], P=P, t_end=t_end, nf_tph=NF, nf_src=src, gpu_tph=r["traj_per_hour"]["gpu"],
                   cpu_tph=r["traj_per_hour"].get("cpu"), runs=rs, batch_wall=bw,
                   errors=[q["error"] for q in rs if "error" in q], stuck_first_try=stuck_first,
                   ring_rules=nring, bscb=bscb, limit_s=limit)
        if len(good) < P:
            say("%-40s %3s %3d  RuleMonkey: %d of %d runs failed: %s" % (tag[:40], "yes" if x["ext"] else "", P, P - len(good), P,
                                                                       "; ".join(sorted(set(row["errors"])))[:160]))
            rows.append(row)
            json.dump(rows, open(os.path.join(HERE, "results_rulemonkey_bench%s.json" % suf), "w"), indent=1)
            continue
        mi = statistics.mean(q["init_s"] for q in good); ms = statistics.mean(q["sim_s"] for q in good)
        ev = statistics.mean(q["events"] for q in good)
        st, st_su = P * 3600.0 / (mi + ms), P * 3600.0 / max(ms, 1e-9)
        row.update(init_s=mi, sim_s=ms, events=ev, ev_per_s=ev / max(ms, 1e-9), rm_tph=st, rm_tph_su=st_su)
        ag = "-"
        if x["cpu_s"] <= a.agree_max_s or nring:
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                rxml, nchg = rounded_seed_xml(xml, td)
                row["seeds_rounded"] = nchg
                nfr = [q for q in nf_final(rxml, t_end, P, gml, max(600.0, 4.0 * base + 300.0), 101) if "obs" in q]
            if len(nfr) >= 2:
                g = agree(good, nfr)
                row["agree"] = g
                if g:
                    ag = ("FLAG %d/%d: %s" % (len(g["flags"]), g["n_obs"], "; ".join(g["flags"])[:160]) if g["flags"]
                          else "ok %d obs, worst |z| %.2g (%s) < %.2g" % (g["n_obs"], abs(g["worst_z"]), g["worst_obs"], g["z_crit"]))
            else:
                ag = "NFsim runs failed"
        rows.append(row)
        f = lambda v: "-" if v is None else "%.3g" % v
        say("%-40s %3s %3d | %8s %8s %9s %9s %9s | %9s %4s %9s %9s | %7s %7s %7s | %s" % (
            tag[:40], "yes" if x["ext"] else "", P, f(mi), f(ms), f(row["ev_per_s"]), f(st), f(st_su), f(NF), src,
            f(row["gpu_tph"]), f(row["cpu_tph"]), f(st / NF), f(row["gpu_tph"] / st_su),
            f(row["cpu_tph"] / st_su if row["cpu_tph"] else None), ag))
        json.dump(rows, open(os.path.join(HERE, "results_rulemonkey_bench%s.json" % suf), "w"), indent=1)
    say()
    done = [q for q in rows if "rm_tph" in q]
    for lab, sub in (("all measured", done), ("NFsim measured", [q for q in done if q["nf_src"] == "meas"])):
        if not sub:
            continue
        for name, v in (("RuleMonkey / NFsim tr/h (both incl. start-up)", [q["rm_tph"] / q["nf_tph"] for q in sub]),
                        ("GPU / RuleMonkey tr/h (RM start-up excluded)", [q["gpu_tph"] / q["rm_tph_su"] for q in sub]),
                        ("CPU / RuleMonkey tr/h (RM start-up excluded)", [q["cpu_tph"] / q["rm_tph_su"] for q in sub if q["cpu_tph"]])):
            if v:
                say("%-16s (%2d) %-46s geo %.3g  median %.3g  range %.3g-%.3g" % (lab, len(v), name, nt.geo(v),
                    statistics.median(v), min(v), max(v)))
    failed = [q["tag"] for q in rows if "rm_tph" not in q and not q.get("skipped")]
    skipped = [q["tag"] for q in rows if q.get("skipped")]
    if skipped:
        say("skipped (--skip, not counted as failures): %s" % ", ".join(skipped))
    flagged = [q["tag"] for q in done if (q.get("agree") or {}).get("flags")]
    checked = [q["tag"] for q in done if q.get("agree")]
    say("models measured %d of %d selected; RuleMonkey failed: %s; agreement checked on %d, flagged: %s"
        % (len(done), len(rows), ", ".join(failed) or "none", len(checked), ", ".join(flagged) or "none"))
    verdict = "FAIL" if not done else ("JUDGE" if failed or flagged else "PASS")
    say("VERDICT: %s" % verdict)
    out.close()
    return 0 if verdict != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
