"""
Step 1 of the KaSim comparison: does KaSim simulate the same
process as our engine AND NFsim, before any timing?

Models: TCR (Chylek 2014; models/nfsim/tcr.xml), TLBR below and above the gel point (corpus ft_tlbr
at S = 10, kfx 1 = sol, kfx 10 = gel: nfsim_gel.patched_xml), and 4 corpus models that
ka_translate.py translates.

Per model, at T_chk (about --check-events events per trajectory, as kappa_bench check):
  ours   the package's network-free engine, CPU (validation/nf/ssa_check.ours), --walkers walkers
  KaSim  4.1.3.1 native, --runs runs, on the Kappa text from ka_translate.py (
         rate x 1/|Aut(rule)|, {0} on every two-component left-hand side, ...); [E] and [E-] (null events) recorded
  NFsim  1.14.3 (BioNetGen 0.8.7 bng-win), -cb -bscb, --runs runs, on the same XML ours reads (the translator's
         normalised XML: Species observables read as Molecules on every side)
Tests: every observable's law, three pairs (ours-KaSim, ours-NFsim, KaSim-NFsim), lawtest.counts, Holm over the family
at alpha 1e-3; planted control (KaSim at 2 T_chk = every rate x 2, on the first model whose law moves) must be
rejected. And a second gate: the largest |z| of observable MEANS per pair against 4 (Methods' NFsim threshold).
Events per trajectory per tool, and how each counts null events, are reported beside (not a gate: the three count
differently - ours counts rejected molecularity attempts, KaSim's [E] excludes its null events [E-], NFsim reports
"Null events" apart from its reactions).

Uses kappa_bench.py and ka_translate.py (md5 in the header) and ezgillespz.testing.lawtest.

  python kasim_h2h.py check [--smoke] [--only tag,...] [--walkers 4096] [--runs 256] [--check-events 1e5]
  -> results_kasim_h2h_check[_smoke].txt (+ .json); VERDICT line. Timing (step 2) runs only on models that pass.
"""
import argparse, glob, hashlib, json, math, os, re, subprocess, sys, tempfile, time, traceback
from concurrent.futures import ThreadPoolExecutor

KB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KB_DIR)
import _common
import kappa_bench as KB          # noqa: E402
import ka_translate as KT         # noqa: E402
import nfsim_gel                  # noqa: E402  (TLBR gel scaling)
import numpy as np                # noqa: E402

VERSION = "kasim_h2h 2 (27 Nov 2026): repeated-site observables rewritten exactly (TRuML over-counts with 3+ copies); 1: three-way law check ours / KaSim / NFsim before timing"
HERE = _common.RESULTS
NFSIM = _common.nfsim()
SPEED = os.path.join(_common.SPEED_RUN, "speed_bench.json")
CORPUS4 = ["Model_V600E_BRAF_v4_fe020cd5", "Rab_v5_4_18416e24", "Rab_endosome_dynamics_3a451d82", "MS2007_tryptophan_operon_cf18bf0b"]
NULL_OBS = "%obs: '__kb_null' [E-]\n"
_NF = re.compile(r"You just simulated\s+(\d+)\s+reactions")
_NULL = re.compile(r"Null events:\s+(\d+)")
WORK = KB.WORK


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()[:12]


def nfsim_one(job):
    xml, T, seed = job
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "o.gdat")
        p = subprocess.run([NFSIM, "-xml", xml, "-o", out, "-sim", repr(float(T)), "-oSteps", "1", "-seed", str(seed),
                            "-cb", "-bscb"], capture_output=True, text=True, cwd=d, timeout=7200)
        if not os.path.exists(out):
            return None
        lines = [l for l in open(out).read().splitlines() if l.strip()]
    names = lines[0].lstrip("#").split()[1:]
    last = [float(x) for x in lines[-1].split()]
    m, nl = _NF.search(p.stdout), _NULL.search(p.stdout)
    return {"t": last[0], "obs": dict(zip(names, last[1:])), "events": int(m.group(1)) if m else None,
            "null": int(nl.group(1)) if nl else None}


def items(a):
    out = [("tcr", os.path.join(KB.MODELS_NF, "tcr.xml"), a.check_events / (1111666 / 50.0))]
    d = os.path.join(WORK, "tlbr_in"); os.makedirs(d, exist_ok=True)
    for kfx, lab, S in ((1, "tlbr_sol", 10), (10, "tlbr_gel", a.gel_S)):
        out.append((lab, nfsim_gel.patched_xml("ft_tlbr", S, kfx, d), None))      # T from a pilot of ours
    S = json.load(open(SPEED))
    sys.path.insert(0, os.path.join(KB.REPO, "validation", "nf"))
    from _nfpaths import corpus
    for tag in CORPUS4:
        r = S[tag]
        xs = sorted(glob.glob(os.path.join(corpus(), tag, "*.xml")))
        ev = r.get("events_per_traj") or (r.get("gpu") or {}).get("events_per_traj")
        out.append((tag, xs[0], min(r["t_end"], r["t_end"] * a.check_events / ev)))
    if a.only:
        out = [x for x in out if x[0] in a.only.split(",")]
    return out


def zmax(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    if se == 0:
        return 0.0 if a.mean() == b.mean() else float("inf")
    return (a.mean() - b.mean()) / se


def fix_repeated_site_obs(rec):
    """TRuML's expansion of a one-site observable on a molecule with 3+ identical sites over-counts (found 27 Nov 2026 on
    ft_tlbr: Molecules L(r!+) with L(r,r,r) -> weights 2/2/6 for 1/2/3 bound sites, BioNetGen counts 1/2/3). Rewrite every
    BNGL observable of the form `Molecules name M(s)` or `M(s!+)` whose molecule type repeats s as the exact embedding
    count sum_i |M(s_i[.])| (or [_]) over the split sites. Writes <name>_obsfix.ka beside the translator's .ka and returns
    (path, [what was rewritten]); the translator's own .ka is left as it is."""
    bngl = open(rec["bngl"]).read()
    mt = re.search(r"begin molecule types(.*?)end molecule types", bngl, re.S).group(1)
    reps = {}
    for line in mt.splitlines():
        m = re.match(r"\s*(\w+)\((.*)\)\s*$", line)
        if m:
            sites = [x.split("~")[0] for x in m.group(2).split(",") if x]
            reps[m.group(1)] = {x for x in sites if sites.count(x) > 1}
    ka = open(rec["ka"]).read()
    agents = {m.group(1): [x.split("{")[0] for x in m.group(2).split(",") if x]
              for m in re.finditer(r"%agent: (\w+)\((.*?)\)", ka)}
    done = []
    for m in re.finditer(r"^\s*Molecules\s+(\S+)\s+(\w+)\((\w+)(!\+)?\)\s*$",
                         re.search(r"begin observables(.*?)end observables", bngl, re.S).group(1), re.M):
        name, mol, site, bound = m.groups()
        if site not in reps.get(mol, ()):
            continue
        copies = [x for x in agents.get(mol, []) if re.fullmatch(re.escape(site) + r"\d+", x)]
        if not copies:
            continue
        expr = "+".join("|%s(%s[%s])|" % (mol, c, "_" if bound else ".") for c in copies)
        ka, n = re.subn(r"^%%obs: '%s' .*$" % re.escape(name), "%%obs: '%s' %s" % (name, expr), ka, flags=re.M)
        if n:
            done.append("%s = %s" % (name, expr))
    if not done:
        return rec["ka"], []
    out = os.path.splitext(rec["ka"])[0] + "_obsfix.ka"
    open(out, "w").write(ka)
    return out, done


def one(R, tag, xml_src, T, a, control, summary):
    rec = KT.translate(xml_src, os.path.join(WORK, "check", tag), name=tag)
    if "ka" not in rec:
        R.say("%s: not translated (%s)" % (tag, rec["refused"])); summary[tag] = {"status": "refused", "why": rec["refused"]}
        return False
    rec["ka"], fixes = fix_repeated_site_obs(rec)
    if fixes:
        R.say("  %s: observables rewritten (repeated sites; TRuML over-counts with 3+ copies): %s" % (tag, "; ".join(fixes)))
    if T is None:                                         # pilot: ours for a short time, size T to check_events
        _, _, _, ev = KB.ours_sample(rec["xml"], 64, 1.0)
        T = a.check_events / max(float(ev.mean()), 1e-9)
    names, o0, o, ev = KB.ours_sample(rec["xml"], a.walkers, T)
    side = os.path.join(WORK, "null_obs.ka"); open(side, "w").write(NULL_OBS)
    seeds = [3001 + 7 * q for q in range(a.runs)]
    with ThreadPoolExecutor(KB.threads()) as ex:
        ks = list(ex.map(lambda s: KB.kasim(rec["ka"], T, s, reads=(T,), extra=["-i", side], timeout=a.timeout), seeds))
        ns = list(ex.map(nfsim_one, [(rec["xml"], T, 5001 + 7 * q) for q in range(a.runs)]))
    kg = [k for k in ks if k["ok"] and KB.row_at(k, T) is not None]
    ng = [n for n in ns if n and abs(n["t"] - T) <= 1e-6 * max(1, T)]
    if len(kg) < a.runs // 2 or len(ng) < a.runs // 2:
        why = next((k["why"] for k in ks if not k["ok"]), "NFsim runs %d of %d" % (len(ng), a.runs))
        R.say("%s: runs failed (KaSim %d, NFsim %d of %d): %s" % (tag, len(kg), len(ng), a.runs, why))
        summary[tag] = {"status": "runs failed", "why": why}; return False
    ke = [KB.row_at(k, T)["__kb_events"] for k in kg]
    kn = [KB.row_at(k, T).get("__kb_null", float("nan")) for k in kg]
    ne = [n["events"] for n in ng if n["events"] is not None]
    nn = [n["null"] for n in ng if n["null"] is not None]
    R.section(tag, "T %.4g: ours %d walkers, KaSim %d runs, NFsim %d runs" % (T, len(o), len(kg), len(ng)))
    R.say("  events per trajectory: ours %.4g (includes rejected molecularity attempts); KaSim [E] %.4g + null [E-] %.4g;"
          " NFsim reactions %.4g + null %.4g" % (float(ev.mean()), np.mean(ke), np.nanmean(kn), np.mean(ne) if ne else float("nan"),
                                                 np.mean(nn) if nn else float("nan")))
    row = {"status": "checked", "obs_fixes": fixes, "T": T, "ours_events": float(ev.mean()), "kasim_E": float(np.mean(ke)),
           "kasim_null": float(np.nanmean(kn)), "nfsim_events": float(np.mean(ne)) if ne else None,
           "nfsim_null": float(np.mean(nn)) if nn else None, "z": {}, "observables": 0, "missing": []}
    for j, nm in enumerate(names):
        if nm not in KB.row_at(kg[0], T) or nm not in ng[0]["obs"]:
            row["missing"].append(nm); continue
        A = np.rint(o[:, j]).astype(np.int64)
        K = np.array([int(round(KB.row_at(k, T)[nm])) for k in kg], dtype=np.int64)
        N = np.array([int(round(n["obs"][nm])) for n in ng], dtype=np.int64)
        if A.min() == A.max() == K.min() == K.max() == N.min() == N.max():
            continue
        row["observables"] += 1
        for lab, x, y in (("ours-KaSim", A, K), ("ours-NFsim", A, N), ("KaSim-NFsim", K, N)):
            R.counts("%s %s %s" % (tag, nm, lab), x, y)
            z = zmax(x, y)
            if abs(z) > abs(row["z"].get(lab, (0, ""))[0]):
                row["z"][lab] = (z, nm)
    if row["missing"]:
        R.say("  observables not on every side (renamed or dropped by the translation): %s" % ", ".join(row["missing"]))
    R.say("  largest |z| of means: " + "; ".join("%s %.2f (%s)" % (k, abs(v[0]), v[1]) for k, v in row["z"].items()))
    if control:
        jj = int(np.argmax(np.abs(o.mean(0) - o0.mean(0)) / (o.std(0) + 1e-9)))
        z6 = abs(o[:, jj].mean() - o0[:, jj].mean()) / (o[:, jj].std() / math.sqrt(len(o)) + 1e-12)
        if z6 >= 6:
            with ThreadPoolExecutor(KB.threads()) as ex:
                kc = list(ex.map(lambda s: KB.kasim(rec["ka"], 2 * T, s, reads=(2 * T,), timeout=a.timeout), seeds))
            bc = [int(round(KB.row_at(k, 2 * T)[names[jj]])) for k in kc if k["ok"] and KB.row_at(k, 2 * T) is not None]
            R.control("%s %s, KaSim at 2T (every rate x 2)" % (tag, names[jj]), np.rint(o[:, jj]).astype(np.int64), np.array(bc, np.int64))
            row["control"] = names[jj]
        else:
            R.say("  (control not placed here: no observable moves between 0 and T at z >= 6)")
    summary[tag] = row
    return "control" in row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check",))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--walkers", type=int, default=4096)
    ap.add_argument("--runs", type=int, default=256)
    ap.add_argument("--check-events", type=float, default=1e5)
    ap.add_argument("--timeout", type=float, default=7200)
    ap.add_argument("--gel-S", type=int, default=10, help="ft_tlbr size above the gel point")
    a = ap.parse_args()
    if a.smoke:
        a.walkers, a.runs, a.check_events = 256, 32, 2e3
    suf = "_smoke" if a.smoke else ""
    out = os.path.join(HERE, "results_kasim_h2h_check%s.txt" % suf)
    LT = KB.lt()
    R = LT.Report("kasim_h2h check", out=out, rule="holm", alpha=1e-3)
    R.say("%s | lawtest %s | KaSim sha256 %s | NFsim %s sha256 %s | package %s %s | kappa_bench.py md5 %s, ka_translate.py md5 %s (%s)%s"
          % (VERSION, getattr(LT, "VERSION", "?"), KB.sha12(KB.KASIM), NFSIM, KB.sha12(NFSIM), KB.REPO, KB.git_hash(KB.REPO),
             md5(os.path.join(KB_DIR, "kappa_bench.py")), md5(os.path.join(KB_DIR, "ka_translate.py")), KT.VERSION,
             " SMOKE (numbers meaningless)" if a.smoke else ""))
    R.say("ours %d CPU walkers; KaSim and NFsim %d runs each; T_chk ~ %.0e events per trajectory; Holm alpha 1e-3 over every"
          " observable x pair; gate 2: largest |z| of means per pair < 4" % (a.walkers, a.runs, a.check_events))
    its = items(a)
    if a.smoke:
        its = [x for x in its if x[0] in ("tlbr_sol", "tlbr_gel")]
    summary, placed = {}, False
    for tag, xml, T in its:
        t0 = time.time()
        try:
            placed = one(R, tag, xml, T, a, not placed, summary) or placed
        except Exception:
            R.say("%s: error %s" % (tag, traceback.format_exc().strip().splitlines()[-1]))
            summary[tag] = {"status": "error"}
        R.say("  %s: %s (%.0f s)" % (tag, summary.get(tag, {}).get("status"), time.time() - t0))
    zbad = ["%s %s %.2f" % (t, k, abs(v[0])) for t, r in summary.items() for k, v in r.get("z", {}).items() if abs(v[0]) >= 4]
    R.check("planted control placed", placed, "")
    R.check("every model checked", all(r.get("status") == "checked" for r in summary.values()),
            ", ".join("%s %s" % (t, r.get("status")) for t, r in summary.items() if r.get("status") != "checked"))
    R.check("largest |z| of means < 4 on every pair", not zbad, "; ".join(zbad))
    json.dump(summary, open(os.path.splitext(out)[0] + ".json", "w"), indent=1, default=str)
    R.verdict()


if __name__ == "__main__":
    main()
