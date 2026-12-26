"""
bng_referee.py - BioNetGen's own network SSA as the referee where our network-free engine and NFsim disagree.

The speed run on the RTX 5070 Ti (package c5719a9)
read nf_corpus_check FAIL on 16 of 84 corpus models (|z| > 4 between ours and NFsim). Two tools that
disagree need a third. For each model this script:

  1. takes the same integer-seeded copy nf_corpus_check 4 gives both tools (nf_corpus_check.integer_seeds);
  2. writes it as BNGL (BNG-XML -> BNGL: parameters by value, molecule types, seed species, observables, global
     functions, rules with Ele / Function rate laws, TotalRate, DeleteMolecules; refuses local functions, Sat /
     Hill / Arrhenius, include / exclude), lets BNG2.pl generate the network and runs --bng-runs SSA runs to T, each
     from the seed state (resetConcentrations() before every simulate: without it BioNetGen chains the runs);
  3. runs ours (--walkers CPU walkers, validation/nf/ssa_check.ours, as nf_corpus_check) and --nf-runs NFsim runs
     (-cb -bscb, -gml as diagnosed) to the same T;
  4. per observable: z of ours against BioNetGen and of NFsim against BioNetGen (Welch).

MM(kcat, Km) (version 2): BioNetGen's network evaluates MM per reaction, i.e. per pair of species, with S and E the
counts of those two species; a network-free engine has only the pattern sums (ours: ezgillespz/nf/fn_kernel.py, the
same formula on the sums; NFsim alike). Where a reactant pattern matches more than one species the two are different
models, so the referee writes the network-free reading: observables S_tot, E_tot (Molecules, one per reactant pattern;
single-molecule patterns only) and a global function f = kcat Sf / ((Km + Sf) S_tot), 2 Sf = (S_tot - Km - E_tot) +
sqrt((S_tot - Km - E_tot)^2 + 4 Km S_tot), as the rule's Function rate law: BioNetGen then sums f [s1][s2] over the
species pairs, = kcat E_tot Sf / (Km + Sf), the network-free propensity.

A model's row says which tool BioNetGen agrees with. nf_corpus_check 4 reads the json (--referee): a FAIL whose row has
ours within |z| <= 4 of BioNetGen and NFsim beyond it is listed as "NFsim differs". Needs perl and BioNetGen's
BNG2.pl (pip install bionetgen ships it), the rbe engine, NFsim. The network must be finite and small enough to
generate (--max-species).

Run:  python bng_referee.py --check results_nf_corpus_check.json [--only a,b] [--walkers 256] [--bng-runs 48]
          [--nf-runs 24] [--bng BNG2.pl] [--nfsim NFsim] [--out results_bng_referee.txt]
"""
import argparse, glob, json, math, os, platform, subprocess, sys, time, traceback, warnings
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nf_corpus_check as nc                                    # noqa: E402

NS = {"s": "http://www.sbml.org/sbml/level3"}
VERSION = "bng_referee 2 (20 Oct 2026): MM rate laws as the network-free engines read them (a global function of the pattern sums)"


def _q(e, p):
    return e.findall(p, NS)


def _pattern(p):
    bonds = {}
    for k, b in enumerate(_q(p, ".//s:Bond"), 1):
        bonds.setdefault(b.get("site1"), []).append(str(k)); bonds.setdefault(b.get("site2"), []).append(str(k))
    ms = []
    for m in _q(p, "./s:ListOfMolecules/s:Molecule"):
        cs = []
        for c in _q(m, ".//s:Component"):
            s = c.get("name") + (("~" + c.get("state")) if c.get("state") else "")
            nb = c.get("numberOfBonds")
            if c.get("id") in bonds:
                s += "".join("!" + x for x in bonds[c.get("id")])
            elif nb == "+":
                s += "!+"
            elif nb == "?":
                s += "!?"
            elif nb not in (None, "0"):
                raise ValueError("bond count %s without its bond in %s" % (nb, p.get("id")))
            cs.append(s)
        ms.append("%s(%s)" % (m.get("name"), ",".join(cs)))
    return ".".join(ms)


def to_bngl(xml, t_end, runs, seed0):
    """BNG-XML (BioNetGen 2.9's writeXML) -> BNGL that generates the network and runs `runs` SSA runs to t_end."""
    t = ET.parse(xml).getroot()
    L = ["begin model", "begin parameters"]
    L += ["  %s %s" % (p.get("id"), p.get("value")) for p in _q(t, ".//s:ListOfParameters/s:Parameter")]
    L += ["end parameters", "begin molecule types"]
    for m in _q(t, ".//s:ListOfMoleculeTypes/s:MoleculeType"):
        cs = []
        for c in _q(m, ".//s:ComponentType"):
            st = []
            for a in _q(c, ".//s:AllowedState"):
                if a.get("id") not in st:
                    st.append(a.get("id"))
            cs.append(c.get("id") + "".join("~" + x for x in st))
        L.append("  %s(%s)" % (m.get("id"), ",".join(cs)))
    L += ["end molecule types", "begin seed species"]
    L += ["  %s%s %s" % ("$" if s.get("Fixed") == "1" and not s.get("name").startswith("$") else "", s.get("name"), s.get("concentration"))
          for s in _q(t, ".//s:ListOfSpecies/s:Species")]
    L += ["end seed species", "begin observables"]
    L += ["  %s %s %s" % (o.get("type"), o.get("name"), ",".join(_pattern(p) for p in _q(o, ".//s:Pattern")))
          for o in _q(t, ".//s:ListOfObservables/s:Observable")]
    mm = {}                                  # rule id -> its global function (version 2: MM on the pattern sums)
    for r in _q(t, ".//s:ListOfReactionRules/s:ReactionRule"):
        rl = r.find(".//s:RateLaw", NS)
        if rl.get("type") != "MM":
            continue
        rp = _q(r, ".//s:ReactantPattern")
        kk = [c.get("value") for c in _q(rl, ".//s:RateConstant")]
        if len(rp) != 2 or len(kk) != 2 or any(len(_q(p, "./s:ListOfMolecules/s:Molecule")) != 1 for p in rp):
            raise ValueError("rate law MM on %s: needs two single-molecule reactant patterns" % r.get("id"))
        p1, p2 = _pattern(rp[0]), _pattern(rp[1])
        if p1 == p2:
            raise ValueError("rate law MM on %s: identical reactant patterns" % r.get("id"))
        sid, eid, fid = "mmS_%s" % r.get("id"), "mmE_%s" % r.get("id"), "mmF_%s" % r.get("id")
        L += ["  Molecules %s %s" % (sid, p1), "  Molecules %s %s" % (eid, p2)]
        d = "(%s-(%s)-%s)" % (sid, kk[1], eid)
        sf = "(0.5*(%s+sqrt(%s*%s+4*(%s)*%s)))" % (d, d, d, kk[1], sid)
        mm[r.get("id")] = (fid, "if(%s>0,(%s)*%s/(((%s)+%s)*%s),0)" % (sid, kk[0], sf, kk[1], sf, sid))
    L.append("end observables")
    fs = _q(t, ".//s:ListOfFunctions/s:Function")
    if fs or mm:
        L.append("begin functions")
        for f in fs:
            if _q(f, ".//s:Argument"):
                raise ValueError("local function %s" % f.get("id"))
            L.append("  %s() = %s" % (f.get("id"), " ".join(f.find("s:Expression", NS).text.split())))
        L += ["  %s() = %s" % v for v in mm.values()]
        L.append("end functions")
    L.append("begin reaction rules")
    for r in _q(t, ".//s:ListOfReactionRules/s:ReactionRule"):
        R = [_pattern(p) for p in _q(r, ".//s:ReactantPattern")] or ["0"]
        P = [_pattern(p) for p in _q(r, ".//s:ProductPattern")] or ["0"]
        rl = r.find(".//s:RateLaw", NS)
        if rl.get("type") == "Ele":
            k = "*".join(c.get("value") for c in _q(rl, ".//s:RateConstant"))
        elif rl.get("type") == "Function":
            k = rl.get("name")
        elif rl.get("type") == "MM":
            k = mm[r.get("id")][0]
        else:
            raise ValueError("rate law %s" % rl.get("type"))
        if rl.get("totalrate") == "1":
            k += " TotalRate"
        if _q(r, ".//s:ListOfExcludeReactants") or _q(r, ".//s:ListOfIncludeReactants") or \
                _q(r, ".//s:ListOfExcludeProducts") or _q(r, ".//s:ListOfIncludeProducts"):
            raise ValueError("include / exclude patterns")
        dm = " DeleteMolecules" if any(d.get("DeleteMolecules") == "1" for d in _q(r, ".//s:Delete")) else ""
        L.append("  %s: %s -> %s %s%s" % (r.get("name"), " + ".join(R), " + ".join(P), k, dm))
    L += ["end reaction rules", "end model", "generate_network({overwrite=>1})"]
    for i in range(runs):                    # every run from the seed state: BioNetGen otherwise continues the last one
        L.append("resetConcentrations()")
        L.append('simulate({method=>"ssa",t_end=>%r,n_steps=>1,seed=>%d,suffix=>"r%d",print_functions=>0})' % (float(t_end), seed0 + 7 * i, i))
    return "\n".join(L) + "\n"


def welch(a, b):
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return (a.mean() - b.mean()) / se if se > 0 else float("nan")


def referee(tag, row, xml0, work, args, bng, exe):
    import numpy as np
    T = row["check_T"]
    d = os.path.join(work, tag)
    xml, n_round = nc.integer_seeds(xml0, d)
    res = {"tag": tag, "T": T, "seeds_rounded": n_round, "check_zmax": row.get("zmax")}
    try:
        open(os.path.join(d, "m.bngl"), "w").write(to_bngl(xml, T, args.bng_runs, 5001))
    except ValueError as e:
        res["bng"] = "not converted: %s" % e
        return res
    t0 = time.time()
    p = subprocess.run(["perl", bng, "m.bngl"], cwd=d, capture_output=True, text=True, timeout=args.bng_limit)
    if p.returncode or not os.path.exists(os.path.join(d, "m.net")):
        res["bng"] = "BioNetGen failed: " + ((p.stdout + p.stderr).strip().splitlines() or ["?"])[-1][:200]
        return res
    nsp = len(open(os.path.join(d, "m.net")).read().split("begin species")[1].split("end species")[0].strip().splitlines())
    g = [open(f).read().splitlines() for f in sorted(glob.glob(os.path.join(d, "m_r*.gdat")))]
    bn = g[0][0].lstrip("#").split()[1:]
    B = np.array([[float(x) for x in gg[-1].split()[1:]] for gg in g])
    res["bng"] = "network %d species, %d runs, %.0f s" % (nsp, len(g), time.time() - t0)
    names, o, ev = nc.ours(xml, args.walkers, T, False)
    res["ev_ours"] = float(ev.mean())
    gml = int(row["status"].split("needs -gml ")[1].split(":")[0]) if "needs -gml" in row["status"] else None
    runs = [nc.nfsim(exe, xml, T, 3001 + 7 * k, ["-cb", "-bscb"], gml, timeout=args.nf_limit) for k in range(args.nf_runs)]
    good = [x for x in runs if x["ok"]]
    F, nn = None, []
    if good:
        nn = good[0]["names"]; F = np.array([x["rows"][-1][1:] for x in good]); res["ev_nf"] = float(np.mean([x["events"] for x in good]))
    res["nf_runs"] = len(good)
    obs = []
    for j, nm in enumerate(names):
        if nm not in bn:
            continue
        a, b = o[:, j], B[:, bn.index(nm)]
        f = F[:, nn.index(nm)] if F is not None and nm in nn else None
        obs.append({"name": nm, "ours": float(a.mean()), "bng": float(b.mean()), "nfsim": None if f is None else float(f.mean()),
                    "z_ours": welch(a, b), "z_nf": None if f is None else welch(f, b)})
    res["obs"] = obs
    zo = [abs(x["z_ours"]) for x in obs if x["z_ours"] == x["z_ours"]]
    zf = [abs(x["z_nf"]) for x in obs if x["z_nf"] is not None and x["z_nf"] == x["z_nf"]]
    res["ours_vs_bng_zmax"] = max(zo) if zo else None
    res["nf_vs_bng_zmax"] = max(zf) if zf else None
    res["verdict"] = ("ours agrees (NFsim not run)" if zo and max(zo) <= 4 and not args.nf_runs else
                      "ours agrees, NFsim differs" if zo and max(zo) <= 4 and zf and max(zf) > 4 else
                      "both agree" if zo and max(zo) <= 4 and (not zf or max(zf) <= 4) else
                      "ours differs" if zo else "nothing compared")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", required=True, help="nf_corpus_check's json (which models, their check T and NFsim -gml)")
    ap.add_argument("--only", default="", help="models (default: those whose check is FAIL)")
    ap.add_argument("--walkers", type=int, default=256)
    ap.add_argument("--bng-runs", type=int, default=48)
    ap.add_argument("--nf-runs", type=int, default=24, help="0: BioNetGen against ours only (the large models)")
    ap.add_argument("--bng", default=None, help="BNG2.pl (default: the one pip's bionetgen ships)")
    ap.add_argument("--nfsim", default=None)
    ap.add_argument("--bng-limit", type=float, default=3600)
    ap.add_argument("--nf-limit", type=float, default=1800)
    ap.add_argument("--work", default=os.path.join(HERE, "_referee"))
    ap.add_argument("--out", default=os.path.join(HERE, "results_bng_referee.txt"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    import numpy as np                                                  # noqa: F401
    sys.path.insert(0, os.path.join(nc.repo(), "validation", "nf"))
    from _nfpaths import corpus
    import bionetgen
    plat = {"win32": "bng-win", "darwin": "bng-mac"}.get(sys.platform, "bng-linux")
    bng = args.bng or os.path.join(os.path.dirname(bionetgen.__file__), plat, "BNG2.pl")
    exe = args.nfsim or os.path.join(os.path.dirname(bng), "bin", "NFsim" + (".exe" if sys.platform == "win32" else ""))
    rows = {r["tag"]: r for r in json.load(open(args.check))}
    tags = args.only.split(",") if args.only else [t for t, r in rows.items() if r.get("check") == "FAIL"]
    f = open(args.out, "w", encoding="utf-8")

    def say(s=""):
        print(s, flush=True); f.write(s + "\n"); f.flush()
    say("# %s | machine %s | package %s | NFsim %s | BioNetGen %s | check file %s" % (VERSION, platform.node(), nc.repo(), exe, bng, args.check))
    say("BioNetGen network SSA (%d runs, each from the seed state) vs ours (%d CPU walkers) and NFsim (%d runs, -cb -bscb); "
        "every tool from the same integer-seeded copy; |z| > 4 = differs" % (args.bng_runs, args.walkers, args.nf_runs))
    out = []
    for tag in tags:
        t0 = time.time()
        try:
            xml0 = sorted(glob.glob(os.path.join(corpus(), tag, "*.xml")))[0]
            r = referee(tag, rows[tag], xml0, args.work, args, bng, exe)
        except Exception:
            r = {"tag": tag, "error": traceback.format_exc().strip().splitlines()[-1]}
        out.append(r)
        json.dump(out, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1, default=float)
        if "obs" not in r:
            say("%-42s %5.0f s  %s" % (tag, time.time() - t0, r.get("bng") or r.get("error")))
            continue
        say("%-42s %5.0f s  %s | ours vs BioNetGen max |z| %.2f | NFsim vs BioNetGen max |z| %s | %s (T %.3g; %d seed amounts rounded)"
            % (tag, time.time() - t0, r["bng"], r["ours_vs_bng_zmax"], "%.2f" % r["nf_vs_bng_zmax"] if r["nf_vs_bng_zmax"] is not None else "-",
               r["verdict"], r["T"], r["seeds_rounded"]))
        for x in sorted(r["obs"], key=lambda x: -abs(x["z_ours"]) if x["z_ours"] == x["z_ours"] else 0)[:6]:
            say("    %-28s BioNetGen %-11.5g ours %-11.5g (z %+6.2f)  NFsim %s" % (x["name"], x["bng"], x["ours"], x["z_ours"],
                "-" if x["nfsim"] is None else "%-11.5g (z %+6.2f)" % (x["nfsim"], x["z_nf"])))
    done = [r for r in out if "verdict" in r]
    say("\n%d models refereed: %s" % (len(done), ", ".join("%d %s" % (sum(1 for r in done if r["verdict"] == v), v)
                                                           for v in ("ours agrees, NFsim differs", "both agree", "ours agrees (NFsim not run)", "ours differs", "nothing compared"))))
    bad = [r["tag"] for r in done if r["verdict"] == "ours differs"]
    say("VERDICT: %s" % ("FAIL (ours differs from BioNetGen: %s)" % ", ".join(bad) if bad else "PASS" if done else "INCOMPLETE"))


if __name__ == "__main__":
    main()
