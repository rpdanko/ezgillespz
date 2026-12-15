"""
egfr_nfsim_slowdown.py 1 (5 Dec 2026; a check asked for by J. R. Faeder)

QUESTION. NFsim 1.14.3's time per event on the EGFR model of Gupta & Mendes 2018 (ezgillespz models/nfsim/egfr_x*.xml,
the egfr rows of benchmarks/tools_bench.py) rises from 1.25 us at x0.01 (18,120 molecules) to 9.67 us at x1 (1,812,000)
(ezgillespz results/archive_rtx5060/results_tools.txt), although EGFR forms no large aggregates. At x1 the rise builds up
over simulated time (2.88 us from the initial state, 9.67 us in the window after evolving); species present per
trajectory go from <= 15 to <= 290; each x1 process takes about 2.2 GB. Which explains the rise:
  H-mem  memory footprint / locality (1.8 M molecule objects far beyond the 32 MB L3 of this Ryzen 7 9700X), or
  H-var  more pattern matching per event as the state's variety grows (rules and the 15 Molecules observables NFsim
         updates every event), or both?

NOTE ON THE MODELS (read before the arms). tools_bench scales only the six initial amounts (egf_tot ... Grb2_Sos_tot);
the bimolecular rate constants (per molecule pair) are the same at every factor. So x1 is NOT x0.01 in a 100x volume:
binding is 100x faster relative to unbinding/phosphorylation, the state fills with more complexes and more kinds of
them, and tools_bench's window (events 1e6..2.1e6 per trajectory) falls at simulated time ~1.5e4 at x0.01 but ~5 at x1.
That is why variety grows with the factor, and it gives the clean discriminator of arm C.

NFsim: the BioNetGen 0.8.7 bng-win NFsim.exe in gpu\.venv (1.14.3; the same file tools_bench finds), default flags
(as tools_bench: -gml 2*molecules+1000, no -cb), with -cb -bscb as a side arm. One NFsim process at a time; the queue
job is --idle (otherwise idle desktop). NFsim prints, at each output sample, its CPU time (clock(), wall on Windows,
1 ms) and the events since the last sample, so one run gives the whole time profile. Peak RSS = PeakWorkingSetSize of
the process (Windows). Species present = NFsim -ss at the run's end (distinct species strings; molecules per complex
from the same file). Rule mix = NFsim -v 'fired=' counts.

WINDOW (per model variant, fixed by a pilot, seed 101): t_pre = first output sample with >= 1.0e6 cumulative events,
t_end = first with >= 2.1e6 (tools_bench: 200 + 200 segments of ~5000 events). Runs then go 0 -> t_end on a grid of
200 samples (t_pre snapped up onto the grid). U = microseconds per event over [t_pre, t_end], pooled over seeds
(sum CPU / sum events). Seeds 101 and 202 everywhere (2 per point), except C-cb (1 seed).

ARMS
  A   sweep: factors 0.01, 0.03, 0.1, 0.3, 1 (amounts = round(f x x1's amounts); f=0.01 must equal egfr_x0.01.xml).
      Per seed: profile run 0 -> t_end with -ss (species at t_end), checkpoint runs to t_pre/10 and t_pre with -ss.
  A-cb  the same at 0.01 and 1 with -cb -bscb (profile runs only).
  B   observables stripped: 0.01 and 1 with all 15 observables removed (ListOfObservables emptied; if NFsim refuses
      that, a single Molecules observable Sos() is left - the header line 'B observables:' says which ran).
  C   footprint without variety (H-mem discriminator): x1's amounts with every rule that has TWO reactant patterns given
      its rate constant / 100 (new parameters <k>_vs; rules with one pattern unchanged) = x0.01 in a 100x volume: the
      same concentrations and the same dynamics in time as x0.01, 100x the molecules (the x1 footprint and working
      set). Window: x0.01's t_pre to t_pre + (t_end - t_pre)/100 (the same concentration state, ~1.1e6 events), so the
      run is ~1e8 events. Validity (fixed): at its end the effective number of species exp(H) (H = Shannon entropy
      of complexes over species, from -ss) and the mean molecules per complex are each within 25% of x0.01's. NOT the
      count of species present: at the same concentrations 100x the molecules shows more rare species (the smoke: 35 vs
      12), so 'present' grows with size alone - it is reported as part of what size does, not as a validity test. Limit: without -cb, binding inside one complex keeps the per-pair constant, so it
      is 100x slower relative to x0.01 (closed rings); the variety check catches a large effect; C-cb (-cb -bscb, 1 seed,
      against A-cb x0.01) is the exact volume scaling.
  C-pad  x0.01 + 1,793,880 inert Pad() molecules (a molecule type no rule or observable names) = x1's molecule count.
      Limit: NFsim keeps each molecule type in its own list, allocated in species order (Pad last), and never touches
      them during events: this grows the heap, not the working set. It tests 'a big process is slow per se', not
      cache misses on the molecules events touch (arm C tests that). Pad molecules have no components, so the heap
      grows less than at x1 (the RSS column says how much).
  Hardware counters: left out. AMD uProf is not installed on this desktop (checked 5 Dec 2026), and nothing else gives
      cache-miss counts here without a driver install.

DECISION RULES (fixed before the run; R = U_A(1) / U_A(0.01); shares are of ln R)
  s_mem = ln(U_C / U_A(0.01)) / ln R        the part of the rise that the x1 size alone gives, at x0.01's variety
  s_var = 1 - s_mem                         the part that x1's state composition gives (variety, complex sizes, mix)
  s_obs = ln(R / R_B) / ln R, R_B = U_B(1) / U_B(0.01)   the part that goes through observable updates
  s_pad = ln(U_pad / U_A(0.01)) / ln R      the part an untouched heap of x1's molecule count gives
  rise1 = U_A(1) over [t_pre, t_end] / U_A(1) over the first 1e5 events (fixed footprint, state evolving): corroboration
  VERDICT: JUDGE if R is outside 3..20 (the effect is not reproduced), if arm C fails its validity check, if s_mem is
           outside [-0.25, 1.25], or if two seeds' U differ by more than 15% on any of A(0.01), A(1), B, C; otherwise
           H-MEM if s_mem >= 0.75, H-VAR if s_mem <= 0.25, BOTH in between (shares printed).
  Sub-lines (always printed): OBS  observable updates carry >= half the rise if s_obs >= 0.5; a minor part if
           0.1 <= s_obs < 0.5; none if s_obs < 0.1.   PAD  an untouched heap matters if s_pad >= 0.25, else not.
           C-cb  s_mem_cb = ln(U_Ccb / U_Acb(0.01)) / ln(U_Acb(1)/U_Acb(0.01)); reported, not in the verdict.

  python egfr_nfsim_slowdown.py [--smoke]
  -> results_egfr_nfsim_slowdown[_smoke].txt / .json  (work files in _egfr_slowdown\)
  --smoke: event targets 2e4 / 4.4e4 (C ~2e6 events), factors 0.01, 0.1, 1, one seed; seconds; its VERDICT is not a result.
"""
import argparse, json, math, os, re, shutil, subprocess, sys, time, platform

VERSION = "egfr_nfsim_slowdown 1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
NFSIM = os.path.join(ROOT, "gpu", ".venv", "Lib", "site-packages", "bionetgen", "bng-win", "bin", "NFsim.exe")
MODELS = os.path.join(ROOT, "ezgillespz", "models", "nfsim")
WORK = os.path.join(HERE, "_egfr_slowdown")
AMOUNTS = ["egf_tot", "egfr_tot", "Grb2_tot", "Shc_tot", "Sos_tot", "Grb2_Sos_tot"]
PAD_N = 1812000 - 18120
SEEDS = [101, 202]
_SIMLINE = re.compile(r"Sim time:\s*([0-9.eE+-]+)\s+CPU time \(total\):\s*([0-9.eE+-]+)s\s+events \(step\):\s*(\d+)")
_DONE = re.compile(r"You just simulated\s+(\d+)\s+reactions in\s+([0-9.eE+-]+)s")
_FIRED = re.compile(r"^(\S+)\s+\(id=(\d+), baseRate=[^,]*,\s*a=[^,]*, fired=(\d+) times")


# ----------------------------------------------------------------------------------------------- model variants
def base_xml():
    return open(os.path.join(MODELS, "egfr_x1.xml"), encoding="utf-8").read()


def set_param(xml, pid, val):
    pat = re.compile(r'(<Parameter id="%s" type="Constant" value=")[^"]*(" expr=")[^"]*(")' % re.escape(pid))
    xml, n = pat.subn(lambda m: m.group(1) + repr(val) + m.group(2) + repr(val) + m.group(3), xml)
    assert n == 1, pid
    return xml


def param_value(xml, pid):
    return float(re.search(r'<Parameter id="%s" type="Constant" value="([^"]*)"' % re.escape(pid), xml).group(1))


def scaled(f):
    xml = base_xml()
    for p in AMOUNTS:
        xml = set_param(xml, p, float(round(param_value(xml, p) * f)))
    return xml


def strip_observables(xml, keep_one=False):
    a, b = xml.index("<ListOfObservables>") + len("<ListOfObservables>"), xml.index("</ListOfObservables>")
    one = ('\n      <Observable id="O1" name="Sos_total" type="Molecules"><ListOfPatterns><Pattern id="O1_P1"><ListOfMolecules>'
           '<Molecule id="O1_P1_M1" name="Sos"></Molecule></ListOfMolecules></Pattern></ListOfPatterns></Observable>\n    ')
    return xml[:a] + (one if keep_one else "\n    ") + xml[b:]


def volume_scaled(xml, by=100.0):
    """Every rule with two reactant patterns: rate constant k -> k_vs = k / by. Returns (xml, [rule names])."""
    new_params, changed = {}, []

    def fix(m):
        rule = m.group(0)
        if rule.count("<ReactantPattern ") != 2:
            return rule
        k = re.search(r'<RateConstant value="([^"]+)"/>', rule).group(1)
        new_params[k] = param_value(xml, k) / by
        changed.append(re.search(r'name="([^"]+)"', rule).group(1))
        return rule.replace('<RateConstant value="%s"/>' % k, '<RateConstant value="%s_vs"/>' % k)
    out = re.sub(r"<ReactionRule .*?</ReactionRule>", fix, xml, flags=re.S)
    add = "".join('      <Parameter id="%s_vs" type="Constant" value="%r" expr="%r"/>\n' % (k, v, v) for k, v in sorted(new_params.items()))
    out = out.replace("    </ListOfParameters>", add + "    </ListOfParameters>", 1)
    return out, changed


def padded(xml, n):
    xml = xml.replace("    </ListOfParameters>", '      <Parameter id="pad_tot" type="Constant" value="%r" expr="%r"/>\n    </ListOfParameters>'
                      % (float(n), float(n)), 1)
    xml = xml.replace("    </ListOfMoleculeTypes>", '      <MoleculeType id="Pad">\n        <ListOfComponentTypes>\n        </ListOfComponentTypes>\n'
                      '      </MoleculeType>\n    </ListOfMoleculeTypes>', 1)
    xml = xml.replace("    </ListOfSpecies>", '      <Species id="SPad"  concentration="pad_tot" name="Pad()">\n        <ListOfMolecules>\n'
                      '          <Molecule id="SPad_M1" name="Pad">\n            <ListOfComponents>\n            </ListOfComponents>\n'
                      '          </Molecule>\n        </ListOfMolecules>\n      </Species>\n    </ListOfSpecies>', 1)
    return xml


def molecules(xml):
    n = sum(param_value(xml, p) for p in AMOUNTS) + param_value(xml, "Grb2_Sos_tot")      # Grb2.Sos counts 2 molecules
    return int(n + (param_value(xml, "pad_tot") if 'id="pad_tot"' in xml else 0))


# ----------------------------------------------------------------------------------------------- running NFsim
def peak_rss(popen):
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
            "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    ok = ctypes.windll.kernel32.K32GetProcessMemoryInfo(wintypes.HANDLE(int(popen._handle)), ctypes.byref(c), c.cb)
    return int(c.PeakWorkingSetSize) if ok else None


def nfsim(xml_path, t_end, n_samples, seed, mols, tag, cb=False, ss=True):
    """One NFsim run 0 -> t_end. Returns profile [(t, cpu_s, cum_events)], totals, fired counts, -ss summary, peak RSS."""
    d = os.path.join(WORK, "runs"); os.makedirs(d, exist_ok=True)
    ssf = os.path.join(d, tag + ".species")
    cmd = [NFSIM, "-xml", xml_path, "-o", os.path.join(d, tag + ".gdat"), "-sim", repr(float(t_end)), "-oSteps", str(int(n_samples)),
           "-seed", str(seed), "-gml", str(2 * mols + 1000), "-v"] + (["-cb", "-bscb"] if cb else []) + (["-ss", ssf] if ss else [])
    if os.path.exists(ssf):
        os.remove(ssf)
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=d)
    out, _ = p.communicate()
    wall = time.perf_counter() - t0
    rss = peak_rss(p)
    m = _DONE.search(out)
    if p.returncode != 0 or m is None:
        raise RuntimeError("NFsim %s failed (rc %s): %s" % (tag, p.returncode, " ".join(out.split())[-400:]))
    prof, cum = [], 0
    for t, c, e in _SIMLINE.findall(out):
        cum += int(e); prof.append((float(t), float(c), cum))
    fired = {}
    for line in out.splitlines():
        f = _FIRED.match(line.strip())
        if f:
            fired[f.group(1)] = int(f.group(3))
    return {"tag": tag, "cmd": " ".join(os.path.basename(c) if i == 0 else c for i, c in enumerate(cmd)), "events": int(m.group(1)),
            "cpu": float(m.group(2)), "wall": wall, "rss": rss, "profile": prof, "fired": fired,
            "species": read_species(ssf) if ss else None}


def read_species(path):
    """Distinct species (excluding Pad), complexes, molecules per complex, from NFsim -ss."""
    if not os.path.exists(path):
        return None
    n_sp = cx = mol = 0; counts = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        s, c = line.rsplit(None, 1)
        if s.startswith("Pad("):
            continue
        c = int(float(c)); n_sp += 1; cx += c; mol += c * (s.count(".") + 1); counts.append(c)
    h = -sum(c / cx * math.log(c / cx) for c in counts if c) if cx else 0.0
    return {"present": n_sp, "complexes": cx, "mol_per_complex": (mol / cx if cx else float("nan")), "eff_species": math.exp(h)}


def window(prof, t_lo, t_hi):
    """(cpu s, events) between the samples nearest t_lo and t_hi (telescoped from NFsim's cumulative CPU)."""
    def at(t):
        return min(prof, key=lambda r: abs(r[0] - t))
    a, b = at(t_lo), at(t_hi)
    return b[1] - a[1], b[2] - a[2], a[0], b[0]


def early(prof, n_ev):
    for r in prof:
        if r[2] >= n_ev:
            return r[1], r[2]
    return prof[-1][1], prof[-1][2]


def pilot(xml_path, mols, t_guess, ev_pre, ev_end, cb=False, say=print):
    """Find t_end (first sample with >= ev_end events) and t_pre, seed 101."""
    t = t_guess
    for it in range(12):
        r = nfsim(xml_path, t, 400, SEEDS[0], mols, "pilot_" + os.path.basename(xml_path)[:-4], cb=cb, ss=False)
        tot = r["profile"][-1][2]
        say("    pilot %s: t %.5g -> %d events (%.1f s)" % (os.path.basename(xml_path), t, tot, r["wall"]))
        if tot >= ev_end:
            t_end = next(x[0] for x in r["profile"] if x[2] >= ev_end)
            t_pre = next(x[0] for x in r["profile"] if x[2] >= ev_pre)
            return t_pre, t_end
        t *= min(10.0, 1.3 * ev_end / max(tot, 1))
    raise RuntimeError("pilot did not reach %d events" % ev_end)


def grid(t_pre, t_end, n=200):
    dt = t_end / n
    return dt * math.ceil(t_pre / dt - 1e-9), t_end, n


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sm = args.smoke
    EV_PRE, EV_END = (2e4, 4.4e4) if sm else (1.0e6, 2.1e6)
    factors = [0.01, 0.1, 1.0] if sm else [0.01, 0.03, 0.1, 0.3, 1.0]
    seeds = SEEDS[:1] if sm else SEEDS
    stem = os.path.join(HERE, "results_egfr_nfsim_slowdown" + ("_smoke" if sm else ""))
    os.makedirs(WORK, exist_ok=True)
    fh = open(stem + ".txt", "w", encoding="utf-8")

    def say(s=""):
        print(s, flush=True); fh.write(s + "\n"); fh.flush()
    import hashlib
    sha = hashlib.sha256(open(NFSIM, "rb").read()).hexdigest()[:16]
    say("# %s  %s | machine %s, %s | NFsim %s (sha256 %s..., BioNetGen 0.8.7 bng-win; 1.14.3)" % (
        VERSION, time.strftime("%Y-%m-%d %H:%M"), platform.node(), platform.processor() or platform.machine(), NFSIM, sha))
    say("# question: why NFsim's us/event on EGFR rises 1.25 -> 9.67 us from x0.01 to x1 (the manuscript's review); pre-registered in this script's docstring")
    say("# window: events %.3g..%.3g per trajectory (pilot seed 101); seeds %s; one NFsim process at a time; hardware counters: none (no AMD uProf)%s"
        % (EV_PRE, EV_END, seeds, "  [SMOKE: not a result]" if sm else ""))

    # ---- models
    md = os.path.join(WORK, "models"); os.makedirs(md, exist_ok=True)
    def write(name, xml):
        p = os.path.join(md, name + ".xml"); open(p, "w", encoding="utf-8").write(xml); return p
    x001 = scaled(0.01)
    orig = open(os.path.join(MODELS, "egfr_x0.01.xml"), encoding="utf-8").read()
    for p in AMOUNTS:
        assert param_value(x001, p) == param_value(orig, p), p
    var = {}
    for f in factors:
        var["A%g" % f] = (write("egfr_A_x%g" % f, scaled(f)), f)
    vs_xml, vs_rules = volume_scaled(scaled(1.0))
    var["C"] = (write("egfr_C_x1_vol100", vs_xml), 1.0)
    var["Cpad"] = (write("egfr_Cpad_x0.01", padded(scaled(0.01), PAD_N if not sm else PAD_N)), 0.01)
    say("# C: %d two-pattern rules got k/100: %s" % (len(vs_rules), " ".join(vs_rules)))
    # B: all observables removed; fall back to one if NFsim refuses
    b_mode = "all 15 removed"
    for f in (0.01, 1.0):
        var["B%g" % f] = (write("egfr_B_x%g" % f, strip_observables(scaled(f))), f)
    try:
        nfsim(var["B0.01"][0], 1.0, 2, 1, molecules(scaled(0.01)), "probe_B", ss=False)
    except RuntimeError as e:
        b_mode = "one left (Sos() Molecules; zero refused: %s)" % str(e)[-120:]
        for f in (0.01, 1.0):
            var["B%g" % f] = (write("egfr_B_x%g" % f, strip_observables(scaled(f), keep_one=True)), f)
    say("# B observables: %s" % b_mode)

    J = {"version": VERSION, "smoke": sm, "ev_pre": EV_PRE, "ev_end": EV_END, "seeds": seeds, "C_rules": vs_rules, "B_mode": b_mode,
         "nfsim": NFSIM, "nfsim_sha": sha, "runs": {}, "windows": {}}

    # ---- windows from pilots (A factors; B and Cpad and A-cb have their own pilots, as their event rates may differ)
    tw = {}
    say("\n== pilots (seed %d): t_pre / t_end = first sample with >= %.3g / %.3g events" % (SEEDS[0], EV_PRE, EV_END))
    guess = lambda f: math.exp(math.log(29520.0) + (math.log(8.658) - math.log(29520.0)) * (math.log(f) - math.log(0.01)) / (math.log(1.0) - math.log(0.01)))
    plan = [("A%g" % f, False) for f in factors] + [("A%g" % f + "cb", True) for f in (0.01, 1.0)] + [("B0.01", False), ("B1", False), ("Cpad", False)]
    for key, cb in plan:
        base = key[:-2] if key.endswith("cb") else key
        xp, f = var[base]
        mols = molecules(open(xp).read())
        g = guess(f) * (EV_END / 2.1e6) * (3 if sm else 1)
        tw[key] = grid(*pilot(xp, mols, g, EV_PRE, EV_END, cb=cb, say=say))
        say("  %-8s t_pre %.5g  t_end %.5g  (%d samples)" % (key, tw[key][0], tw[key][1], tw[key][2]))
    J["windows"] = {k: list(v) for k, v in tw.items()}

    # ---- runs
    res = {}
    def run(key, xp, t_end, n, seed, cb=False, ss=True, tag=None):
        mols = molecules(open(xp).read())
        r = nfsim(xp, t_end, n, seed, mols, tag or "%s_s%d" % (key, seed), cb=cb, ss=ss)
        res.setdefault(key, []).append(r); J["runs"].setdefault(key, []).append({k: v for k, v in r.items()})
        say("    %-10s seed %d t_end %.5g: %d events, %.2f s CPU, %.2f us/event, peak RSS %s, species %s"
            % (key, seed, t_end, r["events"], r["cpu"], 1e6 * r["cpu"] / max(r["events"], 1),
               "%.0f MB" % (r["rss"] / 2**20) if r["rss"] else "-", r["species"]))
        return r

    say("\n== runs")
    ck = {}
    for f in factors:
        key = "A%g" % f; t_pre, t_end, n = tw[key]; xp = var[key][0]
        for s in seeds:
            run(key, xp, t_end, n, s)
            k_pre = int(round(t_pre / (t_end / n)))
            ck.setdefault(key, []).append((run(key + "@pre", xp, t_pre, k_pre, s), run(key + "@pre10", xp, t_pre / 10, max(1, k_pre // 10), s)))
    for f in (0.01, 1.0):
        key = "A%gcb" % f; t_pre, t_end, n = tw[key]
        for s in seeds:
            run(key, var["A%g" % f][0], t_end, n, s, cb=True, ss=False)
    for key in ("B0.01", "B1", "Cpad"):
        t_pre, t_end, n = tw[key]
        for s in seeds:
            run(key, var[key][0], t_end, n, s, ss=(key == "Cpad"))
    # C: x0.01's time window, 1/100 as long
    t_pre0, t_end0, _ = tw["A0.01"]
    tC = t_pre0 + (t_end0 - t_pre0) / 100.0
    nC = 2000
    for s in seeds:
        run("C", var["C"][0], tC, nC, s)
    t_pre0cb, t_end0cb, _ = tw["A0.01cb"]
    run("Ccb", var["C"][0], t_pre0cb + (t_end0cb - t_pre0cb) / 100.0, nC, seeds[0], cb=True)

    # ---- U per arm
    def U(key, lo, hi, per_seed=False):
        rows = [window(r["profile"], lo, hi) for r in res[key]]
        us = [1e6 * c / e if e else float("nan") for c, e, _, _ in rows]
        pooled = 1e6 * sum(r[0] for r in rows) / max(1, sum(r[1] for r in rows))
        return (pooled, us, rows) if per_seed else pooled
    say("\n== arm A: us per event in the window [t_pre, t_end]; time profile; species; RSS")
    say("  %-6s %10s %10s | %8s %8s %6s | %8s %9s %9s | %10s | %s" % ("factor", "t_pre", "t_end", "U us", "seeds", "rise", "present", "pres@pre", "mol/cx eff", "peak RSS", "profile us/event over 10 equal event slices 0..t_end (seed 1)"))
    UA, spread_bad, pres = {}, [], {}
    for f in factors:
        key = "A%g" % f; t_pre, t_end, n = tw[key]
        u, us, rows = U(key, t_pre, t_end, True); UA[f] = u
        if len(us) > 1 and max(us) / min(us) > 1.15 and f in (0.01, 1.0):
            spread_bad.append(key)
        c1, e1 = early(res[key][0]["profile"], EV_PRE / 10)
        rise = u / (1e6 * c1 / max(e1, 1))
        sp_end = [r["species"] for r in res[key] if r["species"]]
        sp_pre = [c[0]["species"] for c in ck[key] if c[0]["species"]]
        pres[f] = max([s["present"] for s in sp_end + sp_pre] or [0])
        mpc = sum(s["mol_per_complex"] for s in sp_end) / max(1, len(sp_end))
        prof = res[key][0]["profile"]; tot = prof[-1][2]; sl = []
        for i in range(10):
            a = next(x for x in prof if x[2] >= tot * i / 10); b = next(x for x in prof if x[2] >= tot * (i + 1) / 10)
            sl.append("%.2f" % (1e6 * (b[1] - a[1]) / max(1, b[2] - a[2])))
        rss = max(r["rss"] or 0 for r in res[key]) / 2**20
        say("  x%-5g %10.5g %10.5g | %8.3f %8s %6.2f | %8d %9d %5.3f %5.1f | %8.0f MB | %s"
            % (f, t_pre, t_end, u, "/".join("%.2f" % x for x in us), rise, max(s["present"] for s in sp_end) if sp_end else -1,
               max(s["present"] for s in sp_pre) if sp_pre else -1, mpc, sum(s["eff_species"] for s in sp_end) / max(1, len(sp_end)), rss, " ".join(sl)))
        eff = sum(s["eff_species"] for s in sp_end) / max(1, len(sp_end))
        J.setdefault("A", {})["%g" % f] = {"eff_species": eff, "U": u, "U_seeds": us, "rise_vs_first_10pct_of_pre": rise, "present": pres[f], "mol_per_complex": mpc, "rss_MB": rss}
    R = UA[1.0] / UA[0.01]
    say("  R = U(x1) / U(x0.01) = %.2f   (results_tools.txt on rtx5060: 9.67 / 1.25 = 7.74)" % R)
    # rule mix in the window (fired at t_end - fired at t_pre, seed 1)
    say("\n== rule mix in the window (fired(t_end) - fired(t_pre), seed %d): top rules' shares" % seeds[0])
    for f in factors:
        key = "A%g" % f; a = res[key][0]["fired"]; b = ck[key][0][0]["fired"]
        dif = {k: a.get(k, 0) - b.get(k, 0) for k in a}; tot = sum(dif.values()) or 1
        top = sorted(dif.items(), key=lambda kv: -kv[1])[:6]
        say("  x%-5g %s" % (f, "  ".join("%s %.1f%%" % (k, 100.0 * v / tot) for k, v in top)))
        J["A"]["%g" % f]["mix"] = dif

    say("\n== side arm A-cb (-cb -bscb)")
    Ucb = {}
    for f in (0.01, 1.0):
        key = "A%gcb" % f; t_pre, t_end, n = tw[key]; u, us, _ = U(key, t_pre, t_end, True); Ucb[f] = u
        say("  x%-5g t_pre %.5g t_end %.5g  U %.3f us (seeds %s)" % (f, t_pre, t_end, u, "/".join("%.2f" % x for x in us)))
    Rcb = Ucb[1.0] / Ucb[0.01]
    say("  R_cb = %.2f" % Rcb)

    say("\n== arm B: observables stripped (%s)" % b_mode)
    UB = {}
    for f in (0.01, 1.0):
        key = "B%g" % f; t_pre, t_end, n = tw[key]; u, us, _ = U(key, t_pre, t_end, True); UB[f] = u
        if len(us) > 1 and max(us) / min(us) > 1.15:
            spread_bad.append(key)
        say("  x%-5g t_pre %.5g t_end %.5g  U %.3f us (seeds %s)   with observables: %.3f us" % (f, t_pre, t_end, u, "/".join("%.2f" % x for x in us), UA[f]))
    RB = UB[1.0] / UB[0.01]
    say("  R_B = %.2f" % RB)

    say("\n== arm C: x1 molecules, bimolecular k / 100 (x0.01 in a 100x volume); window = x0.01's t_pre .. t_pre + (t_end - t_pre)/100")
    uC, usC, rowsC = U("C", t_pre0, tC, True)
    if len(usC) > 1 and max(usC) / min(usC) > 1.15:
        spread_bad.append("C")
    spC = [r["species"] for r in res["C"] if r["species"]]
    presC = max(s["present"] for s in spC) if spC else 10 ** 9
    mpcC = sum(s["mol_per_complex"] for s in spC) / max(1, len(spC))
    mpc0 = J["A"]["0.01"]["mol_per_complex"]
    effC = sum(s["eff_species"] for s in spC) / max(1, len(spC))
    eff0 = J["A"]["0.01"]["eff_species"]
    validC = abs(effC / eff0 - 1) <= 0.25 and abs(mpcC / mpc0 - 1) <= 0.25
    rssC = max(r["rss"] or 0 for r in res["C"]) / 2**20
    say("  window %.5g..%.5g: %d events (seed 1); U %.3f us (seeds %s); species present %d (x0.01: %d), effective species exp(H) %.2f (x0.01: %.2f), mol/complex %.3f (x0.01: %.3f); peak RSS %.0f MB; valid: %s"
        % (t_pre0, tC, rowsC[0][1], uC, "/".join("%.2f" % x for x in usC), presC, pres[0.01], effC, eff0, mpcC, mpc0, rssC, "yes" if validC else "NO"))
    uCcb = U("Ccb", t_pre0cb, t_pre0cb + (t_end0cb - t_pre0cb) / 100.0)
    s_mem_cb = math.log(uCcb / Ucb[0.01]) / math.log(Rcb) if Rcb > 1 else float("nan")
    say("  C-cb (1 seed): U %.3f us vs A-cb x0.01 %.3f -> s_mem_cb = %.2f   species %s" % (uCcb, Ucb[0.01], s_mem_cb, res["Ccb"][0]["species"]))

    say("\n== arm C-pad: x0.01 + %d inert Pad() molecules" % PAD_N)
    t_pre, t_end, n = tw["Cpad"]; uP, usP, _ = U("Cpad", t_pre, t_end, True)
    rssP = max(r["rss"] or 0 for r in res["Cpad"]) / 2**20
    say("  U %.3f us (seeds %s) vs x0.01 %.3f; peak RSS %.0f MB (x0.01 %.0f, x1 %.0f)"
        % (uP, "/".join("%.2f" % x for x in usP), UA[0.01], rssP, J["A"]["0.01"]["rss_MB"], J["A"]["1"]["rss_MB"]))

    lnR = math.log(R)
    s_mem = math.log(uC / UA[0.01]) / lnR
    s_obs = math.log(R / RB) / lnR
    s_pad = math.log(uP / UA[0.01]) / lnR
    rise1 = J["A"]["1"]["rise_vs_first_10pct_of_pre"]
    say("\n== shares of ln R (R = %.2f)" % R)
    say("  s_mem = %.2f   s_var = %.2f   s_obs = %.2f   s_pad = %.2f   rise1 (x1, window / first 10%% of t_pre's events) = %.2f" % (s_mem, 1 - s_mem, s_obs, s_pad, rise1))
    J.update({"R": R, "R_B": RB, "R_cb": Rcb, "U_C": uC, "U_Ccb": uCcb, "U_pad": uP, "s_mem": s_mem, "s_obs": s_obs, "s_pad": s_pad,
              "s_mem_cb": s_mem_cb, "C_valid": validC, "spread_bad": spread_bad})

    why = []
    if not 3 <= R <= 20:
        why.append("R %.2f outside 3..20 (rise not reproduced)" % R)
    if not validC:
        why.append("arm C fails its variety check")
    if not -0.25 <= s_mem <= 1.25:
        why.append("s_mem %.2f outside [-0.25, 1.25]" % s_mem)
    if spread_bad:
        why.append("seeds differ > 15%% on %s" % ",".join(spread_bad))
    if why:
        v = "JUDGE - " + "; ".join(why)
    elif s_mem >= 0.75:
        v = "H-MEM - x1's size at x0.01's variety gives %.0f%% of the rise (s_mem %.2f)" % (100 * s_mem, s_mem)
    elif s_mem <= 0.25:
        v = "H-VAR - x1's size at x0.01's variety gives only %.0f%% of the rise; state composition gives the rest (s_mem %.2f)" % (100 * s_mem, s_mem)
    else:
        v = "BOTH - size %.0f%%, state composition %.0f%% of the rise (s_mem %.2f)" % (100 * s_mem, 100 * (1 - s_mem), s_mem)
    obs = "carry >= half the rise" if s_obs >= 0.5 else ("a minor part" if s_obs >= 0.1 else "none")
    say("  OBS: observable updates: %s (s_obs %.2f)" % (obs, s_obs))
    say("  PAD: an untouched heap of x1's molecule count %s (s_pad %.2f)" % ("matters" if s_pad >= 0.25 else "does not matter", s_pad))
    say("  C-cb: s_mem_cb %.2f (exact volume scaling, 1 seed; reported, not in the verdict)" % s_mem_cb)
    say("\nVERDICT: %s%s" % (v, "  [SMOKE: not a result]" if sm else ""))
    J["verdict"] = v
    json.dump(J, open(stem + ".json", "w"), indent=1, default=str)
    fh.close()


if __name__ == "__main__":
    main()
