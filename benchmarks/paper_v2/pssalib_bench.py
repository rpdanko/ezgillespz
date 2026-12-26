"""
Speed of this project's kernels against pSSAlib (partial-propensity SSA, Ramaswamy & Sbalzarini; Gupta & Mendes 2018
found its SPDM the fastest CPU method on EGFR, BCR and FcERI), on the same networks, the same evolved states and the same
machine.

Question: how many million exact SSA events per second does pSSAlib (SPDM, optionally PDM) reach on a core and on all
cores, against our compact kernel on a core, on all threads and on the GPU?

The recorded results (results/archive_paper_v2/results_pssalib_pinned_full.txt, results/archive_review_2026-11/
results_pssalib_pssacr.txt) were taken with the development copy of these kernels, named in their headers; this copy of
the script imports the package.

Protocol (same as rebop_bench.py / tools_bench.py)
  - Starting ensemble: EVOLVED. 256 walkers are run 20 segments of about 5,000 events with our CPU kernel; every tool is
    timed from those states, never from the initial state.
  - Ours: best of 3 on a segment of ~5,000 events per walker. CPU: 1 thread (1,000 walkers) and all threads (16,000 walkers).
    GPU: 64,000 walkers, launches of <= ~1 s (chunks from a pilot, Windows watchdog). Compilation not timed.
  - pSSAlib: a separate program that reads SBML and always starts from the model's initial amounts, so each evolved
    state is written into its own SBML file (initialAmount = the state). Each timing is a run of the whole program for
    n realisations at simulated time T and again at T/4; the fixed cost of a call (start-up, SBML parse, building the
    propensity structures, output) cancels in (t_T - t_T/4)/0.75. Best of 3 for each length. The number of realisations per
    call is raised until the simulation is >= 3 s of the call, or the difference would be noise (the first version of this
    script timed one realisation per call and reported start-up noise as speed). One process = one core; "all
    cores" = one process per hardware thread, each on a different evolved state, wall time of the whole set.
  - Metric: M events/s. Events are COUNTED BY OUR KERNEL over the same segment from the same states (both tools simulate
    the same process, so the mean count is the same); that is only true if the conversion is right, hence the check below.
  - Same seeds for our CPU and GPU runs, same chunks.

Checks that accompany every speed number
  1. GPU = CPU, same seeds, same chunks, 256 walkers: final X and events equal bit for bit.
  2. Conversion check: R pSSAlib realisations from one evolved state against 20,000 of ours from the same state, compared
     at tEnd. pSSAlib's state at tEnd is the LAST ROW OF ITS TRAJECTORY OUTPUT (read_end_state); its -r finalVals output is
     one reaction past tEnd and failed multisite_phos for that reason alone (see the note above class Pssa;
     pssalib_endstate_check.py). The unit is the run: a species present in many runs gets a rank test (Mann-Whitney) of
     its per-run counts, one present in few runs an exact test of how many runs contain it; every p-value is compared
     with 0.01 / (number of tests), so a correct conversion fails with chance <= 1% (see compare_counts; synthetic test
     with outbreak-like and heavy-tailed species, 11 Oct: 1 false failure in 400). Limits: for a species in few runs
     only presence is compared; with 400 runs a modest change in a heavy-tailed species (sizes x1.6 when present) is
     not visible to any test; --check-runs 4000 sharpens the check. If pSSAlib's output cannot be read the model
     is timed anyway but every line says UNCHECKED: a speed without the check is not a result.
     --check-only runs the checks without any timing.
  Models pSSAlib cannot take are skipped with the reason: functional rate laws, reactions with more than two reactant
  molecules.

Propensity convention: ours is BioNetGen's k*x*(x-1) for A + A. Measured on Motivating_example (8 Oct 2026): pSSAlib with the
rate constant unchanged (factor 1) matches ours (largest |z| 2.9); with 2k it does not (|z| 96.7). The script tries both
factors on every model that has A + A reactions and uses the one the conversion check supports (--homo-factor sets which
is tried first).

pSSAlib is a C++ program (pssalib-2.0.0.tar.gz from sbalzarini-lab.org: ./configure && make; needs GSL, Boost, libSBML).
Point --pssalib at its `simulator` (or at the pssa_cli directory). Its documented call is
  simulator -m spdm -i model.xml -n 100 --tend 10000 --dt 10 -o <dataset-path>
The rate annotation that goes in each reaction is COPIED from the tarball's own annotated example
(examples/tutorial/Proctor2005_annotated_Fig2.xml, found next to the simulator, or give --example), with its forward value
set to the name of a parameter holding the rate constant, so the script does not depend on a guessed namespace.
On Windows pSSAlib has to run under WSL: pass --wsl (paths are converted with wslpath).

Run:  python pssalib_bench.py --pssalib PATH [--quick] [--models a,b,c] [--methods spdm,pdm] [--procs N] [--no-gpu]
      [--gpu NAME_OR_INDEX] [--skip-check] [--wsl]            (writes results_pssalib.txt in the results folder)
"""
import argparse, datetime, glob, math, os, platform, re, shlex, shutil, subprocess, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
import numba as nb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common
import net_bench as nbm
from ezgillespz import species_kernel as sk
from ezgillespz import compact_kernel as ck

HERE = _common.RESULTS
MODELS = _common.MODELS
TMP = os.path.join(_common.WORK, "pssalib")               # SBML in, pSSAlib's output


# ------------------------------------------------------------------------------------------------ the conversion
def unsupported(m):
    """Why pSSAlib cannot take this network, or None."""
    if (np.asarray(m.rfun) >= 0).any():
        return "functional rate laws"
    big = max(len(r) for r in m.reactants)
    if big > 2:
        return "a reaction with %d reactant molecules" % big
    return None


def load_template(example):
    """(the <prefix:rate> element of the first reaction of pSSAlib's annotated example, extra xmlns declarations of the
    root). Only the rate element is taken: the RDF metadata beside it refers to the example's own metaids."""
    txt = open(example, encoding="utf-8", errors="replace").read()
    rate = re.search(r"<(\w+):rate\b.*?</\1:rate>", txt, re.S)
    if not rate:
        raise ValueError("no <prefix:rate> element found in %s" % example)
    root = re.search(r"<sbml\b[^>]*>", txt)
    ns = " ".join(re.findall(r'xmlns:\w+="[^"]*"', root.group(0))) if root else ""
    return rate.group(0), ns


def annotation(tmpl, kname):
    """The rate element with its forward value set to the NAME of a parameter (the example writes value="k1", and declares
    k1 as a parameter), and the reverse value, if the example has one, to the parameter "kz" (= 0)."""
    a = re.sub(r'(forward[^>]*?value\s*=\s*")[^"]*(")', lambda g: g.group(1) + kname + g.group(2), tmpl, count=1)
    return re.sub(r'(reverse[^>]*?value\s*=\s*")[^"]*(")', lambda g: g.group(1) + "kz" + g.group(2), a, count=1)


def sbml_text(m, x, tmpl, ns, homo_factor):
    """The network as SBML L2V1 (the example's level) with initial amounts x. Same conversion as
    rebop_bench.rebop_system: fixed species are put back by each reaction that consumes them, so they never change.
    Rate constants are declared as parameters k0, k1, ... (one per distinct value) and referred to by name."""
    ks, kidx, rate_of = [], {}, []
    for j in range(m.nr):
        reac = list(m.reactants[j])
        k = float(m.rates[j]) * (homo_factor if len(reac) == 2 and reac[0] == reac[1] else 1.0)
        if k not in kidx:
            kidx[k] = len(ks); ks.append(k)
        rate_of.append("k%d" % kidx[k])
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<sbml xmlns="http://www.sbml.org/sbml/level2" level="2" version="1" %s>' % ns,
           '<model id="net"><listOfCompartments><compartment id="c" size="1"/></listOfCompartments><listOfSpecies>']
    for k in range(m.ns):
        out.append('<species id="S%d" compartment="c" initialAmount="%d" hasOnlySubstanceUnits="true"/>' % (k, int(x[k])))
    out.append("</listOfSpecies><listOfParameters>")
    out.extend('<parameter id="k%d" value="%s"/>' % (i, repr(v)) for i, v in enumerate(ks))
    out.append('<parameter id="kz" value="0"/></listOfParameters><listOfReactions>')
    for j in range(m.nr):
        reac = list(m.reactants[j])
        prod = [p for p in m.products[j] if not m.fixed[p]] + [r for r in reac if m.fixed[r]]
        out.append('<reaction id="R%d" reversible="false"><annotation>%s</annotation>' % (j, annotation(tmpl, rate_of[j])))

        def refs(tag, lst):
            if not lst:
                return
            cnt = {}
            for s in lst:
                cnt[s] = cnt.get(s, 0) + 1
            out.append("<%s>" % tag + "".join('<speciesReference species="S%d" stoichiometry="%d"/>' % (s, c) for s, c in sorted(cnt.items())) + "</%s>" % tag)
        refs("listOfReactants", reac); refs("listOfProducts", prod)
        out.append("</reaction>")
    out.append("</listOfReactions></model></sbml>")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ running pSSAlib
# pSSAlib's -r finalVals is NOT the state at tEnd: its run loop (libpssa/src/PSSA.cpp) is
#   while (t < tEnd) { getSample (t += tau, pick reaction); doOutput (trajectory rows, state BEFORE the reaction); doUpdate }
# and the final populations are stored after the loop, i.e. after the reaction that crossed tEnd. Measured 11 Oct 2026
# (pssalib_endstate_check.py, results_pssalib_endstate.txt): finalVals minus the trajectory's last row is exactly one
# reaction in 6,999 of 7,000 runs over 7 models; on multisite_phos that one reaction moves free E(s) from 0.25 to 0.42
# and failed the check. The trajectory needs dt < tEnd; dt = (1 - 1e-9) tEnd makes every row after the first the state
# at tEnd (to 1e-9 tEnd), whatever the row layout (dt = 0.6 tEnd gave 2 rows, not the 3 the code suggests).
DT_FRAC = 1.0 - 1e-9


class Pssa:
    def __init__(self, exe, wsl, method, extra):
        self.exe, self.wsl, self.method, self.extra = exe, wsl, method, extra

    def path(self, p):
        if not self.wsl:
            return p
        return subprocess.run(["wsl", "wslpath", "-a", p.replace("\\", "/")], capture_output=True, text=True, check=True).stdout.strip()

    def local_dir(self, outdir):
        """A directory on WSL's own disk for the timing runs. pSSAlib writes a status file for every realisation; through the
        Windows drive that costs ~30 ms each (measured: 300 realisations 0.08 s on WSL's disk, 9.7 s through /mnt/c)."""
        return "/tmp/pssalib_bench/" + re.sub(r"[^A-Za-z0-9_]", "_", os.path.basename(outdir))

    def cmd(self, xml, n, T, outdir, traj=False, local=False):
        """traj=False (timing runs): -r finalVals, the state ONE REACTION PAST tEnd (see read_end_state); fine for timing.
        traj=True (conversion check): also the trajectory, whose last row is the state at tEnd."""
        local = local and self.wsl
        od = self.local_dir(outdir) if local else self.path(outdir)
        dt, res = (float(T) * DT_FRAC, "trajectories,finalVals") if traj else (float(T), "finalVals")
        c = [self.exe, "-m", self.method, "-i", self.path(xml), "-n", str(n), "--tend", repr(float(T)), "--dt", repr(dt),
             "-o", od, "-r", res, "-q"] + self.extra
        if local:
            return ["wsl", "sh", "-c", "rm -rf %s && mkdir -p %s && exec %s" % (shlex.quote(od), shlex.quote(od), shlex.join(c))]
        return (["wsl"] + c) if self.wsl else c

    def run_set(self, jobs, timeout=3600, local=False):
        """Start all jobs (xml, n, T, outdir) at once; wall seconds until the last one ends. local=True: outputs go to WSL's
        own disk (timing runs); otherwise to outdir on the Windows side (runs whose output is read back)."""
        if not (local and self.wsl):
            for od in [j[3] for j in jobs]:
                shutil.rmtree(od, ignore_errors=True)        # no stale populations.dat from an earlier run
                os.makedirs(od, exist_ok=True)
        t0 = time.perf_counter()
        ps = [subprocess.Popen(self.cmd(*j, local=local), stdout=subprocess.PIPE, stderr=subprocess.PIPE) for j in jobs]
        errs = []
        for p in ps:
            _, e = p.communicate(timeout=timeout)
            if p.returncode:
                errs.append(e.decode(errors="replace").strip()[-300:])
        dt = time.perf_counter() - t0
        if errs:
            raise RuntimeError("pSSAlib exited with an error: " + errs[0])
        return dt

    def cleanup(self):
        if self.wsl:
            subprocess.run(["wsl", "rm", "-rf", "/tmp/pssalib_bench"], capture_output=True)

    def version(self):
        try:
            r = subprocess.run((["wsl"] if self.wsl else []) + [self.exe, "--help"], capture_output=True, text=True, timeout=30)
            return (r.stdout or r.stderr).strip().splitlines()[0][:120]
        except Exception as e:
            return "version unknown (%s)" % e


def read_final_counts(outdir, ids, n):
    """pSSAlib (-r finalVals) writes <out>/<METHOD>/populations.dat: one row per sample, comma separated with a trailing
    comma, one column per species in the order of <out>/species_ids.dat (which also lists pseudo-species such as
    "source"). Returns the (n, len(ids)) final counts of the given species ids, or None if the files are not as expected."""
    pops = glob.glob(os.path.join(outdir, "**", "populations.dat"), recursive=True)
    sp = os.path.join(outdir, "species_ids.dat")
    if len(pops) != 1 or not os.path.exists(sp):
        return None
    names = [l.strip() for l in open(sp, encoding="utf-8", errors="replace") if l.strip()]
    rows = [[float(v) for v in l.strip().strip(",").split(",")] for l in open(pops[0], encoding="utf-8", errors="replace") if l.strip()]
    A = np.array(rows)
    if A.ndim != 2 or A.shape[0] != n or A.shape[1] != len(names) or any(i not in names for i in ids):
        return None
    return A[:, [names.index(i) for i in ids]]


ALPHA = 0.01      # chance that a CORRECT conversion is reported as failed, over all species of a model together


def read_end_state(outdir, ids, n, x_start):
    """State at tEnd of each of n realisations (run with traj=True): the last row of each <out>/**/trajectory_<i>.dat, in
    realisation order, columns as species_ids.dat. Refuses (RuntimeError) unless every file has >= 2 rows and its first
    row is the start state x_start (given in the order of ids), so a different output layout cannot pass silently."""
    sp = os.path.join(outdir, "species_ids.dat")
    names = [l.strip() for l in open(sp, encoding="utf-8", errors="replace") if l.strip()]
    trajs = glob.glob(os.path.join(outdir, "**", "trajectory_*.dat"), recursive=True)
    trajs.sort(key=lambda f: int(re.findall(r"trajectory_(\d+)", os.path.basename(f))[0]))
    if len(trajs) != n or any(i not in names for i in ids):
        raise RuntimeError("expected %d trajectory files with all species, found %d" % (n, len(trajs)))
    col = [names.index(i) for i in ids]
    row = lambda l: [float(v) for v in l.strip().split("\t")[0].strip(",").split(",")]
    out = []
    for f in trajs:
        rows = [l for l in open(f, encoding="utf-8", errors="replace") if l.strip()]
        if len(rows) < 2:
            raise RuntimeError("%s has %d rows: no row at tEnd" % (os.path.basename(f), len(rows)))
        first = np.array(row(rows[0]))[col]
        if (first != np.asarray(x_start, float)).any():
            raise RuntimeError("first trajectory row is not the start state: the rows are not what this script assumes")
        out.append(np.array(row(rows[-1]))[col])
    return np.array(out)


def _binom_two_sided(k, n, q):
    """Exact two-sided binomial p-value (sum of the outcomes no more likely than k)."""
    lp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(q) + (n - i) * math.log1p(-q) for i in range(n + 1)]
    ref = lp[k] + 1e-9
    return min(1.0, sum(math.exp(v) for v in lp if v <= ref))


def molecule_report(names, F, ref):
    """Conservation check for BioNetGen-style names: the total number of molecules of each type (E in 'E(s!1).S(p1~U!1)', twice
    in 'E(s!1).E(s!2).S(..)') cannot change in a closed network, so in every run of ours it is constant; pSSAlib must keep it
    constant too. One wrong or lost reaction in the conversion shows up here at once, per run, without any statistics."""
    types = {}
    for i, nm in enumerate(names):
        for mol in nm.split("."):
            mt = mol.split("(")[0]
            if "(" in mol:
                types.setdefault(mt, np.zeros(len(names)))[i] += 1
    out = []
    for mt, cnt in sorted(types.items()):
        ta, tb = F @ cnt, ref @ cnt
        if tb.max() - tb.min() > 0:
            continue            # ours does not conserve it (open network or synthesis): nothing to compare
        out.append("%s: ours always %g, pSSAlib %g to %g (mean %.3f)" % (mt, tb[0], ta.min(), ta.max(), ta.mean()))
    return out


def count_histogram(F, ref, i):
    """Fractions of runs with 0, 1, 2, 3+ molecules of species i: pSSAlib, ours."""
    f = lambda X: [float((np.minimum(X[:, i], 3) == v).mean()) for v in range(4)]
    return "counts 0/1/2/3+  pSSAlib " + "/".join("%.3f" % v for v in f(F)) + "  ours " + "/".join("%.3f" % v for v in f(ref))


def _rank_z(a, b):
    """Mann-Whitney rank-sum z (tie-corrected normal approximation) of sample a against sample b; None if all values tie."""
    x = np.concatenate([a, b]); N = len(x); na_, nb_ = len(a), len(b)
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    avg = start + (cnt + 1) / 2.0                      # average rank (1-based) of each distinct value
    U = avg[inv[:na_]].sum() - na_ * (na_ + 1) / 2.0
    var = na_ * nb_ / 12.0 * ((N + 1) - float((cnt.astype(float) ** 3 - cnt).sum()) / (N * (N - 1.0)))
    if var <= 0:
        return None
    return (U - na_ * nb_ / 2.0) / math.sqrt(var)


def compare_counts(names, F, ref, alpha=ALPHA, top=6):
    """Conversion check: do pSSAlib's final counts F (R x species) and ours `ref` (20,000 x species) come from the same
    distribution? The unit of independence is the RUN (molecules are not independent: an outbreak or a polymer delivers
    them in clumps), so each species gets one of two tests, chosen by how many runs contain it:
      - present in many runs (expected >= 100 of the pSSAlib runs contain it): rank test (Mann-Whitney, tie-corrected)
        of the per-run counts. Not a z test of the means: with heavy-tailed counts (a few runs with a huge outbreak or
        polymer) one large run moves a mean of 400 far enough for z ~ 5 (synthetic test: 10 false failures in 300);
      - otherwise: exact test of the NUMBER OF RUNS that contain it (each run is an independent yes/no, compared
        through a binomial conditional on the total). Valid however clumped the counts are.
    History: v1 used a z test of means everywhere (one molecule in 400 runs vs none in 20,000 gave z = 7); v2 used an exact test of
    molecule TOTALS, which assumed independent molecules and failed metapop_sir_100 on an outbreak that reached one city in
    a handful of our 20,000 runs and in none of pSSAlib's 400 (p 8e-7; by runs it is ordinary). Limit: for a species in
    few runs only presence is compared, not its count when present.
    All p-values are compared with alpha / (number of tests) (Bonferroni), so a correct conversion fails with chance <= alpha
    however many species there are. Returns (score, text): score = log p_smallest / log p_threshold, FAILED if > 1; 0 if
    nothing could be tested."""
    n_a, n_b = len(F), len(ref)
    q = n_a / float(n_a + n_b)
    na, nbz = (F > 0).sum(0), (ref > 0).sum(0)
    pooled = (n_a * F.var(0) + n_b * ref.var(0)) / (n_a + n_b)
    se = np.sqrt(pooled * (1.0 / n_a + 1.0 / n_b))
    p = np.ones(len(names)); kind = [""] * len(names)
    for i in range(len(names)):
        if na[i] + nbz[i] == 0:
            continue
        z = _rank_z(F[:, i], ref[:, i]) if (na[i] + nbz[i]) * q >= 100 else None
        if z is not None:
            p[i] = math.erfc(abs(z) / math.sqrt(2)); kind[i] = "rank z %.1f" % z
        else:
            p[i] = _binom_two_sided(int(na[i]), int(na[i] + nbz[i]), q)
            kind[i] = "exact: in %d of %d runs vs %d of %d" % (na[i], n_a, nbz[i], n_b)
    tested = [i for i in range(len(names)) if kind[i]]
    if not tested:
        return 0.0, "no species could be tested"
    nc = sum(1 for i in tested if kind[i].startswith("rank")); nr = len(tested) - nc
    p_crit = alpha / len(tested)
    order = sorted(tested, key=lambda i: p[i])[:top]
    pmin = max(p[order[0]], 1e-300)
    score = math.log10(pmin) / math.log10(p_crit)
    txt = "%d runs vs %d of ours: %d species in most runs (rank test) and %d in few runs (exact test of runs containing it), smallest p %.1e against the threshold %.1e (score %.2f, FAILED above 1)" % (
        n_a, n_b, nc, nr, pmin, p_crit, score)
    if score > 0.7:
        mr = molecule_report(names, F, ref)
        if mr:
            txt += "; molecule totals (closed network: must not change) " + "; ".join(mr)
        txt += "; distribution of the worst species " + names[order[0]] + ": " + count_histogram(F, ref, order[0])
        txt += "; worst: " + ", ".join("%s pSSAlib %.4g vs ours %.4g (%s, p %.1e)" % (names[i], F[:, i].mean(), ref[:, i].mean(), kind[i], p[i]) for i in order)
    return score, txt


MAXN = 20000


def fixed_cost(ps, xmls, tau, procs):
    """Seconds of one call of `procs` concurrent programs that do not depend on the number of realisations or the simulated
    time: start-up, parsing the SBML, building pSSAlib's structures (near-zero length, n=1, best of 3). Measured with the same
    number of concurrent processes, because 16 wsl start-ups at once cost far more than one."""
    return min(ps.run_set([(xmls[k % len(xmls)], 1, tau * 1e-6, os.path.join(TMP, "out_fixed_%d" % k)) for k in range(procs)], local=True) for _ in range(3))


def time_pssa(ps, xmls, ev_e, tau, procs, tag):
    """(marginal events/s, whole-realisation events/s, note) of pSSAlib on `procs` concurrent processes, or (None, None, reason).
    marginal: (t(T) - t(T/4)) / 0.75 is the time of the events of one segment, with start-up AND every per-realisation cost
    cancelled (the protocol's 'start-up is not timed'). whole: n realisations over (t(T) - fixed cost), i.e. including
    pSSAlib's set-up of each realisation, which matters when segments are short (weighted ensemble). n is raised until the
    simulation is >= 3 s of the call, or the difference would be noise."""
    jobs = lambda n, T: [(xmls[k % len(xmls)], n, T, os.path.join(TMP, "out_%s_%d" % (tag, k))) for k in range(procs)]
    F = fixed_cost(ps, xmls, tau, procs)
    if ps.run_set(jobs(1, tau), local=True) - F > 120:
        return None, None, "over 120 s per realisation; skipped"
    n = 1
    while True:                    # raise n until t(T) - t(T/4) is >= 1 s, far above the jitter of a call (tens of ms)
        full = min(ps.run_set(jobs(n, tau), local=True) for _ in range(2))
        quarter = min(ps.run_set(jobs(n, tau / 4), local=True) for _ in range(2))
        d = full - quarter
        if d >= 1.0 or n >= MAXN:
            break
        n = min(MAXN, max(n + 1, int(n * min(100.0, 2.0 / max(d, 0.01)))))
    if d < 0.1:
        return None, None, "below the resolution (t(T)=%.2f s, t(T/4)=%.2f s at n=%d); raise --events" % (full, quarter, n)
    # time per realisation that does not scale with simulated time: what is left of the call after the fixed cost and the
    # event work. (A near-zero-length run does NOT show it: pSSAlib skips its set-up when the run ends at once.)
    per_real = max(full - F - d / 0.75, 0.0) / n
    note = "n=%d per call, fixed cost %.2f s, set-up per realisation (time-independent part) %.1f ms, event work %.0f%% of the call" % (n, F, 1e3 * per_real, 100.0 * (d / 0.75) / full)
    return procs * n * ev_e / (d / 0.75), procs * n * ev_e / max(full - F, 1e-9), note


# ------------------------------------------------------------------------------------------------ the evolved ensemble
def evolved_pool(m, target, pre):
    """(pool of 256 evolved states, segment length tau_e, mean events per walker per segment, t_pre). Same procedure as
    rebop_bench.py."""
    a0 = m.propensities(m.x0)[0].sum()
    tau = target / a0
    pilot = lambda m_: sk.CpuEngine3(m_, 6)
    for _ in range(6):
        peak, evm = nbm.choose_scale(m, tau, 5, pilot)
        if evm <= 0 or 0.7 <= evm / target <= 1.4:
            break
        tau *= target / evm
    t_pre = tau * pre
    nbm.choose_scale(m, t_pre + 2 * tau, 5, pilot)
    long3 = sk.CpuEngine3(m, 6)
    pool = long3.segment(np.tile(m.x0, (256, 1)), 41, t_pre, 4)["X"]
    tau_e = tau
    for _ in range(4):
        o = long3.segment(pool, 43, tau_e, 1); ev_e = float(o["events"].mean())
        if ev_e <= 0 or 0.7 <= ev_e / target <= 1.4:
            break
        tau_e *= target / ev_e
    m.set_scale(62 - 5 - int(math.ceil(math.log2(float(o["max_total"].max()) / 2.0 ** m.scale_bits))))
    return pool, tau_e, ev_e, t_pre


def timed(e, X, tau_e, chunks=1, seed=61):
    """Best of 3 events/s of one segment from X (same as tools_bench.timed); a kernel flag is an error."""
    e.segment(X[:256], 3, tau_e / 20, 1)
    best = 0.0
    for rnd in range(3):
        o = e.segment(X, seed + rnd, tau_e, chunks)
        if o["flag"] is not None:
            raise RuntimeError("kernel flag %r" % o["flag"])
        best = max(best, o["events"].sum() / o["seconds"])
    return best


def find_example(exe, given):
    if given:
        return given
    d = os.path.dirname(os.path.abspath(exe))
    for up in range(5):
        hits = glob.glob(os.path.join(d, "examples", "tutorial", "*annotated*.xml")) + glob.glob(os.path.join(d, "**", "*annotated*.xml"), recursive=True)
        if hits:
            return sorted(hits)[0]
        d = os.path.dirname(d)
    raise FileNotFoundError("pSSAlib's annotated example XML not found next to the simulator; give --example")


def header(say, args, ps, example):
    say("pssalib_bench.py   %s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
    say("Question: pSSAlib (%s) against our compact kernel, million exact SSA events/s, evolved ensembles, CPU 1 core / all cores / GPU" % args.methods)
    say("Machine: %s, %s, %d hardware threads; Python %s, numba %s, numpy %s" % (platform.node(), platform.platform(), os.cpu_count() or 1,
                                                                            platform.python_version(), nb.__version__, np.__version__))
    say(_common.kernel_copy())
    say("pSSAlib: %s; %s%s; annotation template %s; homo-dimer factor %g" % (ps.exe, ps.version(), " (under WSL)" if args.wsl else "", example, args.homo_factor))
    say("Protocol: the docstring's; pSSAlib timed by whole-program runs with the fixed cost cancelled (two lengths), "
        "one evolved state per SBML file; timing runs write their output to WSL's own disk (pSSAlib writes a status file per realisation; through the Windows drive that was 120x slower); events counted by our kernel%s" % ("; CONVERSION CHECK SKIPPED (--skip-check)" if args.skip_check else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pssalib", default=os.environ.get("PSSALIB"), help="pSSAlib `simulator` (or the pssa_cli directory)")
    ap.add_argument("--example", default=None, help="pSSAlib's annotated example SBML (default: found near the simulator)")
    ap.add_argument("--methods", default="spdm", help="pSSAlib -m values, comma separated (spdm; pdm if your build has it)")
    ap.add_argument("--extra", default="", help="extra simulator arguments, e.g. a seed option from `simulator --help`")
    ap.add_argument("--models", default="exmisa,erk_activation,Motivating_example,metapop_sir_100,fceri_ji,egfr_net,multisite_phos,fceri_gamma")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--events", type=float, default=5000.0)
    ap.add_argument("--homo-factor", type=float, default=1.0, help="rate-constant factor for A + A (tried first; the other of 1 and 2 is tried too)")
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="conversion checks only, no timings (the machine need not be idle)")
    ap.add_argument("--check-runs", type=int, default=400, help="most pSSAlib realisations for the conversion check (more = a sharper check; 4000 for a close look)")
    ap.add_argument("--check-seconds", type=float, default=60.0, help="one-core seconds the conversion check may spend per model and method")
    ap.add_argument("--wsl", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--max-launch-seconds", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join(HERE, "results_pssalib.txt"))
    args = ap.parse_args()
    if not args.pssalib:
        print("Give --pssalib PATH (or set PSSALIB) to pSSAlib's `simulator`; see the docstring for how to build it.")
        return 2
    exe = args.pssalib
    if os.path.isdir(exe):
        exe = os.path.join(exe, "simulator")
    say = nbm.Tee(args.out)
    procs = args.procs or max(1, os.cpu_count() or 1)
    target, pre = (1000.0, 5) if args.quick else (args.events, 20)
    example = find_example(exe, args.example)
    tmpl, ns = load_template(example)
    os.makedirs(TMP, exist_ok=True)
    pss = {mt: Pssa(exe, args.wsl, mt, args.extra.split()) for mt in args.methods.split(",")}
    header(say, args, pss[args.methods.split(",")[0]], example)

    gpu = False
    if not args.no_gpu:
        try:
            from numba import cuda
            gpu = bool(cuda.is_available())
        except Exception:
            gpu = False
        if gpu:
            idx, names = nbm.pick_device(args.gpu)
            say("GPU %d: %s" % (idx, names[idx]))
        else:
            say("No GPU found: ours on CPU only")
    say("Evolved ensembles (%d segments), about %.0f events per walker per segment. All-core figures use %d processes/threads." % (pre, target, procs))

    table = []
    for name in args.models.split(","):
        say("\n=== %s" % name)
        try:
            m = nbm.NetModel(open(os.path.join(MODELS, name + ".net")).read(), name)
            why = unsupported(m)
            if why:
                say("    skipped: pSSAlib cannot take this network (%s)" % why); continue
            pool, tau_e, ev_e, t_pre = evolved_pool(m, target, pre)
            say("    %d species, %d reactions; %.0f species present per walker; %.0f events per walker per segment"
                % (m.ns, m.nr, (pool > 0).sum(1).mean(), ev_e))
            cap = ck.capacity_for(int((pool > 0).sum(1).max()), m.ns, 3.0)
            row = {"model": name}

            # ---- ours
            comp = ck.CpuEngine5(m, cap)
            if not args.check_only:
                nb.set_num_threads(1)
                row["ours_1"] = timed(comp, pool[np.arange(2000 if m.nr < 1000 else 500) % 256], tau_e, 1, 161)
                nb.set_num_threads(nb.config.NUMBA_NUM_THREADS)
                row["ours_all"] = timed(comp, pool[np.arange(max(16000, 4000 * procs) if m.nr < 1000 else max(4000, 1000 * procs)) % 256], tau_e, 1, 161)
                say("    ours, CPU: %.3f us per event on one thread; %.1f million events/s on %d threads" % (1e6 / row["ours_1"], row["ours_all"] / 1e6, nb.config.NUMBA_NUM_THREADS))
                if gpu:
                    Xg = pool[np.arange(64000) % 256]
                    g = ck.GpuEngine5(m, cap)
                    g.segment(Xg[:256], 3, tau_e / 20, 1)
                    o = g.segment(Xg, 60, tau_e / 20, 1)
                    chunks = max(1, int(math.ceil(20 * o["seconds"] / args.max_launch_seconds)))      # size launches for THIS kernel
                    row["ours_gpu"] = timed(g, Xg, tau_e, chunks, 161)
                    a = comp.segment(pool, 77, tau_e, chunks); b = g.segment(pool, 77, tau_e, chunks)
                    same = bool((a["X"] == b["X"]).all() and (a["events"] == b["events"]).all())
                    row["gpu_cpu_identical"] = same
                    say("    ours, GPU 64,000 walkers (%d launches per segment): %.1f million events/s; GPU = CPU on 256 walkers, same seeds and chunks: %s"
                        % (chunks, row["ours_gpu"] / 1e6, "IDENTICAL" if same else "DIFFERENT - bug report, not a result"))

            # ---- pSSAlib: one SBML file per evolved state, plus the conversion check
            homo = any(len(r) == 2 and r[0] == r[1] for r in m.reactants)
            factors = [args.homo_factor] + ([1.0 if args.homo_factor != 1.0 else 2.0] if homo else [])
            states = pool[: max(procs, 4)]

            def write_states(f):
                out = []
                for k, x in enumerate(states):
                    pth = os.path.join(TMP, "%s_f%g_state%d.xml" % (name, f, k))
                    open(pth, "w", encoding="utf-8").write(sbml_text(m, x, tmpl, ns, f)); out.append(pth)
                return out
            ref = None
            for mt, ps in pss.items():
                chosen, checked = factors[0], "UNCHECKED"
                if not args.skip_check:
                    results = []
                    for f in factors:
                        try:
                            xf = write_states(f)
                            F0 = fixed_cost(ps, xf[:1], tau_e, 1)
                            t20 = ps.run_set([(xf[0], 20, tau_e, os.path.join(TMP, "out_pilot"))])
                            R = int(max(20, min(args.check_runs, args.check_seconds / max((t20 - F0) / 20, 1e-4))))
                            od = os.path.join(TMP, "out_check_%s" % mt)
                            ps.run_set([(xf[0], R, tau_e, od, True)])
                            Fc = read_end_state(od, ["S%d" % k for k in range(m.ns)], R, states[0])
                            if ref is None:
                                ref = ck.CpuEngine5(m, cap).segment(np.tile(pool[0], (20000, 1)), 5, tau_e, 1)["X"].astype(float)
                            z, txt = compare_counts(m.species, Fc, ref)
                            results.append((f, z, txt))
                        except Exception as e:
                            results.append((f, None, "UNCHECKED (check could not run: %s)" % str(e).strip().splitlines()[-1][:120]))
                    scored = [r for r in results if r[1] is not None]
                    if scored:
                        chosen, zbest, txt = min(scored, key=lambda r: r[1])
                        checked = "conversion check, " + txt + ("" if zbest <= 1 else "  ** FAILED **")
                        if zbest > 1:
                            checked = "FAILED " + checked
                        if len(results) > 1:
                            checked += "; homo-dimer factor tried: " + ", ".join("%g -> score %s" % (f, "%.2f" % z if z is not None else "-") for f, z, _ in results) + " (using %g)" % chosen
                    else:
                        chosen, checked = results[0][0], results[0][2]
                if args.check_only:
                    say("    pSSAlib %s: [%s]" % (mt, checked)); continue
                xmls = write_states(chosen)
                r1, g1, note1 = time_pssa(ps, xmls, ev_e, tau_e, 1, mt + "1")
                if r1 is None:
                    say("    pSSAlib %s: %s [%s]" % (mt, note1, checked)); continue
                ra, ga, notea = time_pssa(ps, xmls, ev_e, tau_e, procs, mt + "a")
                if ra is None:
                    say("    pSSAlib %s: one core %.3f us per event (%s); all cores: %s [%s]" % (mt, 1e6 / r1, note1, notea, checked)); continue
                row[mt + "_1"], row[mt + "_all"], row[mt + "_1g"], row[mt + "_allg"] = r1, ra, g1, ga
                say("    pSSAlib %-5s one core: %.3f us per event (%s)" % (mt, 1e6 / r1, note1))
                say("                 %d processes: %.2f million events/s (%s)" % (procs, ra / 1e6, notea))
                say("                 including each realisation's set-up: %.3f us per event on one core, %.2f million events/s on %d processes"
                    % (1e6 / g1, ga / 1e6, procs))
                say("                 [%s]" % checked)
                line = "    ours / pSSAlib %s: %.1fx on one core, %.1fx on all cores" % (mt, row["ours_1"] / r1, row["ours_all"] / ra)
                if "ours_gpu" in row:
                    line += ", GPU %.0fx its all-core figure" % (row["ours_gpu"] / ra)
                say(line + "  (including its per-realisation set-up: %.1fx, %.1fx)" % (row["ours_1"] / g1, row["ours_all"] / ga))
            table.append(row)
        except Exception:
            say("    FAILED: %s" % traceback.format_exc().strip().splitlines()[-1])

    mts = list(pss)
    say("\nSummary, million events/s. pSSAlib: marginal (set-up of each realisation cancelled) / including it. Columns 'x' are ours / pSSAlib, all cores, marginal.")
    for r in table:
        if "ours_1" not in r:
            continue                    # --check-only: no timings
        cells = []
        for t in mts:
            if t + "_all" in r:
                cells.append("%s 1c %.2f/%.2f, all %.2f/%.2f, ours all %.1fx%s" % (t, r[t + "_1"] / 1e6, r[t + "_1g"] / 1e6, r[t + "_all"] / 1e6, r[t + "_allg"] / 1e6,
                                                                              r["ours_all"] / r[t + "_all"], ", GPU %.1fx" % (r["ours_gpu"] / r[t + "_all"]) if "ours_gpu" in r else ""))
            else:
                cells.append(t + " -")
        say("  %-20s ours 1c %.2f, all %.1f%s | %s" % (r["model"], r["ours_1"] / 1e6, r["ours_all"] / 1e6, ", GPU %.1f" % (r["ours_gpu"] / 1e6) if "ours_gpu" in r else "", " | ".join(cells)))
    for ps_ in pss.values():
        ps_.cleanup(); break
    say("\nWrote %s" % args.out)
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    try:
        with np.errstate(over="ignore"):
            code = main()
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        with open(os.path.join(HERE, "error_log_pssalib.txt"), "w") as f:
            f.write(tb)
        print("The run stopped with an error; the message above was saved to error_log_pssalib.txt")
        code = 1
    sys.exit(code)
