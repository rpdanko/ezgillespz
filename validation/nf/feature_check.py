"""
Checks for the rule features added 2026-10-06 (synthesis, deletion, fixed species, include/exclude, functional rate
laws with TotalRate, MM, local functions): the GPU against the CPU, and the GPU against exact network SSA.

  1. identity: CPU and GPU (lanes 8; core off and on; update split and lane0) give identical walkers on feature models
     that use each new feature, functional rate laws included (their GPU code is compiled without fused multiply-add
     and with the same exp/log as the CPU's: fn_kernel, dmath)
  2. regression: the models checked before (icore_check part 1) are still identical on CPU and GPU
  3. the GPU against bngsim on the network BioNetGen generated, every feature model (ssa_check.py --gpu), and
     the TotalRate models against NFsim
  4. energy patterns (Arrhenius rate laws, rbe 0.6): every energy model's reactions and rates against BioNetGen's
     network (net_check), CPU against GPU identity, and the GPU against bngsim

  python validation/nf/feature_check.py [--parts 1234] [--out results_feature_check.txt]   (written to results/)
"""
import argparse, math, os, sys, time, traceback, warnings, glob
warnings.filterwarnings("ignore")
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
HERE = os.path.dirname(os.path.abspath(__file__))
from _nfpaths import ROOT, RESULTS, corpus, energy
import numpy as np
from ezgillespz import network as nbm

MODELS = ["ft_synthesis_degradation", "ft_delete_molecules", "edg_synth_bind_existing", "edg_synth_bonded_complex",
          "combo_synth_degrade_equilibrium", "ft_clamped_species", "edg_fixed_competition", "ft_functional_rate",
          "ft_conditional_rate", "edg_oscillator", "edg_dynamic_rate_zero_obs", "ft_mm_ratelaw", "tr_distinct",
          "ft_multisite_phospho", "ft_receptor_dimerization",
          "ft_local_functions", "localfunc_2", "localfunc_3", "length_", "v17_"]       # local functions (classes added as found)


# energy models (models/nf_energy.zip): BNG3's energy test fixtures (en_bng3_*), harder ones of ours, and the corpus survey's
ENERGY = ["en_context_both", "en_chain_twohop", "en_ring_closure", "en_delete_energy", "en_bng3_correlated_two_hop_fallback",
          "en_bng3_symmetric_sites", "en_bng3_same_type_binding", "energy_allostery_mwc", "genetic_bistability_energy"]
ENERGY_SSA = ["en_bng3_", "en_chain_twohop", "en_context_both", "en_delete_energy", "en_ring_closure", "energy_allostery_mwc",
              "energy_catalysis_mm", "energy_cooperativity_adh", "energy_linear_chain", "genetic_bistability_energy",
              "isingspin_localfcn", "ft_energy_patterns"]


def xml_of(m):
    pat = m + ("*" if m.endswith("_") else "_*")
    return (glob.glob(os.path.join(corpus(), pat, "*.xml")) + glob.glob(os.path.join(energy(), pat, "*.xml")))[0]


def run(xml, gpu, n, core, update, seed=5):
    from ezgillespz.nf import lazy_model as lz
    lm = lz.LazyRuleModel(xml)
    a0 = max(lm.total_rate(lm.x0), 1e-3); lm.set_scale(62 - 16 - int(math.ceil(math.log2(a0))))
    C = 48
    e = (lz.LazyGpuEngine(lm, C, rules="incr", lanes=8, species="scan", tail=0, core=core, update=update) if gpu
         else lz.LazyCpuEngine(lm, C, rules="incr", species="scan", core=core))
    S = e.start(n); out = []
    T = 0.0
    for seg in range(2):
        tau = (5.0 if seg == 0 else 10.0)
        o = e.segment(*S, seed + seg, tau, chunks=1, defer=True, budget=200)
        if o["flag"] is not None:
            raise RuntimeError("flag %s" % o["flag"])
        S = (o["SID"], o["CNT"], o["N"]); out += [o["SID"], o["CNT"], o["N"], o["events"], o["max_total"]]
    return out, lm


def part1(say, n=2000, models=None):
    say("1. identity, feature models: CPU against GPU (lanes 8), %d walkers, 2 segments" % n)
    bad = 0
    for m in (models or MODELS):
        for core, update in ((0, "split"), (16, "split"), (0, "lane0")):
            try:
                a, lm = run(xml_of(m), False, n, core, update)
                b, _ = run(xml_of(m), True, n, core, update)
                same = len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
                bad += not same
                say("   %-32s core %2d %-6s %s   (species %d, events %d%s)" % (m, core, update, "identical" if same else "DIFFERENT",
                    lm.ns, int(a[3].sum() + a[8].sum()), ", functional rules %d" % len(lm.fn.rules) if lm.fn is not None else ""))
            except Exception:
                bad += 1
                say("   %-32s core %2d %-6s FAILED: %s" % (m, core, update, traceback.format_exc().strip().splitlines()[-1][:200]))
    say("   " + ("ALL IDENTICAL" if bad == 0 else "%d CASES DIFFER OR FAILED" % bad))


def part2(say):
    import icore_check
    say("2. regression: the earlier identity check (icore_check part 1)")
    icore_check.part1(say, 2000, 4000.0, True)


def part3(say):
    import subprocess
    say("3. the GPU against exact network SSA (bngsim), every feature model; TotalRate models against NFsim (results_ssa_check.txt)")
    for extra in ([], ["tr_distinct", "--nfsim"], ["localfunc_2", "localfunc_3", "length_", "v17_", "Steric_v1", "gpcr-desensitization",
                                                    "process_autophagy", "person_v1"]):
        cmd = [sys.executable, os.path.join(HERE, "ssa_check.py"), "--gpu", "--walkers", "16000", "--ref", "4000"] + extra
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
        for line in (p.stdout + p.stderr).splitlines():
            if line.strip() and "Warning" not in line:
                say("   " + line)


def part4(say):
    import subprocess
    say("4. energy patterns (Arrhenius rate laws)")
    say("   a. reactions and rates against BioNetGen's network (every rule on every species and pair; rates by value)")
    import net_check
    n_ok = n_all = 0
    for d in sorted(glob.glob(os.path.join(energy(), "*"))):
        tag = os.path.basename(d)
        if not any(tag.startswith(m) for m in ENERGY_SSA):
            continue
        nets = glob.glob(os.path.join(d, "net", "*.net"))
        xmls = glob.glob(os.path.join(d, "*.xml"))
        if not nets or not xmls:
            continue
        n_all += 1
        try:
            r = net_check.check(xmls[0], nets[0], by_value=True)
        except Exception as e:
            r = {"status": "error: " + str(e).strip().splitlines()[-1][:200]}
        n_ok += r["status"] == "ok"
        say("      %-46s %s%s" % (tag, r["status"], "" if r["status"] in ("ok",) or not r["status"] == "FAIL" else
                                   "  missing %d extra %d wrong %d new %d obs %d local %d" % tuple(r.get(k, 0) for k in
                                   ("n_missing", "n_extra", "n_wrong", "n_new", "n_obs_bad", "n_local_wrong"))))
    say("      %d of %d exact" % (n_ok, n_all))
    say("   b. identity")
    part1(say, models=ENERGY)
    say("   c. the GPU against bngsim")
    cmd = [sys.executable, os.path.join(HERE, "ssa_check.py"), "--energy", "--gpu", "--walkers", "16000", "--ref", "4000"] + ENERGY_SSA
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    for line in (p.stdout + p.stderr).splitlines():
        if line.strip() and "Warning" not in line:
            say("   " + line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="1234")
    ap.add_argument("--out", default="results_feature_check.txt")
    args = ap.parse_args()
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass
    say = nbm.Tee(os.path.join(RESULTS, args.out))
    import rbe
    say("Feature checks. %s. rbe %s (features %s)" % (time.strftime("%Y-%m-%d %H:%M"), getattr(rbe, "__version__", None) or __import__("importlib.metadata").metadata.version("rbe"), getattr(rbe, "FEATURES", 0)))
    for k, fn in (("1", part1), ("2", part2), ("3", part3), ("4", part4)):
        if k in args.parts:
            t0 = time.perf_counter()
            try:
                fn(say)
            except Exception:
                say("  part %s FAILED: %s" % (k, traceback.format_exc().strip()[-800:]))
            say("   (part %s: %.0f s)" % (k, time.perf_counter() - t0))
    say("Finished %s." % time.strftime("%Y-%m-%d %H:%M"))
    return 0


if __name__ == "__main__":
    with np.errstate(over="ignore", invalid="ignore"):
        sys.exit(main())
