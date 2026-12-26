"""
Does single precision change the ExMISA switching rate?  (the paper's section on single precision; recorded result
results/archive_review_2026-11/results_exmisa_flip_rate.txt)

The manuscript shows that the single-precision ("f32lattice") reaction choice fires ExMISA's slowest reactions (loss of
a gene's self-activation, rate constant fa = 1e-5) up to 25.5 % too often, while means and P(A>B) agree within |z| < 2.
This script measures a biological readout set by those slow reactions: the rate at which a cell flips between the two
stable states of the switch, with the same kernels and the same random numbers.

PRE-REGISTERED (fixed 27 Nov 2026, before any run of this script but the --smoke test; T raised 5,000 -> 20,000 after the smoke, from the smoke's firing rates, before any reading)
  Kernels   the package's own benchmark kernels, benchmarks/ssa_bench.py at package main (git hash in the header),
            unchanged: f64 (reference), int64 (64-bit fixed point), f32fine, f32lattice (the manuscript's "single
            precision"); built with make_gpu_kernel(model, arith, "branch"); model = ssa_bench.EXMISA_NET, sbml
            semantics, reactions reordered smallest-mean-propensity first exactly as ssa_bench does.
  Walkers   1,000,000, drawn (rng 12345, as ssa_bench's precision run) from ensemble_iter40.npy (WEBNG iteration 40)
            and sorted by total rate, as ssa_bench's sample(). Same walkers, same seeds for every kernel.
  Run       T = 20,000 time units in checkpoints of DT = 10 (2,000 launches); the walkers' random-number states stay
            on the device for the whole run, so every kernel consumes the same random numbers.
  States    at each checkpoint a walker is in core A if GeneA_10 = 1 and GeneB_10 = 0 (A self-activated, B not),
            core B if GeneB_10 = 1 and GeneA_10 = 0; otherwise (both or neither activated) in no core.
  Flip      a walker flips when it is in a core different from the last core it was in (core-to-core, any path
            through "no core"). The first core a walker enters is not a flip. A->B and B->A counted apart.
  Rate      flips per walker per unit time = total flips / (walkers x T); SE from the per-walker flip counts
            (walkers are independent).
  Tests     primary: f32lattice vs f64, PAIRED z on the per-walker difference of flip counts (same walkers, same random
            numbers), for all flips and per direction; also the unpaired z (two independent SEs, conservative).
            Controls: (c1) f64 against f64 with other seeds (seed 2027 instead of 2026): unpaired |z| < 3 required;
            (c2) int64 against f64, paired |z| < 3 required (the fixed point fires every reaction as f64 does).
            Result: f32lattice differs from f64 if paired |z| >= 3 on all flips or on either direction.
  VERDICT   PASS if both controls hold (the measurement is valid); the line then states whether f32lattice changes
            the flip rate, its ratio to f64 with a 95 % CI and the paired z. FAIL if a control fails.

Also reported (not tested): firings per reaction over the run, the occupation of the four gene-activation
configurations at the end, events, GPU seconds per kernel.

Run:  python exmisa_flip_rate.py          (GPU; ~30-40 min on an RTX 5070 Ti; writes results_exmisa_flip_rate.txt/.json)
      python exmisa_flip_rate.py --smoke  (2,000 walkers, T = 50: tests the script only)
"""
import argparse, json, os, platform, subprocess, sys, time
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common

HERE, PKG = _common.RESULTS, _common.ROOT
import numpy as np
import numba as nb
from numba import cuda
import ssa_bench as sb                      # the package benchmark, unchanged

GA10, GB10 = 2, 5                           # species indices of GeneA_10, GeneB_10 in EXMISA_NET


def git_hash(path):
    try:
        h = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip()
        d = subprocess.run(["git", "-C", path, "status", "--porcelain", "benchmarks/ssa_bench.py"],
                           capture_output=True, text=True, timeout=20).stdout.strip()
        return h + (" (ssa_bench.py modified!)" if d else "")
    except Exception as e:
        return "unknown (%r)" % e


def core(X):
    a, b = X[:, GA10] == 1, X[:, GB10] == 1
    c = np.zeros(len(X), np.int8)
    c[a & ~b] = 1
    c[b & ~a] = -1
    return c


def run_kernel(kern, X0, seed, T, DT, nr, tpb=128):
    n = len(X0)
    dX = cuda.to_device(np.ascontiguousarray(X0, dtype=np.int32))
    dS = cuda.to_device(sb.seeds_for(n, seed))
    dEV = cuda.to_device(np.zeros(n, np.int64))
    dC = cuda.to_device(np.zeros((n, nr), np.int32))
    dCT = cuda.to_device(np.zeros((n, nr), np.int32))
    blocks = (n + tpb - 1) // tpb
    last = core(X0)
    fab = np.zeros(n, np.int32); fba = np.zeros(n, np.int32)
    steps = int(round(T / DT)); tg = 0.0; tmax = 0.0
    for k in range(steps):
        cuda.synchronize(); t0 = time.perf_counter()
        kern[blocks, tpb](dX, dS, dEV, dC, dCT, DT)
        cuda.synchronize(); dt = time.perf_counter() - t0
        tg += dt; tmax = max(tmax, dt)
        c = core(dX.copy_to_host())
        ab = (last == 1) & (c == -1); ba = (last == -1) & (c == 1)
        fab += ab; fba += ba
        m = c != 0
        last[m] = c[m]
    X = dX.copy_to_host(); ev = dEV.copy_to_host(); cnt = dCT.copy_to_host().sum(0, dtype=np.int64)
    return dict(X=X, ev=ev, cnt=cnt, fab=fab, fba=fba, gpu_s=tg, max_launch_s=tmax)


def rate(f, T):
    f = f.astype(np.float64)
    return f.mean() / T, f.std(ddof=1) / np.sqrt(len(f)) / T


def paired(fa, fb, T):
    d = fa.astype(np.float64) - fb.astype(np.float64)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return (d.mean() / se) if se > 0 else 0.0


def unpaired(fa, fb, T):
    ra, sa = rate(fa, T); rb, sbb = rate(fb, T)
    s = np.hypot(sa, sbb)
    return (ra - rb) / s if s > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walkers", type=int, default=1_000_000)
    ap.add_argument("--T", type=float, default=20000.0)
    ap.add_argument("--DT", type=float, default=10.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results_exmisa_flip_rate.json"))
    a = ap.parse_args()
    if a.smoke:
        a.walkers, a.T, a.DT = 2000, 50.0, 5.0
        a.out = os.path.join(HERE, "results_exmisa_flip_rate_smoke.json")
    say = sb.Tee(os.path.splitext(a.out)[0] + ".txt")
    model = sb.Model(sb.EXMISA_NET, "sbml", 1.0e5)
    ens = np.load(os.path.join(PKG, "data", "ensemble_iter40.npy")).astype(np.int32)
    model.reorder(np.argsort(model.propensities(ens).mean(0) + 1e-12 * np.array(model.rates), kind="stable"))
    rng = np.random.default_rng(12345)
    X0 = ens[rng.integers(0, len(ens), a.walkers)]
    X0 = X0[np.argsort(model.total_rate(X0), kind="stable")]
    dev = cuda.get_current_device()
    pk = git_hash(PKG)
    say("# exmisa_flip_rate.py | package %s benchmarks/ssa_bench.py kernels, unchanged" % pk)
    say("# GPU %s | %s | python %s numba %s numpy %s | %s" % (dev.name.decode() if isinstance(dev.name, bytes) else dev.name,
        platform.platform(), sys.version.split()[0], nb.__version__, np.__version__, time.strftime("%Y-%m-%d %H:%M:%S")))
    say("# model ExMISA (ssa_bench.EXMISA_NET, 8 species, 16 reactions, sbml); fixed point 2^%d" % model.scale_bits)
    say("# %d walkers from ensemble_iter40.npy, T = %g in %d checkpoints of %g; seed 2026 (control: f64 with seed 2027)"
        % (a.walkers, a.T, int(round(a.T / a.DT)), a.DT))
    say("# flip = change of last core (A: GeneA_10=1 & GeneB_10=0; B: the reverse), pre-registered in the docstring")
    c0 = core(X0)
    say("start: core A %.4f, core B %.4f, no core %.4f" % ((c0 == 1).mean(), (c0 == -1).mean(), (c0 == 0).mean()))

    t0 = time.perf_counter()
    K = {ar: sb.make_gpu_kernel(model, ar, "branch", count=True) for ar in sb.ARITHS}
    for ar in sb.ARITHS:
        run_kernel(K[ar], X0[:64], 1, 0.5, 0.5, model.nr)
    say("compiled %d kernels in %.1f s" % (len(K), time.perf_counter() - t0))

    runs = {}
    order = [("f64", 2026), ("int64", 2026), ("f32fine", 2026), ("f32lattice", 2026), ("f64", 2027)]
    for ar, seed in order:
        name = ar if seed == 2026 else "%s_seed%d" % (ar, seed)
        r = run_kernel(K[ar], X0, seed, a.T, a.DT, model.nr)
        if (r["ev"] < 0).any():
            raise RuntimeError("fixed-point total rate left its safe range in " + name)
        runs[name] = r
        say("%-16s %.2f billion events, GPU %.1f s (longest launch %.3f s), flips A->B %d, B->A %d"
            % (name, r["ev"].sum() / 1e9, r["gpu_s"], r["max_launch_s"], r["fab"].sum(), r["fba"].sum()))

    T = a.T
    say("\nFlip rate per walker per unit time (x1e-6), with SE; ratio to f64; paired / unpaired z against f64")
    say("%-16s %22s %22s %22s %8s %8s %8s %8s" % ("kernel", "all", "A->B", "B->A", "ratio", "z_pair", "z_unp", "zAB/zBA"))
    ref = runs["f64"]
    out = {"package": pk, "walkers": a.walkers, "T": T, "DT": a.DT, "runs": {}}
    for name, r in runs.items():
        fall = r["fab"] + r["fba"]
        ra, sa = rate(fall, T); rab, sab = rate(r["fab"], T); rba, sba = rate(r["fba"], T)
        rr, _ = rate(ref["fab"] + ref["fba"], T)
        zp = paired(fall, ref["fab"] + ref["fba"], T) if name != "f64" else 0.0
        zu = unpaired(fall, ref["fab"] + ref["fba"], T) if name != "f64" else 0.0
        zab = paired(r["fab"], ref["fab"], T) if name != "f64" else 0.0
        zba = paired(r["fba"], ref["fba"], T) if name != "f64" else 0.0
        say("%-16s %12.4f +- %7.4f %12.4f +- %7.4f %12.4f +- %7.4f %8.4f %8.2f %8.2f %4.1f/%4.1f"
            % (name, ra * 1e6, sa * 1e6, rab * 1e6, sab * 1e6, rba * 1e6, sba * 1e6, ra / rr, zp, zu, zab, zba))
        cf = core(r["X"])
        out["runs"][name] = {"flips_AB": int(r["fab"].sum()), "flips_BA": int(r["fba"].sum()),
                             "rate": ra, "se": sa, "rate_AB": rab, "se_AB": sab, "rate_BA": rba, "se_BA": sba,
                             "ratio_to_f64": ra / rr, "z_paired": zp, "z_unpaired": zu, "z_paired_AB": zab,
                             "z_paired_BA": zba, "events": int(r["ev"].sum()), "gpu_s": r["gpu_s"],
                             "counts": [int(x) for x in r["cnt"]],
                             "end_core_A": float((cf == 1).mean()), "end_core_B": float((cf == -1).mean()),
                             "same_end_state_as_f64": float((r["X"] == ref["X"]).all(1).mean())}

    say("\nFirings per reaction over the run, ratio to f64 (reactions in the kernels' order)")
    say("%-34s %9s %14s " % ("reaction", "rate", "f64") + " ".join("%14s" % n for n in runs if n != "f64"))
    for j in range(model.nr):
        say("%-34s %9.3g %14d " % (model.labels[j][:34], model.rates[j], ref["cnt"][j])
            + " ".join("%14.5f" % (runs[n]["cnt"][j] / max(ref["cnt"][j], 1)) for n in runs if n != "f64"))
    say("end: " + ", ".join("%s core A %.4f B %.4f" % (n, v["end_core_A"], v["end_core_B"]) for n, v in out["runs"].items()))

    R = out["runs"]
    c1 = abs(R["f64_seed2027"]["z_unpaired"]) < 3
    c2 = abs(R["int64"]["z_paired"]) < 3
    f = R["f32lattice"]
    differs = max(abs(f["z_paired"]), abs(f["z_paired_AB"]), abs(f["z_paired_BA"])) >= 3
    lo = f["ratio_to_f64"] - 1.96 * np.hypot(f["se"], R["f64"]["se"]) / R["f64"]["rate"]
    hi = f["ratio_to_f64"] + 1.96 * np.hypot(f["se"], R["f64"]["se"]) / R["f64"]["rate"]
    out["controls"] = {"c1_f64_seeds_unpaired_z": R["f64_seed2027"]["z_unpaired"], "c2_int64_paired_z": R["int64"]["z_paired"]}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    msg = ("f32lattice %s the flip rate: ratio to f64 %.4f (95%% CI %.4f-%.4f; unpaired SEs), paired z %.2f "
           "(A->B %.2f, B->A %.2f); controls f64 seeds z %.2f, int64 paired z %.2f"
           % ("CHANGES" if differs else "does not detectably change", f["ratio_to_f64"], lo, hi, f["z_paired"],
              f["z_paired_AB"], f["z_paired_BA"], R["f64_seed2027"]["z_unpaired"], R["int64"]["z_paired"]))
    if a.smoke:
        say("\nVERDICT: SMOKE (not a reading) - " + msg)
    elif c1 and c2:
        say("\nVERDICT: PASS - " + msg)
    else:
        say("\nVERDICT: FAIL - a control failed (c1 %s, c2 %s): " % (c1, c2) + msg)
        sys.exit(1)


if __name__ == "__main__":
    main()
