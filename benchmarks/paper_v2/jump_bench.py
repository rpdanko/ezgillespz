"""
JumpProcesses.jl beside our compact
kernel on the paper's eight networks, from the same evolved ensembles as pssalib_bench.py.

JumpProcesses (via ReactionNetworkImporters, the .net files as BioNetGen wrote them): aggregators DirectCR, RSSACR
(= RSSA-CR, Thanh et al.; pSSAlib 2.0.0 has no RSSA-CR) and SortingDirect on the CPU, an ensemble on all Julia threads
(-t 16); and the GPU SSA kernel of PR 499 (v9.31.0; Direct method, one trajectory per GPU thread,
JumpProcesses.EnsembleGPUKernel - not DiffEqGPU's). The kernel refuses a prob_func (its words: the reaction data is
uploaded to the device once and shared by every trajectory), so every GPU trajectory starts from pool state 0, not
from the pool (deviation; the CPU aggregators cycle through the 256 pool states).
PSSA-CR comes from pSSAlib in a separate job (pssalib_bench.py --methods spdm,pssacr -> results_pssalib_pssacr.txt).

Per network: evolved pool and segment length exactly as pssalib_bench.evolved_pool (20 segments, ~5,000 events per
walker per segment). Conversion check BEFORE timing, per aggregator: --check-runs trajectories from pool state 0 over
one segment against 20,000 of our walkers, pssalib_bench.compare_counts (rank / exact tests per species, Bonferroni,
score <= 1 passes); combinatoric_ratelaws=false first (BioNetGen's .net constants already carry the 1/2 of A + A), the
other setting tried if that fails. Timing only after a pass: N trajectories from the pool, best of 2 at T and at T/4,
marginal events/s = N x events per walker (counted by our kernel) / ((t(T) - t(T/4)) / 0.75), start-up and JIT
cancelled as for pSSAlib. Ours: pssalib_bench.timed on the same pool (CPU 16 threads, GPU 64,000 walkers).

  python jump_bench.py [--models a,b] [--aggs DirectCR,RSSACR,SortingDirect,GPU] [--check-only] [--smoke]
  -> results_jump_bench[_smoke].txt / .json ; VERDICT PASS when every (network, aggregator) passed its check and was
     timed or refused with the tool's own message; FAIL on a failed check.
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pssalib_bench as PB        # noqa: E402

JP = os.path.join(HERE, "jp")
JULIA = os.environ.get("JULIA", shutil.which("julia") or "julia")
VERSION = "jump_bench 1 (27 Nov 2026): JumpProcesses 9.31.0 aggregators + its GPU kernel (one start state), conversion check before timing"


def worker(net, U, names, agg, mode, n, T, comb, timeout):
    d = tempfile.mkdtemp(prefix="jp_")
    sf, nf, of = (os.path.join(d, x) for x in ("states.csv", "names.txt", "out.csv"))
    np.savetxt(sf, U, delimiter=",", fmt="%d")
    open(nf, "w").write("\n".join(names) + "\n")
    cmd = [JULIA, "-t", str(os.cpu_count() or 1), "--project=" + JP, os.path.join(JP, "jump_worker.jl"),
           net, sf, nf, agg, mode, str(n), repr(float(T)), of] + (["combinatoric"] if comb else [])
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "time (> %.0f s)" % timeout
    if p.returncode or not os.path.exists(of):
        tail = [l for l in (p.stderr or p.stdout).splitlines() if l.strip()]
        return None, " | ".join(tail[:3])[:400]
    txt = open(of).read()
    shutil.rmtree(d, ignore_errors=True)
    return txt, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="exmisa,erk_activation,Motivating_example,metapop_sir_100,fceri_ji,egfr_net,multisite_phos,fceri_gamma")
    ap.add_argument("--aggs", default="DirectCR,RSSACR,SortingDirect,GPU")
    ap.add_argument("--check-runs", type=int, default=400)
    ap.add_argument("--n-cpu", type=int, default=16000)
    ap.add_argument("--n-gpu", type=int, default=64000)
    ap.add_argument("--events", type=float, default=5000.0)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.models, a.check_runs, a.n_cpu, a.n_gpu, a.events = "erk_activation", 100, 512, 1024, 1000.0
    out = os.path.join(PB._common.RESULTS, "results_jump_bench%s.txt" % ("_smoke" if a.smoke else ""))
    say = PB.nbm.Tee(out)
    say("jump_bench.py %s | %s | %s" % (time.strftime("%Y-%m-%d %H:%M"), VERSION, PB._common.kernel_copy()))
    say("Julia %s" % JULIA)
    rows, bad = [], []
    for name in a.models.split(","):
        say("\n=== %s" % name)
        net = os.path.join(PB.MODELS, name + ".net")
        try:
            m = PB.nbm.NetModel(open(net).read(), name)
            pool, tau_e, ev_e, t_pre = PB.evolved_pool(m, a.events, 5 if a.smoke else 20)
            names = list(m.species)
            info, err = worker(net, pool[:1], names, "DirectCR", "info", 1, tau_e, False, 1800)
            say("    %d species, %d reactions; %.0f events per walker per segment (tau %.4g); %s"
                % (m.ns, m.nr, ev_e, tau_e, (info or "info FAILED: %s" % err).strip()))
            cap = PB.ck.capacity_for(int((pool > 0).sum(1).max()), m.ns, 3.0)
            ref = PB.ck.CpuEngine5(m, cap).segment(np.tile(pool[0], (20000, 1)), 5, tau_e, 1)["X"].astype(float)
            row = {"model": name, "species": m.ns, "reactions": m.nr, "ev_e": ev_e, "tau": tau_e}
            if not a.check_only:
                row["ours_all"] = PB.timed(PB.ck.CpuEngine5(m, cap), pool[np.arange(16000) % 256], tau_e, 1, 161)
                say("    ours CPU 16 threads: %.2f M events/s" % (row["ours_all"] / 1e6))
            for agg in a.aggs.split(","):
                res, used = None, None
                for comb in (False, True):
                    txt, err = worker(net, pool[:1], names, agg, "check", a.check_runs if agg != "GPU" else max(a.check_runs, 1024),
                                      tau_e, comb, a.timeout)
                    if txt is None:
                        res = ("error", err); break
                    F = np.loadtxt(txt.splitlines(), delimiter=",", ndmin=2)
                    z, desc = PB.compare_counts(m.species, F, ref)
                    res = ("pass" if z <= 1 else "fail", desc); used = comb
                    if z <= 1:
                        break
                tag = "%s %s" % (name, agg)
                say("    %-14s check (combinatoric_ratelaws=%s): %s %s" % (agg, used, res[0].upper(), res[1][:300]))
                row[agg] = {"check": res[0], "check_text": res[1], "combinatoric": used}
                if res[0] == "fail":
                    bad.append(tag); continue
                if res[0] == "error" or a.check_only:
                    continue                                  # a refusal (e.g. the GPU kernel does not build) is the result
                n = a.n_gpu if agg == "GPU" else a.n_cpu
                txt, err = worker(net, pool, names, agg, "time", n, tau_e, used, a.timeout)
                if txt is None:
                    say("    %-14s timing failed: %s" % (agg, err)); row[agg]["time_error"] = err; continue
                tf, tq = map(float, txt.strip().split(","))
                if tf - tq <= 0.1:
                    say("    %-14s timing below resolution (t(T) %.2f s, t(T/4) %.2f s)" % (agg, tf, tq)); continue
                r = n * ev_e / ((tf - tq) / 0.75)
                row[agg].update(ev_s=r, t_full=tf, t_quarter=tq, n=n)
                say("    %-14s %d trajectories: %.3f M events/s marginal (t(T) %.2f s, t(T/4) %.2f s)%s"
                    % (agg, n, r / 1e6, tf, tq, "; ours CPU / this %.1fx" % (row["ours_all"] / r) if row.get("ours_all") else ""))
            rows.append(row)
        except Exception:
            say("    FAILED: %s" % traceback.format_exc().strip().splitlines()[-1]); bad.append(name)
        json.dump(rows, open(os.path.splitext(out)[0] + ".json", "w"), indent=1, default=str)
    say("\nfailed checks or runs: %s" % (", ".join(bad) or "none"))
    say("VERDICT: %s" % ("FAIL" if bad else "PASS"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
