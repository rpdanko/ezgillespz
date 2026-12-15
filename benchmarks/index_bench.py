"""
Does Numba's handling of negative array indices slow the compact kernel, and by how much on each device?

The compact kernel is timed as it is and with every array index cast to unsigned (kernel_variant.py), on the
CPU (all threads) and on the GPU, from the same evolved ensembles with the same seeds. The two versions must
give identical results.

Background: the kernel's event loop was translated to C in the cloud; C ran 22-26% less time per event on one
CPU core, and the version with unsigned indices matched C. This script measures the same change on this machine.

Run:  python index_bench.py      (writes results_index.txt)
"""
import argparse, math, os, sys, time, traceback, warnings
os.environ.setdefault("NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS", "0")
import numpy as np
import numba as nb
from _paths import ROOT, RESULTS
from ezgillespz import network as nbm
from ezgillespz import species_kernel as sk
from ezgillespz import compact_kernel as ck
from ezgillespz import kernel_variant as kv

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="exmisa,Motivating_example,metapop_sir_100,fceri_ji,egfr_net,multisite_phos,fceri_gamma,fceri_ji_fn")
    ap.add_argument("--devices", default="cpu,gpu")
    ap.add_argument("--walkers-cpu", type=int, default=16000)
    ap.add_argument("--walkers-gpu", type=int, default=64000)
    ap.add_argument("--events", type=float, default=5000.0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "results_index.txt"))
    args = ap.parse_args()
    say = nbm.Tee(args.out)
    devices = [d for d in args.devices.split(",") if d]
    if "gpu" in devices:
        from numba import cuda
        try:
            ok = cuda.is_available()
        except Exception:
            ok = False
        if ok:
            idx, names = nbm.pick_device(args.gpu)
            say("GPU %d: %s" % (idx, names[idx]))
        else:
            devices.remove("gpu"); say("No GPU found: CPU only")
    if args.threads:
        nb.set_num_threads(args.threads)
    say("CPU threads: %d. Million events per second, best of 3; evolved ensembles, about %.0f events per walker." % (nb.get_num_threads(), 60 if args.smoke else args.events))
    cku = kv.make()
    target = 60.0 if args.smoke else args.events
    pre = 2 if args.smoke else 20
    nwalk = {"cpu": 256 if args.smoke else args.walkers_cpu, "gpu": 64 if args.smoke else args.walkers_gpu}
    failures = []
    for name in args.models.split(","):
        try:
            m = nbm.NetModel(open(os.path.join(MODELS, name + ".net")).read(), name)
            pilot = (lambda m_: ck.CpuEngine5(m_, ck.capacity_for(m_.ns, m_.ns))) if m.has_functions else (lambda m_: sk.CpuEngine3(m_, 6))
            tau = target / m.propensities(m.x0)[0].sum()
            for _ in range(6):
                peak, evm = nbm.choose_scale(m, tau, 5, pilot)
                if evm <= 0 or 0.7 <= evm / target <= 1.4:
                    break
                tau *= target / evm
            nbm.choose_scale(m, (pre + 2) * tau, 5, pilot)
            pool = pilot(m).segment(np.tile(m.x0, (256, 1)), 41, pre * tau, 4)["X"]
            cap = ck.capacity_for(int((pool > 0).sum(1).max()), m.ns, 3.0)
            say("\n=== %s: %d species, %d reactions%s" % (name, m.ns, m.nr, ", %d with functional rates" % int((m.rfun >= 0).sum()) if m.has_functions else ""))
            for device in devices:
                n = nwalk[device]
                X = pool[np.arange(n) % len(pool)]
                gpu = device == "gpu"
                engs = {"old": ck.GpuEngine5(m, cap, layout="rows", unsigned=False) if gpu else ck.CpuEngine5(m, cap, unsigned=False),      # as it was: signed indices
                        "new": cku.GpuEngine5(m, cap, layout="rows", unsigned=False) if gpu else cku.CpuEngine5(m, cap)}
                for e in engs.values():
                    e.segment(X[:256], 3, tau / 20, 1)
                chunks = 1                                  # both versions run with the same split into launches (a walker's clock restarts at each launch)
                if gpu:
                    o = engs["old"].segment(X, 60, tau / 20, 1)
                    chunks = max(2, int(math.ceil(3.0 * o["seconds"] * 20)))
                best, last = {"old": 0.0, "new": 0.0}, {}
                for rnd in range(3):
                    for label in ("old", "new"):
                        o = engs[label].segment(X, 61, tau, chunks)
                        if o["flag"] is not None:
                            raise RuntimeError("kernel flag %r" % o["flag"])
                        best[label] = max(best[label], o["events"].sum() / o["seconds"] / 1e6); last[label] = o
                same = bool((last["old"]["X"] == last["new"]["X"]).all() and (last["old"]["events"] == last["new"]["events"]).all())
                extra = ""
                if gpu:                                     # the new kernel on the GPU against the CPU, same seeds
                    oc = cku.CpuEngine5(m, cap).segment(X[:256], 71, tau, 2); og = engs["new"].segment(X[:256], 71, tau, 2)
                    gc = bool((oc["X"] == og["X"]).all() and (oc["events"] == og["events"]).all())
                    extra = "; GPU = CPU with the new kernel: %s" % gc
                    same = same and gc
                if not same:
                    failures.append("%s %s" % (name, device))
                say("    %-4s %6d walkers: as is %8.1f | unsigned indices %8.1f (%+.0f%%) | identical results: %s%s"
                    % (device.upper(), n, best["old"], best["new"], 100 * (best["new"] / best["old"] - 1), same, extra))
        except Exception:
            say("    FAILED: %s" % traceback.format_exc().strip().splitlines()[-1]); failures.append(name)
    say("\n%s" % ("Every comparison gave identical results." if not failures else "PROBLEMS: " + "; ".join(failures)))
    say("Wrote %s" % args.out)
    return 1 if failures else 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    try:
        with np.errstate(over="ignore"):
            code = main()
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        with open(os.path.join(RESULTS, "error_log.txt"), "w") as f:
            f.write(tb)
        print("The run stopped with an error; the message above was saved to error_log.txt")
        code = 1
    sys.exit(code)
