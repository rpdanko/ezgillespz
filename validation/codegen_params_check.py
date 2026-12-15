"""Per-walker parameter tables (ezgillespz.codegen_params): identical to the literal generated kernel for every
parameter set, on the CPU and the GPU, and GPU = CPU.  Three parameter sets (the model's own and two perturbations)
side by side in one launch on exmisa and erk_activation.

    windows\\run.bat validation\\codegen_params_check.py        (~1 min; GPU when present)
"""
import sys

import numpy as np

from _paths import ROOT, RESULTS   # noqa: F401
import ezgillespz as gg
from ezgillespz import codegen_kernel as cg
from ezgillespz import codegen_params as cp
from ezgillespz.network import Tee

I32 = np.int32


def check(names=("exmisa", "erk_activation"), n=4096, gpu=True, say=print):
    ok_all = True
    for name in names:
        m = gg.load_net(name)
        tau = gg.prepare(m, target_events=2000)
        rng = np.random.default_rng(5)
        # three parameter sets: the model's own, and two perturbations (x0.5 .. x1.5 per reaction, same scale)
        R = np.vstack([m.rates, m.rates * rng.uniform(0.5, 1.5, m.nr), m.rates * rng.uniform(0.5, 1.5, m.nr)])
        KT = cp.rate_table(m, R)
        X = gg.tile(m.x0, n)
        PI = (np.arange(n) % 3).astype(I32)
        outs = {}
        for dev in ("cpu", "gpu") if gpu else ("cpu",):
            try:
                eng = cp.CpuEngineGP(m, KT) if dev == "cpu" else cp.GpuEngineGP(m, KT)
            except Exception as e:
                say("  %s %s: unavailable (%s)" % (name, dev, e)); continue
            o = eng.segment(X, PI, 11, tau)
            outs[dev] = o
            ok = True
            for p in range(3):                                   # each row against the literal kernel with those constants
                saved = m.rates.copy(); m.rates = R[p]; m.set_scale(m.scale_bits)
                ref = (cg.CpuEngineG(m) if dev == "cpu" else cg.GpuEngineG(m)).segment(X, 11, tau)
                m.rates = saved; m.set_scale(m.scale_bits)
                rows = PI == p
                ok &= bool(np.array_equal(o["X"][rows], ref["X"][rows]) and np.array_equal(o["events"][rows], ref["events"][rows]))
            ok_all &= ok
            say("  %s %s: identical to the literal kernel for every parameter set: %s (%.1f M ev/s)"
                % (name, dev, ok, o["events"].sum() / o["seconds"] / 1e6))
        if "gpu" in outs and "cpu" in outs:
            same = bool(np.array_equal(outs["cpu"]["X"], outs["gpu"]["X"]) and np.array_equal(outs["cpu"]["events"], outs["gpu"]["events"]))
            ok_all &= same
            say("  %s: GPU = CPU: %s" % (name, same))
    return ok_all


if __name__ == "__main__":
    say = Tee(RESULTS + "/codegen_params_check.txt")
    say("codegen_params_check: per-walker parameter tables against the literal generated kernel")
    with np.errstate(over="ignore"):
        ok = check(say=say)
    say("Every check passed." if ok else "PROBLEMS")
    sys.exit(0 if ok else 1)
