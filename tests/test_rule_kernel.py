"""The rule-level kernel's rate constants (per-rule extra shift) and its incremental rate table (rules "incr")."""
import os, subprocess, sys
import numpy as np
import numba as nb
import pytest

import ezgillespz as gg
from ezgillespz import rule_kernel as rk
from ezgillespz.species_kernel import _mulhi, U, U1, UZERO


def _model(name="egfr"):
    rm = rk.RuleModel.load(os.path.join(gg.MODELS_DIR, "rules"), name)
    m = rm.net
    tau = 300.0 / m.propensities(m.x0)[0].sum()
    rk.choose_scale(rm, tau, 6)
    return rm, tau


def _krate():
    env = {"U": U, "U1": U1, "UZERO": UZERO, "mulhi": nb.njit(_mulhi)}
    exec(rk.KRATE_SRC, env)
    return nb.njit(env["krate"])


def test_krate_is_the_exactly_rounded_shifted_product():
    krate = _krate()
    rng = np.random.default_rng(7)
    for _ in range(3000):
        sh = int(rng.integers(0, 64))
        k = int(rng.integers(1, 1 << 63)) >> int(rng.integers(0, 60))
        a = int(rng.integers(0, 1 << 62)) >> int(rng.integers(0, 62))
        got = int(krate(U(a), U(max(k, 1)), sh))
        p = a * max(k, 1)
        want = p if sh == 0 else (p + (1 << (sh - 1))) >> sh
        if sh and want == 0 and a:
            want = 1                                    # a nonzero count never gets a zero rate
        assert got == want & ((1 << 64) - 1), (a, k, sh)


def test_small_rate_constants_are_kept_precise():
    """BCR's smallest constant (1e-10) on the scale its largest rate allows: rounded by 13% as a plain constant, kept
    within RATE_TOL with a per-rule shift. RK_RATE_TOL=off gives the plain constants back exactly."""
    rm, _ = _model("bcr")
    bits = rm.scale_bits
    K, S, L, rnd = rk.rule_constants(rm.k_eff, bits, tol=float("inf"))
    assert (S == 0).all() and (K == np.rint(rm.k_eff * 2.0 ** bits)).all() and rnd > 0.05
    assert rm.rate_rounding < 1e-6 and (rm.shift > 0).any()
    exact = rm.K.astype(float) / 2.0 ** (bits + rm.shift) / rm.k_eff
    assert np.abs(exact - 1).max() < 1e-6
    for r in range(rm.R):                              # the limit keeps the rule's rate below 2^62
        assert ((int(rm.L[r]) * int(rm.K[r])) >> int(rm.shift[r])) < 1 << 62


def test_rate_tolerance_off_restores_the_plain_constants():
    code = ("import os, numpy as np, ezgillespz as gg; from ezgillespz import rule_kernel as rk; "
            "rm = rk.RuleModel.load(os.path.join(gg.MODELS_DIR, 'rules'), 'bcr'); rm.set_scale(35); "
            "assert (rm.shift == 0).all() and (rm.K == np.rint(rm.k_eff * 2.0 ** 35)).all(); print('ok')")
    env = dict(os.environ, RK_RATE_TOL="off")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


@pytest.mark.parametrize("species", ["scan", "bitmap"])
def test_incremental_rates_equal_recomputed_rates(species):
    """rules "incr" keeps each rule's rate and a sum per block of rules, updating only the rules an event touched: the
    same rule is chosen from the same random number, so every walker matches "generated" and "table" exactly."""
    rm, tau = _model("egfr")
    assert (rm.shift > 0).any()                        # the shifted-rate path is exercised too
    m = rm.net
    X = np.tile(m.x0, (32, 1)).astype(np.int32)
    out = {r: rk.CpuEngineR(rm, m.ns, rules=r, species=species).segment(X.copy(), 3, tau, 1) for r in ("generated", "table", "incr")}
    ref = out["generated"]
    assert ref["flag"] is None and ref["events"].sum() > 0
    for r in ("table", "incr"):
        assert out[r]["flag"] is None
        assert (out[r]["X"] == ref["X"]).all() and (out[r]["events"] == ref["events"]).all(), r


def _both(name="egfr"):
    """The same rule-derived model loaded by each of the two rule-level kernels (ezgillespz.rule_kernel and its copy
    ezgillespz.nf.rule_kernel), each scaled by its own choose_scale."""
    from ezgillespz.nf import rule_kernel as nrk
    out = {}
    for mod in (rk, nrk):
        rm = mod.RuleModel.load(os.path.join(gg.MODELS_DIR, "rules"), name)
        m = rm.net
        tau = 300.0 / m.propensities(m.x0)[0].sum()
        mod.choose_scale(rm, tau, 6)
        out[mod] = (rm, tau)
    (a, ta), (b, tb) = out.values()
    assert ta == tb and a.scale_bits == b.scale_bits
    assert (a.K == b.K).all() and (a.shift == b.shift).all() and (a.L == b.L).all()
    return out


@pytest.mark.parametrize("rules,species", [("generated", "scan"), ("incr", "bitmap")])
def test_the_two_rule_kernels_agree(rules, species):
    """INVARIANTS A10: the two copies of the rule-level kernel (KNOWN_ISSUES #23) give the same walkers, event for event,
    from the same seeds, so a fix to one that is missing from the other shows here."""
    runs = {}
    for mod, (rm, tau) in _both().items():
        X = np.tile(rm.net.x0, (32, 1)).astype(np.int32)
        runs[mod] = mod.CpuEngineR(rm, rm.net.ns, rules=rules, species=species).segment(X, 3, tau, 1)
    a, b = runs.values()
    assert a["flag"] is None and b["flag"] is None and a["events"].sum() > 0
    assert (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all()


def _have_cuda():
    if os.environ.get("NUMBA_ENABLE_CUDASIM") == "1":
        return False
    try:
        from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda
        return CUDA_IMPORT_ERROR is None and bool(cuda.is_available())
    except Exception:
        return False


@pytest.mark.skipif(not _have_cuda(), reason="no CUDA GPU")
def test_the_two_rule_kernels_agree_on_the_gpu():
    """A10 on the GPU: both copies' GPU engines equal each other and the CPU engine, walker for walker."""
    runs = {}
    for mod, (rm, tau) in _both().items():
        X = np.tile(rm.net.x0, (256, 1)).astype(np.int32)
        for dev, Eng in (("cpu", mod.CpuEngineR), ("gpu", mod.GpuEngineR)):
            runs[mod, dev] = Eng(rm, rm.net.ns, rules="incr", species="scan").segment(X.copy(), 5, tau, 1)
    ref = runs[rk, "cpu"]
    assert ref["flag"] is None and ref["events"].sum() > 0
    for k, o in runs.items():
        assert o["flag"] is None and (o["X"] == ref["X"]).all() and (o["events"] == ref["events"]).all(), k


def test_incremental_rates_memory():
    rm, _ = _model("egfr")
    assert rk.cum_columns("incr", rm.R) == rm.R + (rm.R + rk.INCR_BLOCK - 1) // rk.INCR_BLOCK
    e = rk.CpuEngineR(rm, 64, rules="incr")
    g = rk.CpuEngineR(rm, 64, rules="generated")
    assert e.bytes_per_walker() - g.bytes_per_walker() == rk.cum_columns("incr", rm.R) * 8
