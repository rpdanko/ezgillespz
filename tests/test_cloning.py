"""ezgillespz.cloning: cloning (population dynamics) of the medium entropy production on the generated walker.

The walker with the EP accumulator is the package's generated walker plus lines marked '# ep' (C0); the integer
increment is ln a_j(x) / a_rev(j)(x + nu_j) (C1); the integer exp is correctly rounded (C4); on a three-state driven
cycle the SCGF matches the exact Perron eigenvalue of the tilted generator; GPU = CPU through propagation (C2) and the
whole cloning loop (C3) where there is a CUDA GPU. CloneCurrent (cloning 2): a reaction current with integer weights per
channel, same accumulator and resampling.
"""
import math
import warnings

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import cloning as cl
from ezgillespz import codegen_kernel as cg

try:
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda as _cuda
    HAVE_CUDA = CUDA_IMPORT_ERROR is None and bool(_cuda.is_available())
except Exception:
    HAVE_CUDA = False
from ezgillespz import _metal
HAVE_METAL = _metal.is_available()
HAVE_GPU = HAVE_CUDA or HAVE_METAL
SIM = __import__("os").environ.get("NUMBA_ENABLE_CUDASIM") == "1"

# a three-state driven cycle A -> B -> C -> A (one molecule): every reaction has its reverse
CYCLE = """begin species
    1 A 1
    2 B 0
    3 C 0
end species
begin reactions
    1 1 2 2.0
    2 2 1 1.0
    3 2 3 2.0
    4 3 2 1.0
    5 3 1 2.0
    6 1 3 1.0
end reactions
"""


def schlogl2_net(beta=15.0, Omega=3.0, hop=1.0, x0=(5, 5)):
    """Two-voxel Schlogl (delta 23, kappa1 9, kappa2 1, one hop channel per direction): reversible mass action."""
    kb, k2, k3 = beta * Omega, 9.0 / Omega, 1.0 / Omega ** 2
    rx = []
    for v in (1, 2):
        rx += ["0 %d %r" % (v, kb), "%d 0 %r" % (v, 23.0), "%d,%d %d,%d,%d %r" % (v, v, v, v, v, k2),
               "%d,%d,%d %d,%d %r" % (v, v, v, v, v, k3)]
    rx += ["1 2 %r" % hop, "2 1 %r" % hop]
    return ("begin species\n    1 X0 %d\n    2 X1 %d\nend species\nbegin reactions\n%s\nend reactions\n"
            % (x0[0], x0[1], "\n".join("    %d %s" % (i + 1, r) for i, r in enumerate(rx))))


def _cycle():
    m = gg.NetModel(CYCLE, "cycle3")
    cl.choose_bits(m, 4)
    return m


def _schlogl():
    m = gg.NetModel(schlogl2_net(), "S1")
    cl.choose_bits(m, 300)
    return m


def exact_theta(m, s):
    """The largest eigenvalue of the tilted generator of a one-molecule network (states = species), at the fixed-point
    rate constants the walker simulates."""
    K = m.K.astype(np.float64) * 2.0 ** -m.scale_bits
    rev = cl.pair_reverses(m)
    L = np.zeros((m.ns, m.ns))
    for j in range(m.nr):
        x, y = m.reactants[j][0], m.products[j][0]
        L[y, x] += K[j] * math.exp(s * math.log(K[j] / K[rev[j]]))
        L[x, x] -= K[j]
    return float(max(np.linalg.eigvals(L).real))


@pytest.mark.parametrize("make", [_cycle, _schlogl])
def test_ep_walker_is_the_package_walker_plus_ep_lines(make):
    m = make()
    rev = cl.pair_reverses(m)
    C = cl.ep_literals(m, rev)
    src = cl.walker_source_ep(m, rev, C)
    assert "# ep" in src
    assert cl.strip_ep(src) == cg.walker_source(m, "stored")


def test_irreversible_network_refused():
    irr = gg.NetModel("begin species\n 1 A 5\n 2 B 0\nend species\nbegin reactions\n 1 1 2 1.0\n 2 2 0 0.5\n"
                      " 3 0 2 0.1\nend reactions\n")
    with pytest.raises(ValueError, match="no reverse"):
        cl.pair_reverses(irr)


def test_scale_must_be_set_first():
    with pytest.raises(ValueError, match="scale"):
        cl.CloneEP(gg.NetModel(CYCLE, "cycle3"))


def test_integer_increment_is_the_log_ratio_of_propensities():
    m = _schlogl()
    rev = cl.pair_reverses(m)
    C = cl.ep_literals(m, rev)
    rng = np.random.default_rng(2)
    worst = 0.0
    for _ in range(200):
        x = rng.integers(3, 400, m.ns)
        a = m.propensities(x)[0]
        for j in range(m.nr):
            y = x.copy()
            for p in range(m.sp[j], m.sp[j + 1]):
                y[m.si[p]] += m.sv[p]
            v = cl.ep_increment_host(m, rev, C, j, x) / cl.Q32
            worst = max(worst, abs(v - math.log(a[j] / m.propensities(y)[0][rev[j]])))
    assert worst < 1e-8


def test_integer_exp_is_correctly_rounded():
    from decimal import Decimal, getcontext
    getcontext().prec = 40
    B = np.int64(42)
    dm = cl.dmax_for(42)
    for d in np.r_[0.0, np.random.default_rng(1).uniform(0, 31, 500)]:
        di = int(d * 2 ** 32)
        w = int(cl._iexp_cpu(np.int64(di), B, dm))
        exact = (Decimal(-di) / Decimal(2 ** 32)).exp() * Decimal(2 ** 42)
        assert abs(Decimal(w) - exact) <= Decimal("0.500001")


def test_spread_summary_arithmetic():
    th = np.array([1.0, 1.2, 0.8, 1.0])
    sm = cl.spread_summary(th, T=10.0, Nc=100)
    V = float(np.var(th, ddof=1))
    assert sm["theta_hat"] == pytest.approx(1.0)
    assert sm["var"] == pytest.approx(V)
    assert sm["se"] == pytest.approx(math.sqrt(V / 4))
    assert sm["bias_hat"] == pytest.approx(-5.0 * V)
    assert sm["Q"] == pytest.approx(100.0 * 100 * V)
    assert sm["se_var"] == pytest.approx(V * math.sqrt(2.0 / 3))
    assert sm["bias_limited"] is bool(abs(-5.0 * V) > math.sqrt(V / 4))
    r = cl.spread_summary(th, 10.0, 100, theta_ref=0.9)
    assert r["bias"] == pytest.approx(0.1) and r["z"] == pytest.approx(0.1 / sm["se"])
    assert r["z_id"] == pytest.approx(cl.delta_identity_z(0.1, sm["se"], V, 4, 10.0))
    one = cl.spread_summary([1.0], 10.0, 100)
    assert math.isnan(one["var"]) and one["bias_limited"] is None


def test_run_returns_the_summary_and_no_correction_by_default():
    m = _cycle()
    c = cl.CloneEP(m, "cpu")
    X0 = np.tile(m.x0, (2 * 256, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = c.run(X0, -0.5, 256, 2, 1.0, 0.01, seed=5)
        rc = c.run(X0, -0.5, 256, 2, 1.0, 0.01, seed=5, corrected=True)
    for k in ("theta_hat", "se", "var", "se_var", "bias_hat", "Q", "bias_limited"):
        assert k in r["summary"]
    assert "theta_corrected" not in r
    assert rc["theta_corrected"] == pytest.approx(rc["summary"]["theta_hat"] - rc["summary"]["bias_hat"])
    assert (rc["lnZ"] == r["lnZ"]).all()                       # corrected= changes nothing in the run itself
    with pytest.warns(RuntimeWarning, match="R = 1"):
        c.run(np.tile(m.x0, (256, 1)), -0.5, 256, 1, 1.0, 0.01, seed=5)


def test_s_zero_gives_ln_z_zero():
    m = _cycle()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = cl.CloneEP(m, "cpu").run(np.tile(m.x0, (2 * 512, 1)), 0.0, 512, 2, 1.0, 0.01, seed=11)
    assert np.abs(r["lnZ"]).max() < 1e-9


def test_propagation_is_the_package_generated_engine():
    m = _schlogl()
    X0 = np.random.default_rng(3).integers(2, 25, size=(512, 2))
    o = cl.CloneEP(m, "cpu").propagate(X0, 7, 0.05)
    p = cg.CpuEngineG(m).segment(X0, 7, 0.05)
    assert (o["X"] == p["X"]).all() and (o["events"] == p["events"]).all()


@pytest.mark.parametrize("s", [-0.5, 0.3])
def test_scgf_of_a_driven_cycle_matches_the_exact_eigenvalue(s):
    """Boundary-corrected estimate (ln Z_T - ln Z_{T/2}) / (T/2) against the Perron eigenvalue; Gallavotti-Cohen
    theta(s) = theta(-1 - s) holds for the exact value."""
    m = _cycle()
    T, Nc, R = 8.0, 1024, 8
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = cl.CloneEP(m, "cpu").run(np.tile(m.x0, (Nc * R, 1)), s, Nc, R, T, 0.01, seed=3)
    th = (r["lnZ"] - r["lnZ_half"]) / (T / 2)
    ex = exact_theta(m, s)
    assert exact_theta(m, -1 - s) == pytest.approx(ex, abs=1e-12)
    assert abs(th.mean() - ex) <= 4 * th.std(ddof=1) / math.sqrt(R) + 2e-3
    assert not r["overflow"]


@pytest.mark.skipif(not HAVE_GPU, reason="no CUDA or Metal GPU")
def test_gpu_propagation_equals_cpu_and_the_package_engine():
    m = _schlogl()
    n = 64 if SIM else 4096
    X0 = np.random.default_rng(3).integers(2, 25, size=(n, 2))
    oc = cl.CloneEP(m, "cpu").propagate(X0, 7, 0.05)
    og = cl.CloneEP(m, "gpu").propagate(X0, 7, 0.05)
    for k in ("X", "S", "events", "sigma"):
        assert (oc[k] == og[k]).all(), k
    if HAVE_CUDA:
        pg = cg.GpuEngineG(m).segment(X0, 7, 0.05)
        assert (og["X"] == pg["X"]).all() and (og["events"] == pg["events"]).all()


@pytest.mark.skipif(not HAVE_GPU or SIM, reason="no CUDA or Metal GPU (the CUDA resampling kernels close over the cuda module, "
                                                    "which Numba's simulator does not patch)")
@pytest.mark.parametrize("s", [-0.9, -0.3])
def test_gpu_cloning_loop_equals_cpu_bit_for_bit(s):
    m = _schlogl()
    Nc, R, T = 4096, 2, 1.0
    Xs = np.random.default_rng(4).integers(2, 25, size=(Nc * R, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rc = cl.CloneEP(m, "cpu").run(Xs, s, Nc, R, T, 0.005, 11)
        rg = cl.CloneEP(m, "gpu").run(Xs, s, Nc, R, T, 0.005, 11)
    assert not rc["overflow"] and not rg["overflow"]
    for k in ("X", "LMK", "STK", "lnZ"):
        assert (rc[k] == rg[k]).all(), k


# ----------------------------------------------------------------------------- CloneCurrent (cloning 2)
J0_RING = [1, -1, 0, 0, 1, -1, 0, 0, 0, 0]          # net current of 0 <-> X summed over the two voxels


def _delta_total(m):
    return [int(sum(m.sv[p] for p in range(m.sp[j], m.sp[j + 1]))) for j in range(m.nr)]


@pytest.mark.parametrize("ep", [False, True])
def test_current_walker_is_the_package_walker_plus_ep_lines(ep):
    m = _schlogl()
    c = cl.CloneCurrent(m, weights=J0_RING, ep=ep)
    assert cl.strip_ep(c.src) == cg.walker_source(m, "stored")


def test_current_ep_mode_is_clone_ep():
    """ep=True with no weights: CloneEP's source, propagation and cloning run, bit for bit."""
    m = _schlogl()
    e, c = cl.CloneEP(m, "cpu"), cl.CloneCurrent(m, ep=True)
    rev = cl.pair_reverses(m)
    assert c.src == cl.walker_source_ep(m, rev, cl.ep_literals(m, rev))
    X0 = np.random.default_rng(3).integers(2, 25, size=(512, 2))
    pa, pb = e.propagate(X0, 7, 0.05), c.propagate(X0, 7, 0.05)
    for k in ("X", "S", "events", "sigma"):
        assert (pa[k] == pb[k]).all(), k
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ra = e.run(np.tile(m.x0, (2 * 256, 1)), -0.5, 256, 2, 0.5, 0.01, seed=5)
        rb = c.run(np.tile(m.x0, (2 * 256, 1)), -0.5, 256, 2, 0.5, 0.01, seed=5)
    for k in ("X", "LMK", "STK", "lnZ"):
        assert (ra[k] == rb[k]).all(), k


def test_current_accumulator_is_the_host_replay():
    """weights = each channel's change of the total count: the accumulator is sum X(t) - sum X(0), walker by walker."""
    m = _schlogl()
    c = cl.CloneCurrent(m, weights=_delta_total(m))
    X0 = np.random.default_rng(5).integers(0, 30, size=(1024, 2))
    o = c.propagate(X0, 9, 0.2)
    assert ((o["sigma"] & ((1 << 32) - 1)) == 0).all()
    assert ((o["sigma"] >> 32) == o["X"].astype(np.int64).sum(1) - X0.sum(1)).all()
    assert (o["X"] == cg.CpuEngineG(m).segment(X0, 9, 0.2)["X"]).all()


def test_current_accepts_irreversible_networks_and_refuses_bad_weights():
    m = gg.NetModel("begin species\n 1 A 5\n 2 B 0\nend species\nbegin reactions\n 1 1 2 1.0\n 2 2 0 0.5\n"
                    " 3 0 1 2.0\nend reactions\n")
    m.set_scale(40)
    o = cl.CloneCurrent(m, weights=[0, 1, 0]).propagate(np.full((64, 2), 3), 1, 1.0)
    assert (o["sigma"] >= 0).all()
    with pytest.raises(ValueError):
        cl.CloneCurrent(m, ep=True)
    with pytest.raises(ValueError):
        cl.CloneCurrent(m, weights=[0.5, 0, 0])
    with pytest.raises(ValueError):
        cl.CloneCurrent(m, weights=[1, 0])


def exact_theta_current(m, w, s):
    """Perron root of the current-tilted generator of a one-molecule network (states = species)."""
    K = m.K.astype(np.float64) * 2.0 ** -m.scale_bits
    L = np.zeros((m.ns, m.ns))
    for j in range(m.nr):
        x, y = m.reactants[j][0], m.products[j][0]
        L[y, x] += K[j] * math.exp(s * w[j])
        L[x, x] -= K[j]
    return float(max(np.linalg.eigvals(L).real))


@pytest.mark.parametrize("s", [-0.5, 0.3])
def test_current_scgf_of_a_driven_cycle_matches_the_exact_eigenvalue(s):
    """The cycle's net current (clockwise +1, counter-clockwise -1): boundary-corrected estimate vs the Perron root."""
    m = _cycle()
    w = [1, -1, 1, -1, 1, -1]
    T, Nc, R = 8.0, 1024, 8
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = cl.CloneCurrent(m, weights=w).run(np.tile(m.x0, (Nc * R, 1)), s, Nc, R, T, 0.01, seed=3)
    th = (r["lnZ"] - r["lnZ_half"]) / (T / 2)
    ex = exact_theta_current(m, w, s)
    assert abs(th.mean() - ex) <= 4 * th.std(ddof=1) / math.sqrt(R) + 2e-3
    assert not r["overflow"]


@pytest.mark.skipif(not HAVE_GPU or SIM, reason="no CUDA or Metal GPU (the CUDA resampling kernels close over the cuda module, "
                                                    "which Numba's simulator does not patch)")
@pytest.mark.parametrize("s", [-0.05, 0.1])
def test_gpu_current_cloning_loop_equals_cpu_bit_for_bit(s):
    m = _schlogl()
    Nc, R, T = 4096, 2, 1.0
    Xs = np.random.default_rng(8).integers(2, 25, size=(Nc * R, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rc = cl.CloneCurrent(m, weights=J0_RING, device="cpu").run(Xs, s, Nc, R, T, 0.005, 13)
        rg = cl.CloneCurrent(m, weights=J0_RING, device="gpu").run(Xs, s, Nc, R, T, 0.005, 13)
    assert not rc["overflow"] and not rg["overflow"]
    for k in ("X", "LMK", "STK", "lnZ"):
        assert (rc[k] == rg[k]).all(), k
