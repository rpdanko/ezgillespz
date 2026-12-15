"""ezgillespz.rdme: exact answers of the reaction-diffusion master equation on the CPU, and identity of the walkers
across tree layouts, count widths and the GPU engines (GPU tests skip without CUDA; on the CUDA simulator they run
small)."""
import math
import os

import numpy as np
import pytest

from ezgillespz import rdme

SIM = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
try:
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda as _cuda

    HAVE_CUDA = CUDA_IMPORT_ERROR is None and bool(_cuda.is_available())
except Exception:
    HAVE_CUDA = False
from ezgillespz import _metal
HAVE_METAL = _metal.is_available()
HAVE_GPU = HAVE_CUDA or HAVE_METAL
gpu = pytest.mark.skipif(not HAVE_GPU, reason="no CUDA or Metal GPU")

I64, F64 = np.int64, np.float64
N = 1 << 14                                     # walkers for the exact-answer tests (fixed seeds: deterministic)
SP, D2, RX = ["A", "B"], {"A": 1.0, "B": 0.05}, [([], ["A"], 0.2), (["A", "A"], ["B"], 0.01), (["A", "B"], ["B"], 0.02), (["B"], [], 0.1)]


def _zok(z, limit=4.5):
    """No |z| above 4.5, and the mean of z^2 within 4 of its standard errors (sqrt(2/m) for m independent z-scores)
    of 1. The z-scores of neighbouring voxels are correlated, so this is looser than it looks."""
    z = np.asarray(z, F64).ravel()
    rms, mx = math.sqrt(float(np.mean(z * z))), float(np.abs(z).max())
    top = math.sqrt(1.0 + 4.0 * math.sqrt(2.0 / len(z)))
    assert mx <= limit and rms <= top, "max |z| %.2f, rms %.2f (limit %.2f) over %d z-scores" % (mx, rms, top, len(z))


def _zmean(X, mu, var):
    return (X.mean(0) - mu) / np.sqrt(np.maximum(var, 1e-300) / len(X))


# ----------------------------------------------------------------------------- exact answers (CPU)
@pytest.mark.parametrize("shape,Np,D", [((32,), 50, 1.0), ((8, 8), 40, 0.5)])
def test_diffusion_is_multinomial(shape, Np, D):
    """N molecules from one voxel walk independently: occupancies are multinomial with p(t) = e_0 exp(t D L).
    Means and variances at three times; molecules conserved in every walker."""
    lat = rdme.Lattice(shape)
    x0 = np.zeros((lat.V, 1), I64); x0[0, 0] = Np
    times = [0.5, 2.0, 8.0]
    e = rdme.LatticeEngine(lat, ["A"], {"A": D}, [])
    e.choose_scale(x0, times[-1])
    snaps = e.run(x0, N, times, seed=3)
    L = lat.generator()
    for k, t in enumerate(times):
        p = rdme.expm(L * D * t)[0]
        X = snaps[k][:, :, 0].astype(F64)
        assert (X.sum(1) == Np).all()
        vex = Np * p * (1 - p)
        mu4 = Np * p * (1 - p) * (1 + 3 * (Np - 2) * p * (1 - p))
        zv = (X.var(0, ddof=1) - vex) / np.sqrt(np.maximum(mu4 - vex ** 2, 1e-300) / N)
        keep = N * Np * p >= 20
        _zok(np.concatenate([_zmean(X, Np * p, vex)[keep], zv[keep]]))


def test_linear_reaction_diffusion_is_product_poisson():
    """Production in the left half of a 12x12 lattice, degradation, diffusion, from empty: product-Poisson at every
    time, with means from the exact linear ODE (variance = mean, no covariance between neighbours)."""
    lat = rdme.Lattice((12, 12))
    birth = np.array([2.0 if np.unravel_index(v, lat.shape)[1] < 6 else 0.0 for v in range(lat.V)])
    hop, death = 0.8, 0.3
    x0 = np.stack([(birth > 0).astype(I64), np.zeros(lat.V, I64)], 1)
    times = [0.5, 2.0, 6.0]
    e = rdme.LatticeEngine(lat, ["G", "A"], {"A": hop}, [(["G"], ["G", "A"], 2.0), (["A"], [], death)])
    e.choose_scale(x0, times[-1])
    snaps = e.run(x0, N, times, seed=5)
    for k, t in enumerate(times):
        mu = rdme.linear_means(lat, hop, birth, death, np.zeros(lat.V), t)
        X = snaps[k][:, :, 1].astype(F64)
        zv = (X.var(0, ddof=1) - mu) / np.sqrt(np.maximum(mu + 2 * mu * mu, 1e-300) / N)
        pairs = [(u, lat.neighbors[u][0]) for u in range(0, lat.V, 7)]
        zc = np.array([np.cov(X[:, a], X[:, b])[0, 1] / math.sqrt(max(mu[a] * mu[b], 1e-300) / N) for a, b in pairs])
        ok_v = N * mu >= 20
        # a covariance's z-score is normal only when co-occurrences are many: N mu_a mu_b >= 20 (at one expected
        # co-occurrence a single one gives z ~ 5)
        ok_c = np.array([N * mu[a] * mu[b] >= 20 for a, b in pairs])
        _zok(np.concatenate([_zmean(X, mu, mu)[ok_v], zv[ok_v], zc[ok_c]]))


def _exact_cme(e, x0, T):
    """The exact distribution at T of the engine's own law (rates K / 2^bits, hops KH / 2^bits per direction) by
    enumeration and uniformization: means and variances of every (voxel, species) count."""
    V, S = e.lat.V, e.S
    f = 2.0 ** -e.bits
    moves = []                                          # (rate function, change) per transition kind
    for v in range(V):
        for j, (rs, ps, _) in enumerate(e.reactions):
            ch = np.zeros(V * S, I64)
            for s in rs:
                ch[v * S + s] -= 1
            for s in ps:
                ch[v * S + s] += 1
            moves.append((v, rs, e.K[j] * f, ch, None))
        for s in range(S):
            if e.KH[s] > 0:
                for w in e.lat.neighbors[v]:
                    ch = np.zeros(V * S, I64); ch[v * S + s] -= 1; ch[w * S + s] += 1
                    moves.append((v, [s], e.KH[s] * f, ch, "hop"))

    def prop(x, mv):
        v, rs, k, ch, kind = mv
        h, prev, m = 1.0, None, 0
        for s in sorted(rs):
            m = m + 1 if s == prev else 0
            prev = s
            h *= max(int(x[v * S + s]) - m, 0)
        return k * h

    start = np.asarray(x0, I64).ravel()
    index, states, src, dst, rate = {tuple(start): 0}, [start], [], [], []
    q = 0
    while q < len(states):
        x = states[q]
        for mv in moves:
            a = prop(x, mv)
            if a > 0:
                y = tuple(x + mv[3])
                if y not in index:
                    index[y] = len(states); states.append(np.array(y, I64))
                src.append(q); dst.append(index[y]); rate.append(a)
        q += 1
    n = len(states)
    src, dst, rate = np.array(src), np.array(dst), np.array(rate)
    out = np.bincount(src, rate, n)
    lam = out.max() * 1.05
    p = np.zeros(n); p[0] = 1.0
    acc = np.zeros(n)
    w = math.exp(-lam * T); k = 0
    while True:                                          # p(T) = sum_k Poisson(k; lam T) p0 P^k
        acc += w * p
        if k > lam * T and w < 1e-17:
            break
        p = p * (1 - out / lam) + np.bincount(dst, p[src] * rate / lam, n)
        k += 1
        w *= lam * T / k
    Xs = np.array(states, F64)
    mu = acc @ Xs
    return mu, acc @ Xs ** 2 - mu ** 2, n


def test_bimolecular_against_exact_cme():
    """A + B -> C, C -> A + B, A + A -> A on 3 voxels with diffusion, against the exact master equation of the whole
    voxel network (enumerated): every (voxel, species) mean."""
    lat = rdme.Lattice((3,))
    rx = [(["A", "B"], ["C"], 1.0), (["C"], ["A", "B"], 0.5), (["A", "A"], ["A"], 0.3)]
    x0 = np.zeros((3, 3), I64); x0[0, 0] = 3; x0[2, 1] = 3
    T = 1.5
    e = rdme.LatticeEngine(lat, ["A", "B", "C"], {"A": 0.7, "B": 0.4, "C": 0.2}, rx)
    e.choose_scale(x0, T)
    X = e.run(x0, N, [T], seed=7)[0].reshape(N, -1).astype(F64)
    mu, var, n_states = _exact_cme(e, x0, T)
    assert n_states > 100
    keep = var > 0
    _zok(_zmean(X, mu, var)[keep])
    assert np.array_equal(X[:, ~keep].mean(0), mu[~keep])          # counts that cannot move stay put


def test_hop_masks_against_masked_generator():
    """A domain mask (an obstacle in an 8x8 lattice) and a one-way mask: pure diffusion stays multinomial with p(t)
    from the masked generator; molecules never enter the obstacle."""
    lat = rdme.Lattice((8, 8))
    dom = np.ones(lat.V, bool); dom[[27, 28, 35, 36]] = False                      # a 2x2 obstacle in the middle
    oneway = lambda v, w: not (v % 8 == 3 and w % 8 == 4)                          # no hop from column 3 to column 4
    for masks in ({"A": dom}, {"A": oneway}):
        x0 = np.zeros((lat.V, 1), I64); x0[9, 0] = 30
        e = rdme.LatticeEngine(lat, ["A"], {"A": 0.6}, [], masks=masks)
        e.choose_scale(x0, 4.0)
        X = e.run(x0, N, [4.0], seed=13)[0][:, :, 0].astype(F64)
        p = rdme.expm(e.generator(0) * 0.6 * 4.0)[9]
        vex = 30 * p * (1 - p)
        keep = N * 30 * p >= 20
        _zok(_zmean(X, 30 * p, vex)[keep])
        if masks is not None and "A" in masks and not callable(masks["A"]):
            assert X[:, ~dom].sum() == 0


def test_voxel_network_route_agrees():
    """RDME (the voxel network on the compact kernel) against the exact means of linear reaction-diffusion."""
    lat = rdme.Lattice((8,))
    x0 = np.zeros((lat.V, 1), I64)
    sim = rdme.RDME(lat, ["A"], {"A": 0.5}, [([], ["A"], 0.4), (["A"], [], 0.2)])
    X = sim.run(x0, 4096, [3.0], seed=2)[0][:, :, 0].astype(F64)
    mu = rdme.linear_means(lat, 0.5, np.full(lat.V, 0.4), 0.2, np.zeros(lat.V), 3.0)
    _zok(_zmean(X, mu, mu))


# ----------------------------------------------------------------------------- identity (CPU)
def test_same_walkers_any_leaf_size_and_count_width():
    """Voxels per tree leaf B = 1, 2, 4, 16, all, with 16- and 32-bit counts: the same walkers (states, events,
    seeds) at two snapshots."""
    lat = rdme.Lattice((12, 10), periodic=True)
    x0 = np.zeros((lat.V, 2), I64); x0[:, 0] = 2
    ref = rdme.LatticeEngine(lat, SP, D2, RX, leaf=1, counts="i32")
    ref.choose_scale(x0, 2.0)
    R = ref.run(x0, 1024, [1.0, 2.0], seed=11)
    for B in (2, 4, 16, 128):
        for cnt in ("u16", "i32"):
            e = rdme.LatticeEngine(lat, SP, D2, RX, leaf=B, counts=cnt)
            e.set_scale(ref.bits)
            out = e.run(x0, 1024, [1.0, 2.0], seed=11)
            assert all(np.array_equal(a, b) for a, b in zip(out, R)), (B, cnt)
            assert np.array_equal(e.last_events, ref.last_events) and np.array_equal(e.last_seeds, ref.last_seeds), (B, cnt)


def test_16bit_overflow_reruns_at_32_bits():
    """Counts that pass 65535: the 16-bit run flags and is repeated at 32 bits, identical to a 32-bit run."""
    lat = rdme.Lattice((2,))
    x0 = np.array([[62000], [60000]], I64)
    rx = [([], ["A"], 4000.0), (["A"], [], 0.001)]
    a = rdme.LatticeEngine(lat, ["A"], {"A": 0.01}, rx, counts="i32"); a.choose_scale(x0, 1.5)
    A = a.run(x0, 64, [0.5, 1.5], seed=3)
    b = rdme.LatticeEngine(lat, ["A"], {"A": 0.01}, rx, counts="auto"); b.set_scale(a.bits)
    B = b.run(x0, 64, [0.5, 1.5], seed=3)
    assert int(A[-1].max()) > 65535
    assert all(np.array_equal(p, q) for p, q in zip(A, B)) and np.array_equal(a.last_events, b.last_events)
    assert b.last_counts == "i32" and getattr(b, "reruns", 0) == 1


# ----------------------------------------------------------------------------- fixed-point rate constants (CPU)
def _schlogl(Omega, beta=15.0):
    return [([], ["X"], beta * Omega), (["X"], [], 23.0), (["X", "X"], ["X", "X", "X"], 9.0 / Omega),
            (["X", "X", "X"], ["X", "X"], 1.0 / Omega ** 2)]


def test_rounded_rate_constant_is_flagged():
    """A constant with k 2^bits < 1e5 at the chosen scale, not exact in binary, is rounded by more than RATE_TOL: the
    engine would simulate round(k 2^bits) / 2^bits. set_scale reports it (rate_errors, rate_rounding) and warns, or
    raises with rounding="raise". K itself is unchanged: round(k 2^bits). (rate_shift=False: the default shifts it,
    test_flagged_constant_is_shifted_by_default.)"""
    lat = rdme.Lattice((16,))
    rx = [([], ["A"], 500.0), (["A"], [], 0.5), (["A", "A", "A"], ["A", "A"], 1.0 / 3e8)]
    x0 = np.full((lat.V, 1), 1000, I64)
    with pytest.warns(rdme.RateRoundingWarning, match=r"A \+ A \+ A -> A \+ A"):
        e = rdme.LatticeEngine(lat, ["A"], {"A": 1.0}, rx, rate_shift=False)
        bits = e.choose_scale(x0, 0.2)
    x = rx[2][2] * 2.0 ** bits
    assert x < 1e5 and e.K[2] == round(x)
    assert e.rate_errors[0][0] == "A + A + A -> A + A" and e.rate_rounding == pytest.approx(abs(round(x) / x - 1), rel=1e-12)
    assert e.rate_rounding > rdme.RATE_TOL
    with pytest.raises(rdme.RateRoundingError):
        rdme.LatticeEngine(lat, ["A"], {"A": 1.0}, rx, rounding="raise", rate_shift=False).set_scale(bits)


def test_schlogl_omega_800_rounding_flagged_omega_1024_exact():
    """The RDME rounding trap: 3X -> 2X at 1/Omega^2, Omega 800, scale 2^30 -> 1677.72 rounded
    to 1678, +1.66e-4, flagged. Omega 1024: every constant exact in binary, nothing flagged."""
    lat = rdme.Lattice((8,))
    e = rdme.LatticeEngine(lat, ["X"], {"X": 10.0}, _schlogl(800), rate_shift=False)
    with pytest.warns(rdme.RateRoundingWarning):
        e.set_scale(30)
    name, k, K, err = e.rate_errors[0]
    assert name == "X + X + X -> X + X" and K == 1678 and err == pytest.approx(1.659e-4, abs=1e-7)
    e = rdme.LatticeEngine(lat, ["X"], {"X": 10.0}, _schlogl(1024), rounding="raise")
    e.set_scale(30)
    assert e.rate_rounding == 0.0


def test_krate_is_the_exactly_rounded_shifted_product():
    """krate(a, K, s) = round(a K / 2^s), half up, from the exact 128-bit product; never 0 for a > 0."""
    import numba as nb
    kr = rdme.engine.krate_function(nb.njit)
    rng = np.random.default_rng(14)
    for _ in range(20000):
        s = int(rng.integers(1, 64)); K = int(rng.integers(1, 1 << int(rng.integers(1, 64))))
        a = int(rng.integers(0, max(1, min((1 << 62), (((1 << 64) - 1) << s) // K)) + 1))
        want = (a * K + (1 << (s - 1))) >> s
        assert int(kr(np.uint64(a), np.uint64(K), s)) == (1 if want == 0 and a > 0 else want), (a, K, s)


def test_flagged_constant_is_shifted_by_default():
    """The default (rate_shift, RATE_SHIFT): Omega 800's 3X -> 2X at 2^30 keeps 40 significant bits with its own shift,
    rounded by ~1e-13 instead of 1.66e-4, and nothing warns; a zero-order constant cannot be shifted and still warns."""
    lat = rdme.Lattice((8,))
    e = rdme.LatticeEngine(lat, ["X"], {"X": 10.0}, _schlogl(800), rounding="raise")
    e.set_scale(30)
    assert e.KS == [0, 0, 0, 30] and e.K[3] == round(1.0 / 800 ** 2 * 2.0 ** 60) and e.shifted()
    assert abs(e.K[3] / (1.0 / 800 ** 2 * 2.0 ** 60) - 1) < 1e-12 and e.rate_rounding <= rdme.RATE_TOL
    assert "krate(" in e.source("u16")
    z = rdme.LatticeEngine(lat, ["X"], {}, [([], ["X"], 1677.72 / 2 ** 30), (["X"], [], 1.0)])
    with pytest.warns(rdme.RateRoundingWarning, match="zero-order"):
        z.set_scale(30)
    assert z.KS == [0, 0]


def test_unflagged_models_are_unchanged_by_the_shift():
    """A model with no constant above rate_tol generates the same source with or without rate_shift: same walkers."""
    for lat, sp, D, rx in ((rdme.Lattice((12, 10), periodic=True), SP, D2, RX), (rdme.Lattice((8,)), ["X"], {"X": 10.0}, _schlogl(1024))):
        a = rdme.LatticeEngine(lat, sp, D, rx, rate_shift=True); b = rdme.LatticeEngine(lat, sp, D, rx, rate_shift=False)
        a.set_scale(40); b.set_scale(40)
        assert not a.shifted() and a.K == b.K and a.KH == b.KH
        assert a.source("u16") == b.source("u16") and a.source("i32") == b.source("i32")


def _stationary_bd(k0, k1, k3, nmax=3000):
    n = np.arange(1, nmax + 1, dtype=F64)
    lp = np.concatenate([[0.0], np.cumsum(np.log(k0) - np.log(k1 * n + k3 * n * (n - 1) * (n - 2)))])
    p = np.exp(lp - lp.max()); p /= p.sum()
    x = np.arange(nmax + 1, dtype=F64)
    m = (p * x).sum()
    return m, (p * (x - m) ** 2).sum()


def test_shifted_constant_simulates_the_true_model():
    """One voxel, 0 -> A 1000, A -> 0 1, 3A -> 2A with k3 2^24 = 50.4, at a forced scale 2^24 where the plain constant
    (50) is 0.79 % low. Exact stationary laws (detailed balance): the shifted engine has the TRUE model's mean and
    variance; the plain engine (rate_shift=False) the ROUNDED model's, and not the true one (16 se apart at 2^16 walkers)."""
    k3 = 50.4 / 2 ** 24
    rx = [([], ["A"], 1000.0), (["A"], [], 1.0), (["A", "A", "A"], ["A", "A"], k3)]
    mt, vt = _stationary_bd(1000.0, 1.0, k3)
    mr, vr = _stationary_bd(1000.0, 1.0, 50.0 / 2 ** 24)
    n = 1 << 16
    out = {}
    for sh in (True, False):
        e = rdme.LatticeEngine(rdme.Lattice((1,)), ["A"], {}, rx, rate_shift=sh, rounding="ignore", counts="i32"); e.set_scale(24)
        out[sh] = e.run(np.full((1, 1), int(round(mt)), I64), n, [2.0], seed=21)[-1][:, 0, 0].astype(F64)
    se = math.sqrt(vt / n)
    assert abs(out[True].mean() - mt) < 4 * se and abs(out[True].var() / vt - 1) < 4 * math.sqrt(2.0 / n) * 1.5
    assert abs(out[False].mean() - mr) < 4 * se and abs(out[False].mean() - mt) > 8 * se


def test_shifted_hop_constant_simulates_the_true_model():
    """Two voxels, 900 / 100 molecules, D 2^6 = 50.4 at a forced scale 2^6 (plain 50): E and Var of voxel 1 at
    t = 1 / (2 D) in closed form (independent molecules). Shifted = true; plain = rounded, and not true."""
    D = 50.4 / 64
    t = 1.0 / (2 * D)

    def exact(Dv):
        e2 = math.exp(-2 * Dv * t); p, q = (1 - e2) / 2, (1 + e2) / 2
        return 900 * p + 100 * q, 900 * p * (1 - p) + 100 * q * (1 - q)
    (mt, vt), (mr, vr) = exact(D), exact(50.0 / 64)
    n = 1 << 16
    out = {}
    for sh in (True, False):
        e = rdme.LatticeEngine(rdme.Lattice((2,)), ["A"], {"A": D}, [], rate_shift=sh, rounding="ignore"); e.set_scale(6)
        S = e.run(np.array([[900], [100]], I64), n, [t], seed=22)[-1]
        assert (S.sum(axis=(1, 2)) == 1000).all()
        out[sh] = S[:, 1, 0].astype(F64)
    se = math.sqrt(vt / n)
    assert abs(out[True].mean() - mt) < 4 * se and abs(out[True].var() / vt - 1) < 4 * math.sqrt(2.0 / n) * 1.5
    assert abs(out[False].mean() - mr) < 4 * se and abs(out[False].mean() - mt) > 8 * se


# ----------------------------------------------------------------------------- GPU = CPU
@gpu
@pytest.mark.parametrize("layout", ["rows", "cols"])
@pytest.mark.parametrize("cnt", ["u16", "i32"])
def test_gpu_lattice_engine_equals_cpu(layout, cnt):
    lat = rdme.Lattice((16, 16), periodic=True) if not SIM else rdme.Lattice((4, 4), periodic=True)
    n, times = (4096, [2.0, 4.0]) if not SIM else (8, [0.2, 0.4])
    x0 = np.zeros((lat.V, 2), I64); x0[:, 0] = 1
    c = rdme.LatticeEngine(lat, SP, D2, RX, device="cpu"); c.choose_scale(x0, times[-1])
    ref = c.run(x0, n, times, seed=11)
    g = rdme.LatticeEngine(lat, SP, D2, RX, device="gpu", layout=layout, counts=cnt); g.set_scale(c.bits)
    out = g.run(x0, n, times, seed=11)
    assert all(np.array_equal(a, b) for a, b in zip(out, ref))
    assert np.array_equal(g.last_events, c.last_events) and np.array_equal(g.last_seeds, c.last_seeds)


@pytest.fixture(scope="module")
def warp_functions():
    if SIM:
        from ezgillespz.nf import coop_rule_kernel as crk
        crk.install_simulator_warp_functions()


_WARP_CASES = [((4, 4), True, 1024), ((16, 16), True, 1024), ((40, 40), False, 256)] if not SIM else [((4, 4), True, 2), ((33, 33), False, 1)]


@gpu
@pytest.mark.parametrize("shape,periodic,n", _WARP_CASES)
def test_warp_engine_equals_cpu_every_group_size(warp_functions, shape, periodic, n):
    """Every group size G (and 32-bit counts) gives the CPU lattice engine's walkers, on trees of 1, 2 and 3 levels."""
    lat = rdme.Lattice(shape, periodic=periodic)
    x0 = np.zeros((lat.V, 2), I64); x0[:, 0] = 2
    times = [1.0, 2.0] if not SIM else ([0.1, 0.2] if lat.V < 1000 else [0.005, 0.01])
    cpu = rdme.LatticeEngine(lat, SP, D2, RX, device="cpu"); cpu.choose_scale(x0, 2.0)
    ref = cpu.run(x0, n, times, seed=11)
    runs = [(G, "u16") for G in ((4, 8, 16, 32) if not SIM else (4, 8))] + [(16 if not SIM else 8, "i32")]
    for G, cnt in runs:
        w = rdme.WarpLatticeEngine(lat, SP, D2, RX, G=G, tpb=32 if SIM else 128, counts=cnt); w.set_scale(cpu.bits)
        out = w.run(x0, n, times, seed=11)
        assert all(np.array_equal(a, b) for a, b in zip(out, ref)), (G, cnt)
        assert np.array_equal(w.last_events, cpu.last_events) and np.array_equal(w.last_seeds, cpu.last_seeds), (G, cnt)


@gpu
def test_warp_engine_overflow_rerun(warp_functions):
    lat = rdme.Lattice((2,))
    x0 = np.array([[65500], [65400]], I64)
    rx = [([], ["A"], 100.0), (["A"], [], 1e-6)]
    n = 64 if not SIM else 2
    cpu = rdme.LatticeEngine(lat, ["A"], {"A": 1e-5}, rx, counts="i32"); cpu.choose_scale(x0, 1.5)
    ref = cpu.run(x0, n, [0.5, 1.5], seed=3)
    w = rdme.WarpLatticeEngine(lat, ["A"], {"A": 1e-5}, rx, G=8, tpb=32 if SIM else 128); w.set_scale(cpu.bits)
    out = w.run(x0, n, [0.5, 1.5], seed=3)
    assert int(ref[-1].max()) > 65535
    assert all(np.array_equal(a, b) for a, b in zip(out, ref)) and np.array_equal(w.last_events, cpu.last_events)
    assert w.last_counts == "i32" and getattr(w, "reruns", 0) == 1


@gpu
def test_gpu_engines_with_shifted_constants_equal_cpu(warp_functions):
    """A shifted reaction (Schlogl Omega 800, 3X -> 2X) and a shifted hop: the device krate gives the CPU's walkers, thread
    engine (both layouts, both count widths) and warp engine."""
    cases = [(rdme.Lattice((8 if SIM else 32,)), ["X"], {"X": 10.0}, _schlogl(800), 30, [0.0003, 0.0006] if SIM else [0.01, 0.02]),
             (rdme.Lattice((4, 4) if SIM else (8, 8), periodic=True), ["A", "B"], {"A": 50.4 / 2 ** 20, "B": 0.25},
              [([], ["A"], 4.0), (["A", "A"], ["B"], 0.01), (["B"], [], 0.5)], 20, [0.2, 0.4] if SIM else [5.0, 10.0])]
    n = 8 if SIM else 2048
    for lat, sp, D, rx, bits, times in cases:
        x0 = np.full((lat.V, len(sp)), 30, I64)
        if sp == ["X"]:
            x0[: lat.V // 2, 0] = 880; x0[lat.V // 2:, 0] = 480
        c = rdme.LatticeEngine(lat, sp, D, rx, rounding="ignore"); c.set_scale(bits)
        assert c.shifted()
        ref = c.run(x0, n, times, seed=17)
        engines = [rdme.LatticeEngine(lat, sp, D, rx, device="gpu", layout=lay, counts=cnt, rounding="ignore")
                   for lay in ("rows", "cols") for cnt in ("u16", "i32")]
        engines.append(rdme.WarpLatticeEngine(lat, sp, D, rx, G=8, tpb=32 if SIM else 128, rounding="ignore"))
        for g in engines:
            g.set_scale(bits)
            out = g.run(x0, n, times, seed=17)
            assert all(np.array_equal(a, b) for a, b in zip(out, ref)) and np.array_equal(g.last_events, c.last_events)
