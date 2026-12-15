"""Comprehensive tests for R3 per-walker rate tables on the compact kernel (ezgillespz.compact_params).

Covers:
1. Single-row identity against trunk compact_kernel (CPU and GPU).
2. Multi-row mixed-batch identity: n_sets=16 spanning a 10x rate range, N=4,096 interleaved walkers,
   walker-for-walker exact match against 16 separate trunk compact_kernel engines.
3. Edge cases: partner-delta cancellation, zero-rate rows across all 5 reaction arities, functional
   model-level rates, set_table updates (including changing n_sets), chunks, counts, rows, n=0,
   and table_bytes() exactness before and after set_scale().
4. Full ezgillespz.testing.lawfuzz_gate (N=10,000, K0-K3) with both uniform PI and 2-row decoy
   isolation (row 0 = spec / row 1 = 10x decoy, and reversed).
5. Bad-input refusal (ValueError on negative/NaN/Inf rates, out-of-range/bad-dtype PI, underflowing K,
   non-zero functional rate columns, failing pilot preservation) and per-set OVERFLOW isolation.
"""
import os
import tempfile

import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import compact_kernel as ck, compact_params as ckp, network as nw
from ezgillespz.species_kernel import LIMIT, OVERFLOW

SIM = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
try:
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda as _cuda

    HAVE_CUDA = CUDA_IMPORT_ERROR is None and bool(_cuda.is_available())
except Exception:
    HAVE_CUDA = False
from ezgillespz import _metal

HAVE_METAL = _metal.is_available()
gpu_any = pytest.mark.skipif(not (HAVE_CUDA or HAVE_METAL), reason="no CUDA or Metal GPU (or simulator)")


# ----------------------------------------------------------------------------- 1. Single-row identity
@pytest.mark.parametrize("name", ["erk_activation", "exmisa", "egfr_net", "schlogl", "birth_death", "repressilator_fn"])
def test_single_row_identity_cpu(name):
    """Single-row KT = [model.K] with PI = zeros(N) matches trunk compact_kernel bit-for-bit."""
    m = gg.load_net(name)
    tau = gg.prepare(m, target_events=250)
    N = 128
    X = gg.tile(m.x0, N)
    PI = np.zeros(N, np.int32)
    KT = m.K[None, :].copy()

    cap = ck.capacity_for(m.ns, m.ns)
    ref = ck.CpuEngine5(m, cap).segment(X, 17, tau, count=True)
    got = ckp.CpuEngineCP(m, KT, capacity=cap).segment(X, PI, 17, tau, count=True)

    assert ref["flag"] is None and got["flag"] is None
    assert got["consistent"] is True
    assert (got["events"] > 0).all()
    assert np.array_equal(got["X"], ref["X"]), name
    assert np.array_equal(got["events"], ref["events"]), name
    assert np.array_equal(got["max_total"], ref["max_total"]), name
    assert np.array_equal(got["counts"], ref["counts"]), name


@gpu_any
@pytest.mark.parametrize("name", ["erk_activation", "exmisa", "schlogl", "repressilator_fn"])
def test_single_row_identity_gpu(name):
    """GpuEngineCP matches trunk compact_kernel and CpuEngineCP walker-for-walker on single-row KT."""
    m = gg.load_net(name)
    tau = gg.prepare(m, target_events=40 if SIM else 250)
    N = 16 if SIM else 128
    X = gg.tile(m.x0, N)
    PI = np.zeros(N, np.int32)
    KT = m.K[None, :].copy()

    cap = ck.capacity_for(m.ns, m.ns)
    ref = ck.CpuEngine5(m, cap).segment(X, 23, tau, count=True)
    cpu = ckp.CpuEngineCP(m, KT, capacity=cap).segment(X, PI, 23, tau, count=True)
    gpu = ckp.GpuEngineCP(m, KT, capacity=cap).segment(X, PI, 23, tau, count=True)

    assert gpu["flag"] is None
    for k in ("X", "events", "max_total", "counts"):
        assert np.array_equal(gpu[k], ref[k]), (name, k)
        assert np.array_equal(gpu[k], cpu[k]), (name, k)


# ----------------------------------------------------------------------------- 2. Multi-row 16-set 10x identity
def test_multi_row_16_sets_10x_range_identity_cpu():
    """n_sets=16 spanning a 10x range, N=4,096 interleaved walkers: exact match vs 16 trunk compact_kernel engines."""
    m = gg.load_net("erk_activation")
    tau = gg.prepare(m, target_events=250)
    n_sets = 16
    N = 4096
    rng = np.random.default_rng(42)

    # Multipliers spanning a 10x range: 0.2x .. 2.0x across the 16 parameter sets
    scales = np.geomspace(0.2, 2.0, n_sets)
    R = np.vstack([
        m.rates * scales[p] * rng.uniform(0.85, 1.15, m.nr)
        for p in range(n_sets)
    ])
    R[0] = m.rates.copy()

    KT = ckp.scale_for(m, R, tau)
    assert KT.shape == (n_sets, m.nr) and KT.dtype == np.uint64
    X = gg.tile(m.x0, N)
    PI = (np.arange(N) % n_sets).astype(np.int32)

    eng = ckp.CpuEngineCP(m, KT)
    assert eng.rate_table_bytes() == ckp.table_bytes(m, n_sets)
    out = eng.segment(X, PI, 101, tau)
    assert out["flag"] is None and out["consistent"] is True
    assert (out["events"] > 0).all()

    saved = m.rates.copy()
    bits = m.scale_bits
    try:
        for p in range(n_sets):
            m.rates = R[p]
            m.set_scale(bits, rounding="ignore")
            ref = ck.CpuEngine5(m, eng.C).segment(X, 101, tau)
            rows = (PI == p)
            assert rows.sum() == N // n_sets
            assert np.array_equal(out["X"][rows], ref["X"][rows]), f"X mismatch on set {p}"
            assert np.array_equal(out["events"][rows], ref["events"][rows]), f"events mismatch on set {p}"
            assert np.array_equal(out["max_total"][rows], ref["max_total"][rows]), f"max_total mismatch on set {p}"
    finally:
        m.rates = saved
        m.set_scale(bits, rounding="ignore")


@gpu_any
def test_multi_row_16_sets_10x_range_identity_gpu():
    """Mixed-batch 16-set 10x-range GPU = CPU = 16 separate trunk compact_kernel engines."""
    m = gg.load_net("erk_activation")
    tau = gg.prepare(m, target_events=20 if SIM else 200)
    n_sets = 16
    N = 32 if SIM else 4096
    rng = np.random.default_rng(42)
    scales = np.geomspace(0.2, 2.0, n_sets)
    R = np.vstack([m.rates * scales[p] * rng.uniform(0.85, 1.15, m.nr) for p in range(n_sets)])
    R[0] = m.rates.copy()

    KT = ckp.scale_for(m, R, tau)
    X = gg.tile(m.x0, N)
    PI = (np.arange(N) % n_sets).astype(np.int32)

    cpu = ckp.CpuEngineCP(m, KT).segment(X, PI, 101, tau)
    gpu = ckp.GpuEngineCP(m, KT, reuse_workspace=True)
    og = gpu.segment(X, PI, 101, tau)
    assert og["flag"] is None
    assert np.array_equal(og["X"], cpu["X"])
    assert np.array_equal(og["events"], cpu["events"])
    assert np.array_equal(og["max_total"], cpu["max_total"])
    # Second call exercises workspace reuse
    og2 = gpu.segment(X, PI, 102, tau)
    cpu2 = ckp.CpuEngineCP(m, KT).segment(X, PI, 102, tau)
    assert np.array_equal(og2["X"], cpu2["X"])
    assert np.array_equal(og2["events"], cpu2["events"])
    gpu.release()


# ----------------------------------------------------------------------------- 3. Edge cases & invariants
CANCELLATION_AND_ALL_ARITIES_NET = """
begin parameters
    1 k_zero1   1.5
    2 k_zero2   0.5
    3 k_uni_a   0.4
    4 k_homo_a  0.05
    5 k_oa      0.2
    6 k_oc      0.2
    7 k_ac      1.0
    8 k_tri     0.01
    9 k_solo    0.3
end parameters
begin species
    1 O() 10
    2 A() 8
    3 C() 8
    4 D() 5
    5 Solo() 6
end species
begin reactions
    1 0 2 k_zero1
    2 0 3 k_zero2
    3 2 3 k_uni_a
    4 2,2 4 k_homo_a
    5 1,2 1,4 k_oa
    6 1,3 1,4 k_oc
    7 2,4 3,4 k_ac
    8 1,2,3 4,4,4 k_tri
    9 5 0 k_solo
end reactions
"""


def test_partner_delta_cancellation_zero_rates_and_set_table():
    """Tests partner-delta cancellation (k_oa==k_oc in row 0, != in row 1), zeroed rates across all 5 arities
    (including gc_one species Solo), and set_table() changing both values and n_sets without recompiling."""
    m = gg.NetModel(CANCELLATION_AND_ALL_ARITIES_NET, "cancel_all_arities")
    tau = 0.5
    # Row 0: k_oa == k_oc so reaction 7 (A+D -> C+D) has exact zero net delta on owner O
    # Row 1: k_oa != k_oc so reaction 7 has NON-ZERO net delta on owner O
    # Row 2: several channels (zero-order, homo, pair, 3-reactant, and Solo's gc_one channel) set to 0.0
    R = np.array([
        [1.5, 0.5, 0.4, 0.05, 0.2, 0.2, 1.0, 0.01, 0.3],
        [0.5, 1.5, 0.8, 0.02, 0.9, 0.1, 1.2, 0.03, 0.6],
        [0.0, 0.5, 0.4, 0.0,  0.0, 0.3, 0.5, 0.0,  0.0],
    ], dtype=np.float64)
    KT = ckp.scale_for(m, R, tau)
    N = 192
    X = gg.tile(m.x0, N)
    PI = (np.arange(N) % 3).astype(np.int32)

    eng = ckp.CpuEngineCP(m, KT)
    out = eng.segment(X, PI, 31, tau, chunks=2, count=True)
    assert out["flag"] is None and out["consistent"] is True
    # Row 2 turned off Solo's decay (rxn 8) and zero1 (rxn 0) and homo (rxn 3) and k_oa (rxn 4) and k_tri (rxn 7)
    r2 = (PI == 2)
    assert (out["X"][r2, 4] == 6).all()
    assert (out["counts"][r2][:, [0, 3, 4, 7, 8]] == 0).all()

    saved = m.rates.copy()
    bits = m.scale_bits
    try:
        for p in range(3):
            m.rates = R[p]
            m.set_scale(bits, rounding="ignore")
            ref = ck.CpuEngine5(m, eng.C).segment(X, 31, tau, chunks=2, count=True)
            rows = (PI == p)
            assert np.array_equal(out["X"][rows], ref["X"][rows]), p
            assert np.array_equal(out["events"][rows], ref["events"][rows]), p
            assert np.array_equal(out["max_total"][rows], ref["max_total"][rows]), p
            assert np.array_equal(out["counts"][rows], ref["counts"][rows]), p

        # Now update KT via set_table with different n_sets (3 -> 2) and reversed cancellation
        R2 = R[[1, 0]] * 1.25
        KT2 = ckp.rate_table(m, R2)
        eng.set_table(KT2)
        assert eng.rate_table_bytes() == ckp.table_bytes(m, 2)
        PI2 = (np.arange(N) % 2).astype(np.int32)
        out2 = eng.segment(X, PI2, 37, tau)
        assert out2["flag"] is None and out2["consistent"] is True
        for p in range(2):
            m.rates = R2[p]
            m.set_scale(bits, rounding="ignore")
            ref2 = ck.CpuEngine5(m, eng.C).segment(X, 37, tau)
            rows = (PI2 == p)
            assert np.array_equal(out2["X"][rows], ref2["X"][rows]), p
            assert np.array_equal(out2["events"][rows], ref2["events"][rows]), p
    finally:
        m.rates = saved
        m.set_scale(bits, rounding="ignore")


def test_functional_rates_model_level_with_per_walker_constants():
    """Models with functional rates keep functional expressions model-level while varying constant rates per set."""
    m = gg.load_net("repressilator_fn")
    tau = gg.prepare(m, target_events=250)
    rfun = np.asarray(m.rfun)
    assert (rfun >= 0).any() and (rfun < 0).any()

    rng = np.random.default_rng(7)
    R = np.vstack([m.rates, m.rates * 0.6, m.rates * 1.7])
    # Functional reaction columns stay 0
    assert (R[:, rfun >= 0] == 0.0).all()

    KT = ckp.scale_for(m, R, tau)
    N = 192
    X = gg.tile(m.x0, N)
    PI = (np.arange(N) % 3).astype(np.int32)
    eng = ckp.CpuEngineCP(m, KT)
    out = eng.segment(X, PI, 55, tau)
    assert out["flag"] is None and out["consistent"] is True

    saved = m.rates.copy()
    bits = m.scale_bits
    try:
        for p in range(3):
            m.rates = R[p]
            m.set_scale(bits, rounding="ignore")
            ref = ck.CpuEngine5(m, eng.C).segment(X, 55, tau)
            rows = (PI == p)
            assert np.array_equal(out["X"][rows], ref["X"][rows]), p
            assert np.array_equal(out["events"][rows], ref["events"][rows]), p
            assert np.array_equal(out["max_total"][rows], ref["max_total"][rows]), p
    finally:
        m.rates = saved
        m.set_scale(bits, rounding="ignore")

    # Non-zero rate on a functional column must be refused loudly
    R_bad = R.copy()
    fn_col = int(np.flatnonzero(rfun >= 0)[0])
    R_bad[1, fn_col] = 1.0
    with pytest.raises(ValueError, match="functional-rate"):
        ckp.rate_table(m, R_bad)
    with pytest.raises(ValueError, match="functional-rate"):
        ckp.scale_for(m, R_bad, tau)


def test_misc_options_empty_rows_unsigned_sort_and_table_bytes():
    """Verify table_bytes before/after set_scale, n=0 empty batch, rows subset, unsigned=False, sort=True."""
    m = gg.load_net("exmisa")
    # table_bytes works BEFORE set_scale
    tb1 = ckp.table_bytes(m, 1)
    tb8 = ckp.table_bytes(m, 8)
    assert tb8 == 8 * tb1 and tb1 > 0
    assert getattr(m, "scale_bits", None) is None

    tau = gg.prepare(m, target_events=150)
    assert ckp.table_bytes(m, 8) == tb8

    R = np.vstack([m.rates * (0.5 + 0.1 * p) for p in range(8)])
    KT = ckp.scale_for(m, R, tau)
    eng_u = ckp.CpuEngineCP(m, KT, unsigned=True)
    eng_s = ckp.CpuEngineCP(m, KT, unsigned=False)
    assert eng_u.rate_table_bytes() == tb8
    assert eng_u.bytes_per_walker() == ck.CpuEngine5(m, eng_u.C).bytes_per_walker() + 4

    # unsigned=True == unsigned=False bit-for-bit
    X = gg.tile(m.x0, 64)
    PI = (np.arange(64) % 8).astype(np.int32)
    ou = eng_u.segment(X, PI, 9, tau)
    os_ = eng_s.segment(X, PI, 9, tau)
    assert np.array_equal(ou["X"], os_["X"])
    assert np.array_equal(ou["events"], os_["events"])

    # rows argument
    rows_idx = np.array([0, 3, 5, 7], dtype=np.int32)
    orows = eng_u.segment(X[:8], np.array([0, 1, 2, 3], np.int32), 9, tau, rows=rows_idx)
    assert orows["X"].shape == (4, m.ns) and orows["flag"] is None

    # n == 0 empty batch
    o0 = eng_u.segment(np.zeros((0, m.ns), np.int32), np.zeros(0, np.int32), 9, tau)
    assert o0["flag"] is None and o0["X"].shape == (0, m.ns) and len(o0["events"]) == 0

    # sort=True runs cleanly and keeps internal state consistent
    eng_sort = ckp.CpuEngineCP(m, KT, sort=True)
    osort = eng_sort.segment(X, PI, 9, tau)
    assert osort["flag"] is None and osort["consistent"] is True and (osort["events"] > 0).all()


# ----------------------------------------------------------------------------- 4. Full lawfuzz_gate (K0-K3)
def _make_lawfuzz_cp_sampler(mode="uniform"):
    """Build a lawfuzz_gate sampler backed by CpuEngineCP.

    mode:
      - 'uniform':    1-row KT = [m.K], PI = zeros(N)
      - 'decoy_row1': 2-row KT = [m.K, 10*m.K], PI = zeros(N) (row 1 is a 10x decoy)
      - 'decoy_row0': 2-row KT = [10*m.K, m.K], PI = ones(N)  (row 0 is a 10x decoy)
    """
    from ezgillespz.testing import lawfuzz_gate as G

    def sampler(spec, N, seed):
        with tempfile.TemporaryDirectory(prefix="lawfuzz_cp_") as d:
            p = os.path.join(d, spec["name"] + ".net")
            with open(p, "w") as f:
                f.write(G.spec_net(spec))
            m = gg.load_net(p)
        nw.choose_scale(m, spec["T"], 6, rounding="raise")
        if mode == "uniform":
            KT = m.K[None, :].copy()
            PI = np.zeros(N, np.int32)
        elif mode == "decoy_row1":
            # Ensure decoy row fits comfortably below 2^62 while being 10x faster
            decoy_rates = m.rates * 10.0
            KT = ckp.rate_table(m, np.vstack([m.rates, decoy_rates]))
            PI = np.zeros(N, np.int32)
        elif mode == "decoy_row0":
            decoy_rates = m.rates * 10.0
            KT = ckp.rate_table(m, np.vstack([decoy_rates, m.rates]))
            PI = np.ones(N, np.int32)
        else:
            raise ValueError(mode)
        eng = ckp.CpuEngineCP(m, KT)
        X = np.tile(np.asarray(m.x0, np.int32), (N, 1))
        out = np.zeros((N, 2, m.ns), np.int64)
        t_prev = 0.0
        for r, t in enumerate((spec["t1"], spec["t2"])):
            res = eng.segment(X, PI, seed * 2 + r, t - t_prev, 1)
            if (res["events"] < 0).any() or res.get("flag") is not None:
                raise OverflowError("compact_params flagged %s" % (res.get("flag") or "overflow"))
            X = res["X"]
            t_prev = t
            out[:, r, :] = X.astype(np.int64)
        return out

    return sampler


@pytest.mark.parametrize("mode", ["uniform", "decoy_row1", "decoy_row0"])
def test_lawfuzz_gate_cpu_engine_cp(mode):
    """Full lawfuzz_gate (N=10,000, K0-K3) through CpuEngineCP with uniform PI and 2-row decoy isolation."""
    pytest.importorskip("scipy")
    from ezgillespz.testing import lawfuzz_gate as G

    res = G.gate(_make_lawfuzz_cp_sampler(mode), say=lambda s="": None)
    assert res["verdict"] == "PASS", (mode, res["verdict"], res["candidates"])
    assert res["k0"] is True and res["candidates"]["K0"] == []
    assert res["k1"] == (2, 2)
    assert res["k2"] == (2, 2)
    assert not any("error" in row for row in res["rows"])


# ----------------------------------------------------------------------------- 5. Bad inputs & OVERFLOW isolation
@pytest.mark.parametrize("bad", [-1.0, -1e-12, float("nan"), float("inf"), float("-inf")])
def test_bad_rates_refused(bad):
    """rate_table() and scale_for() refuse negative, NaN, and infinite rates with ValueError."""
    m = gg.load_net("birth_death")
    gg.prepare(m, target_events=100)
    R_bad = np.vstack([m.rates, m.rates])
    R_bad[1, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        ckp.rate_table(m, R_bad)
    with pytest.raises(ValueError, match="finite"):
        ckp.scale_for(m, R_bad, 1.0)


def test_bad_shapes_underflow_pi_and_pilot_preservation(monkeypatch):
    """Refuse bad table shapes, underflowing K[R>0]<1, out-of-range/bad-dtype PI, invalid table_bytes/capacity,
    and preserve failing pilot errors without hiding them in finally."""
    m = gg.load_net("exmisa")
    # Before set_scale
    with pytest.raises(ValueError, match="scale"):
        ckp.rate_table(m, np.vstack([m.rates]))
    with pytest.raises(ValueError, match="scale"):
        ckp.CpuEngineCP(m, np.ones((1, m.nr), np.uint64))

    # Failing pilot error is not hidden (sweep 29 Nov Q9)
    class _PilotBoom(RuntimeError):
        pass

    saved_rates = m.rates.copy()
    monkeypatch.setattr(ckp.nbm, "choose_scale", lambda *a, **k: (_ for _ in ()).throw(_PilotBoom("boom")))
    with pytest.raises(_PilotBoom, match="boom"):
        ckp.scale_for(m, np.vstack([m.rates]), 1.0)
    assert np.array_equal(m.rates, saved_rates)
    assert getattr(m, "scale_bits", None) is None
    monkeypatch.undo()

    tau = gg.prepare(m, target_events=100)
    # Wrong columns / empty rows
    with pytest.raises(ValueError):
        ckp.rate_table(m, np.vstack([m.rates])[:, :-1])
    with pytest.raises(ValueError):
        ckp.rate_table(m, np.zeros((0, m.nr), np.float64))

    # Underflowing K[R > 0] < 1 at current scale_bits
    R_tiny = np.vstack([m.rates, m.rates])
    R_tiny[1, 0] = 2.0 ** -(m.scale_bits + 10)
    with pytest.raises(ValueError, match="smallest rate constant"):
        ckp.rate_table(m, R_tiny)

    # A constant at or above 2^62 (the kernels' limit; it wrapped at 2^64 unflagged before) in rate_table
    R_huge = np.vstack([m.rates, m.rates])
    R_huge[1, 0] = 2.0 ** (65 - m.scale_bits)
    with pytest.raises(OverflowError, match=r"row 1.*2\^62"):
        ckp.rate_table(m, R_huge)

    # Bad KT passed directly to CpuEngineCP
    KT = ckp.rate_table(m, np.vstack([m.rates, m.rates * 1.2]))
    with pytest.raises(ValueError):
        ckp.CpuEngineCP(m, KT[:, :-1])
    with pytest.raises(ValueError):
        ckp.CpuEngineCP(m, np.zeros((0, m.nr), np.uint64))
    with pytest.raises(ValueError):
        ckp.CpuEngineCP(m, np.full((2, m.nr), -1, np.int64))
    with pytest.raises(ValueError):
        ckp.CpuEngineCP(m, KT.astype(np.float64))
    with pytest.raises(ValueError, match="capacity"):
        ckp.CpuEngineCP(m, KT, capacity=0)
    with pytest.raises(ValueError, match="capacity"):
        ckp.CpuEngineCP(m, KT, capacity=True)

    # Invalid table_bytes n_sets
    for bad_n in (0, -3, True, 1.5):
        with pytest.raises(ValueError, match="n_sets"):
            ckp.table_bytes(m, bad_n)

    # Bad PI: wrong length, out-of-range (negative, >= n_sets, int64 wraparound 1<<32), float, bool
    eng = ckp.CpuEngineCP(m, KT)
    X = gg.tile(m.x0, 8)
    with pytest.raises(ValueError, match="one parameter-set index per walker"):
        eng.segment(X, np.zeros(4, np.int32), 1, tau)
    for bad_idx in (-1, 2, 100):
        with pytest.raises(ValueError, match="outside the table"):
            eng.segment(X, np.full(8, bad_idx, np.int32), 1, tau)
    with pytest.raises(ValueError, match="outside the table"):
        eng.segment(X, np.full(8, 1 << 32, np.int64), 1, tau)
    with pytest.raises(ValueError, match="integer"):
        eng.segment(X, np.zeros(8, np.float64), 1, tau)
    with pytest.raises(ValueError, match="integer"):
        eng.segment(X, np.zeros(8, bool), 1, tau)

    # Bad tau / X / chunks
    with pytest.raises(ValueError, match="tau"):
        eng.segment(X, np.zeros(8, np.int32), 1, float("nan"))
    with pytest.raises(ValueError, match="shape"):
        eng.segment(np.zeros((8, m.ns + 1), np.int32), np.zeros(8, np.int32), 1, tau)
    with pytest.raises(ValueError, match="chunks"):
        eng.segment(X, np.zeros(8, np.int32), 1, tau, chunks=0)


def test_per_set_overflow_isolation():
    """If parameter set p=7 overflows LIMIT (2^62), ONLY walkers with PI[i]==7 are flagged OVERFLOW while all
    other walkers complete cleanly and match trunk compact_kernel bit-for-bit."""
    m = gg.load_net("erk_activation")
    tau = gg.prepare(m, target_events=150)
    n_sets = 16
    N = 256
    rng = np.random.default_rng(77)

    R = np.vstack([m.rates * rng.uniform(0.7, 1.3, m.nr) for _ in range(n_sets)])
    KT = ckp.scale_for(m, R, tau)

    # Push row 7's total initial rate over LIMIT = 2^62 (keeping individual K < 2^62 so uint64 does not wrap)
    # Find a reaction whose single reactant has positive initial count in m.x0
    target_q = None
    for q, rs in enumerate(m.reactants):
        if len(rs) == 1 and m.x0[rs[0]] > 0:
            target_q = q
            break
    assert target_q is not None
    x_s = int(m.x0[m.reactants[target_q][0]])
    # Set KT[7, target_q] so x_s * KT[7, target_q] is just above LIMIT (and well below 2^64)
    KT_ovf = KT.copy()
    KT_ovf[7, target_q] = np.uint64((int(LIMIT) // x_s) + 16)
    assert int(KT_ovf[7, target_q]) * x_s >= int(LIMIT)
    assert int(KT_ovf[7, target_q]) * x_s < (1 << 63)

    X = gg.tile(m.x0, N)
    PI = (np.arange(N) % n_sets).astype(np.int32)

    eng = ckp.CpuEngineCP(m, KT_ovf)
    out = eng.segment(X, PI, 19, tau, chunks=2)

    assert out["flag"] == "overflow"
    assert out["X"] is None  # matches compact_kernel convention when flag is not None
    bad_mask = (PI == 7)
    good_mask = ~bad_mask
    assert (out["events"][bad_mask] == OVERFLOW).all()
    assert (out["events"][good_mask] > 0).all()

    # Non-overflowing walkers unpack identically to a clean run on the other 15 sets
    X_unpacked = eng.unpack(out["SID"], out["CNT"], out["N"])
    clean_eng = ckp.CpuEngineCP(m, KT)
    clean_out = clean_eng.segment(X, PI, 19, tau, chunks=2)
    assert clean_out["flag"] is None
    assert np.array_equal(X_unpacked[good_mask], clean_out["X"][good_mask])
    assert np.array_equal(out["events"][good_mask], clean_out["events"][good_mask])
    assert np.array_equal(out["max_total"][good_mask], clean_out["max_total"][good_mask])


# ----------------------------------------------------------------------------- review fixes (release, 6 Dec 2026)
def _zero_order_model():
    m = gg.load_net("birth_death")
    gg.prepare(m, 100)
    z0 = [j for j in range(m.nr) if not m.reactants[j]]
    assert z0, "birth_death has a zero-order birth reaction"
    return m, z0


def test_slot_dtype_follows_main_rule():
    """SLOT widens to uint32 above 65,535 slots (main's slot_dtype_for, KNOWN_ISSUES #69); uint16 wrapped a slot index
    to 0 there and the species read as absent."""
    m, _ = _zero_order_model()
    KT = ckp.rate_table(m, np.vstack([m.rates]))
    for C, dt in ((200, np.uint8), (60000, np.uint16), (65552, np.uint32)):
        e = ckp.CpuEngineCP(m, KT, capacity=C)
        assert e.slot_dtype is ck.slot_dtype_for(e.C) is dt, (C, e.slot_dtype)


def test_constant_at_2_62_refused():
    """A constant at 2^62 in any row is refused by rate_table and by the engines' own KT check: with a count of 4
    its propensity is 2^64 and wraps to 0, so the reaction would never fire, unflagged."""
    m, _ = _zero_order_model()
    j = next(q for q in range(m.nr) if m.reactants[q])
    R = np.vstack([m.rates, m.rates])
    R[1, j] = 2.0 ** (62 - m.scale_bits)
    with pytest.raises(OverflowError, match="row 1: the constant of reaction %d" % (j + 1)):
        ckp.rate_table(m, R)
    R[1, j] = 2.0 ** (62 - m.scale_bits) * (1 - 2.0 ** -40)     # just below: accepted
    ckp.rate_table(m, R)
    KT = ckp.rate_table(m, np.vstack([m.rates, m.rates]))
    KT[1, j] = np.uint64(1 << 62)
    with pytest.raises(OverflowError, match="row 1"):
        ckp.CpuEngineCP(m, KT)
    KT[1, j] = np.uint64((1 << 62) - 1)
    ckp.CpuEngineCP(m, KT)


_TWO_BIRTHS = """
begin parameters
    1 kb 1.0
    2 kd 0.1
end parameters
begin species
    1 A() 10
end species
begin reactions
    1 0 1 kb
    2 0 1 kb
    3 1 0 kd
end reactions
"""


def test_zero_order_sum_past_2_62_refused():
    """Zero-order constants each below 2^62 whose sum reaches 2^62 are refused per row (main's sweep K7 rule): the sum
    is part of the total rate in every state and wrapped at 2^64 unflagged in the unguarded kernels."""
    m = nw.NetModel(_TWO_BIRTHS, "two_births")
    gg.prepare(m, 100)
    half = 2.0 ** (61 - m.scale_bits)
    R = np.vstack([m.rates, [half, half, m.rates[2]]])          # each 2^61: legal alone, sum 2^62
    with pytest.raises(OverflowError, match="row 1: the sum of the 2 zero-order constants"):
        ckp.rate_table(m, R)
    R[1, 1] = half * (1 - 2.0 ** -40)
    ckp.rate_table(m, R)
    KT = ckp.rate_table(m, np.vstack([m.rates, m.rates]))
    KT[1, 0] = KT[1, 1] = np.uint64(1 << 61)
    with pytest.raises(OverflowError, match="row 1"):
        ckp.CpuEngineCP(m, KT)


def test_scale_for_caps_by_every_row():
    """scale_for pilots the row with the largest total rate at x0; a row with a far larger constant on a reaction that
    is idle at x0 must still fit below 2^62 at the chosen scale."""
    m = nw.NetModel(_TWO_BIRTHS.replace("1 A() 10", "1 A() 0"), "two_births0")
    gg.prepare(m, 100)
    R = np.vstack([[1e3, 1e3, 0.1], [1.0, 1.0, 1e15]])       # row 1: tiny birth (piloted second), huge idle death
    with pytest.warns(nw.RateRoundingWarning):              # the capped scale rounds row 0's 0.1: flagged
        KT = ckp.scale_for(m, R, 0.01)
    assert int(KT.max()) < 1 << 62
    assert m.scale_bits <= 61 - int(np.floor(np.log2(1e15)))


def test_row_rounding_flagged():
    """A row whose constant rounds badly on the shared scale is flagged (KNOWN_ISSUES #34), and raises under
    rounding = "raise"; the table is the same either way."""
    m = nw.NetModel(_TWO_BIRTHS, "two_births")
    gg.prepare(m, 100)
    k = 0.6 * 2.0 ** -m.scale_bits                             # rounds to 1 / 2^bits: +67 %
    R = np.vstack([m.rates, [m.rates[0], m.rates[1], k]])
    with pytest.warns(nw.RateRoundingWarning, match="row 1"):
        a = ckp.rate_table(m, R)
    with pytest.raises(nw.RateRoundingError, match="row 1"):
        ckp.rate_table(m, R, rounding="raise")
    b = ckp.rate_table(m, R, rounding="ignore")
    assert np.array_equal(a, b) and int(a[1, 2]) == 1

