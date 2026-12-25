"""Tests for ezgillespz.nf.gstore_params: per-walker parameter tables and exact
Lewis-Shedler thinning (piecewise-constant and continuous) on CPU, CUDA, and Apple Metal.
"""

import glob
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    from numba import cuda as _cuda
    HAVE_CUDA = bool(_cuda.is_available())
except Exception:
    HAVE_CUDA = False

try:
    from ezgillespz import _metal
    HAVE_METAL = bool(_metal.is_available())
except Exception:
    HAVE_METAL = False


def _xml(name: str) -> str:
    sys.path.insert(0, os.path.join(ROOT, "validation", "nf"))
    import _nfpaths
    return glob.glob(os.path.join(_nfpaths.corpus(), name + "_*", name + ".xml"))[0]


_PURE_DECAY_XML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="pure_decay">
    <ListOfParameters>
      <Parameter id="kdec" type="Constant" value="1.0"/>
    </ListOfParameters>
    <ListOfMoleculeTypes>
      <MoleculeType id="A">
        <ListOfComponentTypes>
          <ComponentType id="s">
            <ListOfAllowedStates>
              <AllowedState id="on"/>
              <AllowedState id="off"/>
            </ListOfAllowedStates>
          </ComponentType>
        </ListOfComponentTypes>
      </MoleculeType>
    </ListOfMoleculeTypes>
    <ListOfCompartments/>
    <ListOfSpecies>
      <Species id="S1" concentration="100" name="A(s~on)" Fixed="0">
        <ListOfMolecules>
          <Molecule id="S1_M1" name="A">
            <ListOfComponents>
              <Component id="S1_M1_C1" name="s" state="on" numberOfBonds="0"/>
            </ListOfComponents>
          </Molecule>
        </ListOfMolecules>
      </Species>
    </ListOfSpecies>
    <ListOfReactionRules>
      <ReactionRule id="RR1" name="decay" symmetry_factor="1">
        <ListOfReactantPatterns>
          <ReactantPattern id="RR1_RP1">
            <ListOfMolecules>
              <Molecule id="RR1_RP1_M1" name="A">
                <ListOfComponents>
                  <Component id="RR1_RP1_M1_C1" name="s" state="on" numberOfBonds="0"/>
                </ListOfComponents>
              </Molecule>
            </ListOfMolecules>
          </ReactantPattern>
        </ListOfReactantPatterns>
        <ListOfProductPatterns>
          <ProductPattern id="RR1_PP1">
            <ListOfMolecules>
              <Molecule id="RR1_PP1_M1" name="A">
                <ListOfComponents>
                  <Component id="RR1_PP1_M1_C1" name="s" state="off" numberOfBonds="0"/>
                </ListOfComponents>
              </Molecule>
            </ListOfMolecules>
          </ProductPattern>
        </ListOfProductPatterns>
        <RateLaw id="RR1_RateLaw" type="Ele" totalrate="0">
          <ListOfRateConstants>
            <RateConstant value="kdec"/>
          </ListOfRateConstants>
        </RateLaw>
        <Map>
          <MapItem sourceID="RR1_RP1_M1" targetID="RR1_PP1_M1"/>
          <MapItem sourceID="RR1_RP1_M1_C1" targetID="RR1_PP1_M1_C1"/>
        </Map>
        <ListOfOperations>
          <StateChange site="RR1_RP1_M1_C1" finalState="off"/>
        </ListOfOperations>
      </ReactionRule>
    </ListOfReactionRules>
    <ListOfObservables/>
    <ListOfFunctions/>
  </model>
</sbml>
"""


@pytest.fixture(scope="module")
def tlbr_gm():
    from ezgillespz.nf import gstore
    return gstore.GStoreModel(_xml("ft_tlbr"))


@pytest.fixture(scope="module")
def decay_gm(tmp_path_factory):
    from ezgillespz.nf import gstore
    p = tmp_path_factory.mktemp("decay") / "pure_decay.xml"
    p.write_text(_PURE_DECAY_XML, encoding="utf-8")
    return gstore.GStoreModel(str(p))


def _alive_counts(eng) -> np.ndarray:
    """Count of A(s~on) molecules per walker in `pure_decay`."""
    return eng.NIMG[:, 0].astype(np.float64)


# ----------------------------------------------------------------------------- 1. Bit-exact identity vs gstore.Engine
@pytest.mark.parametrize("variant", ["base", "base+coop"])
def test_k1_default_rates_bit_identical_to_gstore_engine(tlbr_gm, variant):
    from ezgillespz.nf import gstore
    from ezgillespz.nf import gstore_params as gp

    assert not hasattr(gp, "function_schedule"), "approximate midpoint function_schedule must not exist"

    ref = gstore.Engine(tlbr_gm, n=32, seed=17, device="cpu", variant=variant)
    eng = gp.GStoreParamEngine(tlbr_gm, rate_table=None, n=32, seed=17, device="cpu", variant=variant)

    assert eng.bits == tlbr_gm.bits
    assert eng.invs == tlbr_gm.invs
    assert np.array_equal(eng.K_TAB[0], tlbr_gm.K)
    assert np.array_equal(eng.SH_TAB[0], tlbr_gm.SH)
    assert np.array_equal(eng.L_TAB[0], tlbr_gm.L)

    for _ in range(3):
        ref.run(1.5)
        eng.run(1.5)

    assert ref.flags() == 0 and eng.flags() == 0
    assert int(eng.events().sum()) > 0
    assert int(eng.null_events().sum()) == 0
    assert eng.current_time() == pytest.approx(ref.t, rel=0.0, abs=0.0)

    for k in ("S", "EV", "NUL", "PR", "CX", "ST", "CS", "CM", "MK", "NIMG", "DD", "CUM"):
        assert np.array_equal(getattr(eng, k), getattr(ref, k)), f"mismatch on {k}"


# ----------------------------------------------------------------------------- 2. Per-walker phase-diagram sweep
def test_per_walker_sweep_matches_independent_gstore_engines_bit_for_bit(tlbr_gm):
    from ezgillespz.nf import gstore
    from ezgillespz.nf import gstore_params as gp

    base_rates = gp.default_rates(tlbr_gm)
    bind_r = [r for r in range(tlbr_gm.R) if tlbr_gm.r_npat[r] == 2][0]
    scales = [0.1, 0.5, 1.0, 2.5]
    rate_table = np.tile(base_rates, (len(scales), 1))
    for k_idx, sc in enumerate(scales):
        rate_table[k_idx, bind_r] = base_rates[bind_r] * sc

    n_per = 8
    n = len(scales) * n_per
    pi = np.repeat(np.arange(len(scales), dtype=np.int32), n_per)

    sweep = gp.GStoreParamEngine(tlbr_gm, rate_table=rate_table, pi=pi, n=n, seed=42, device="cpu")
    sweep.run(4.0, chunks=2)
    assert sweep.flags() == 0

    xml_path = tlbr_gm.source.path
    for k_idx, sc in enumerate(scales):
        xr = gstore.XmlRules(xml_path)
        xr._rb[bind_r].k = float(rate_table[k_idx, bind_r])
        gm_k = gstore.GStoreModel(xr, bits=sweep.bits)
        ind = gstore.Engine(gm_k, n=n, seed=42, device="cpu", variant="base")
        ind.run(4.0, chunks=2)
        assert ind.flags() == 0

        sl = slice(k_idx * n_per, (k_idx + 1) * n_per)
        for arr_name in ("S", "EV", "NUL", "PR", "CX", "ST"):
            assert np.array_equal(
                getattr(sweep, arr_name)[sl],
                getattr(ind, arr_name)[sl],
            ), f"slice k={k_idx} mismatch on {arr_name}"

    mean_bonds = [float(sweep.bonds()[k * n_per:(k + 1) * n_per].mean()) for k in range(len(scales))]
    assert mean_bonds[0] < mean_bonds[1] < mean_bonds[2] < mean_bonds[3], mean_bonds


def test_dict_overrides_and_set_rates_between_runs(tlbr_gm):
    from ezgillespz.nf import gstore_params as gp

    bind_r = [r for r in range(tlbr_gm.R) if tlbr_gm.r_npat[r] == 2][0]
    bind_name = tlbr_gm.rule_names[bind_r]
    k0 = float(tlbr_gm.rb[bind_r].k)

    eng = gp.GStoreParamEngine(
        tlbr_gm,
        rate_table=[{bind_name: k0 * 0.2}, {bind_name: k0 * 1.0}],
        n=16,
        seed=5,
        device="cpu",
    )
    eng.run(3.0)
    assert eng.flags() == 0
    bonds_before = eng.bonds().copy()
    assert bonds_before.mean() > 0

    # set_rates(None) must raise rather than silently resetting to model defaults
    with pytest.raises(ValueError, match="ambiguous"):
        eng.set_rates(None)

    # Updating only pi keeps current rates intact
    eng.set_rates(pi=np.zeros(16, dtype=np.int32))
    assert np.all(eng.PI == 0)
    assert eng.K == 2

    # Turn off binding via set_rates() without recompiling -> bonds must decay
    eng.set_rates([{bind_name: 0.0}, {bind_name: 0.0}])
    eng.run(10.0)
    assert eng.flags() == 0
    assert eng.bonds().mean() < bonds_before.mean() * 0.5

    # Explicit reset to model defaults via default_rates(gm)
    eng.set_rates(gp.default_rates(tlbr_gm), pi=np.zeros(16, dtype=np.int32))
    assert eng.K == 1
    assert np.allclose(eng.B_raw[0], gp.default_rates(tlbr_gm))

    # BioNetGen XML parameter-name overrides (kf, kr in ft_tlbr.xml) + device="auto" + n=0 / tau=0 edge cases
    eng_p = gp.GStoreParamEngine(
        tlbr_gm,
        rate_table=[{"kf": 0.001, "kr": 0.1}, {"kf": 0.01, "kr": 0.1}],
        n=8,
        seed=9,
        device="auto",
    )
    eng_p.run(0.0)
    assert int(eng_p.events().sum()) == 0
    eng_p.run(2.0)
    assert eng_p.flags() == 0 and int(eng_p.events().sum()) > 0

    eng_empty = gp.GStoreParamEngine(tlbr_gm, n=0, seed=1, device="cpu")
    eng_empty.run(1.0)
    assert eng_empty.flags() == 0 and eng_empty.bonds().shape == (0,)


# ----------------------------------------------------------------------------- 3. Exact-law time-varying tests + planted-fault control
def test_exact_law_piecewise_pure_decay_multi_run_and_planted_fault_control(decay_gm):
    """Exact Binomial(N0, exp(-int_0^T k(t) dt)) law across multiple run() calls,
    plus planted-fault control (dropping t0, i.e. t_abs = t) verified to FAIL."""
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf import gstore_params as gp

    N0 = 100
    n = 2048
    breakpoints = [0.0, 1.0, 2.5, 4.0]
    seg_rates = np.array([[0.05], [0.80], [0.0], [0.45]], dtype=np.float64)
    sched = gp.piecewise_schedule(breakpoints, seg_rates)

    # Exact integral I(t) = int_0^t k(u) du at checkpoints t = 1.0, 2.5, 4.0, 5.0
    steps = [
        (1.0, 0.05 * 1.0),
        (1.5, 0.05 * 1.0 + 0.80 * 1.5),
        (1.5, 0.05 * 1.0 + 0.80 * 1.5 + 0.0 * 1.5),
        (1.0, 0.05 * 1.0 + 0.80 * 1.5 + 0.0 * 1.5 + 0.45 * 1.0),
    ]

    eng = gp.GStoreTimevarEngine(decay_gm, sched, n=n, seed=123, device="cpu", variant="base")
    ev_at_25 = None
    for idx, (dt, integral) in enumerate(steps):
        eng.run(dt, chunks=2)
        assert eng.flags() == 0
        alive = _alive_counts(eng)
        p_surv = math.exp(-integral)
        mu_exact = N0 * p_surv
        var_exact = N0 * p_surv * (1.0 - p_surv)
        se = math.sqrt(var_exact / n)
        z = abs(float(alive.mean()) - mu_exact) / se
        assert z < 3.5, f"step {idx}: mean={alive.mean():.3f}, exact={mu_exact:.3f}, |z|={z:.2f}"
        # Variance check (standard error of sample variance for Binomial is ~sqrt(2/(n-1))*var)
        rel_var_err = abs(float(alive.var(ddof=1)) - var_exact) / max(var_exact, 1e-12)
        assert rel_var_err < 0.15, f"step {idx}: var={alive.var(ddof=1):.3f}, exact={var_exact:.3f}"
        if idx == 1:
            ev_at_25 = int(eng.events().sum())
        elif idx == 2:
            # Zero-rate segment [2.5, 4.0): strictly zero real events, positive thinning nulls
            assert int(eng.events().sum()) == ev_at_25
            assert int(eng.null_events().sum()) > 0

    # Planted-fault control: simulate `t_abs = t` (dropping `t0`) across the exact same multi-run protocol
    fault = gp.GStoreTimevarEngine(decay_gm, sched, n=n, seed=123, device="cpu", variant="base")
    cpu_walk, _, _ = gs.cpu_kernels(fault.vflags, params=1, has_tv=1)
    thr_flat = fault.THIN_THR.reshape(-1)
    for dt, _ in steps:
        h = dt / 2.0
        for _ in range(2):
            # Planted fault: pass t0 = 0.0 instead of fault.t
            cpu_walk(
                fault.S, fault.EV, fault.MX, fault.NUL, fault.DRW, np.float64(h),
                np.float64(0.0), fault.T_BREAK, thr_flat, np.int64(fault.M), fault.PI,
                *fault._st(), *fault._dims, *fault._static,
            )
    alive_fault = _alive_counts(fault)
    p_end = math.exp(-steps[-1][1])
    mu_end = N0 * p_end
    se_end = math.sqrt(N0 * p_end * (1.0 - p_end) / n)
    z_fault = abs(float(alive_fault.mean()) - mu_end) / se_end
    assert z_fault > 20.0, f"planted t_abs=t fault was not caught: |z|={z_fault:.2f}"


def test_exact_law_continuous_schedule_smooth_decay_and_majorant_checks(decay_gm):
    """True continuous-time Lewis-Shedler thinning (evaluating k(t_cand) at every exact candidate
    time, never discretizing) matches exact Binomial(N0, exp(-int_0^T k(t) dt)) law."""
    from ezgillespz.nf import gstore_params as gp

    N0 = 100
    n = 1024

    # Smooth non-monotonic rate k(t) = 0.05 + 0.6 * sin^2(t) + 0.1 * t on [0, 4.0]
    # Exact integral: I(T) = 0.05*T + 0.6*(0.5*T - 0.25*sin(2*T)) + 0.05*T^2
    # Exact proven majorant on [0, 4.0]: B = 0.05 + 0.6 + 0.4 = 1.05
    def k_smooth(t: float) -> np.ndarray:
        return np.array([0.05 + 0.6 * (math.sin(t) ** 2) + 0.1 * t], dtype=np.float64)

    def exact_integral(T: float) -> float:
        return 0.05 * T + 0.6 * (0.5 * T - 0.25 * math.sin(2.0 * T)) + 0.05 * (T ** 2)

    sched = gp.continuous_schedule(k_smooth, majorant=[1.05])
    eng = gp.GStoreTimevarEngine(decay_gm, sched, n=n, seed=321, device="cpu", variant="base")

    for step_idx in range(1, 5):
        eng.run(1.0, chunks=2)
        assert eng.flags() == 0
        T_now = float(step_idx)
        p_surv = math.exp(-exact_integral(T_now))
        mu_exact = N0 * p_surv
        var_exact = N0 * p_surv * (1.0 - p_surv)
        se = math.sqrt(var_exact / n)
        alive = _alive_counts(eng)
        z = abs(float(alive.mean()) - mu_exact) / se
        assert z < 3.5, f"T={T_now}: mean={alive.mean():.3f}, exact={mu_exact:.3f}, |z|={z:.2f}"
        rel_var_err = abs(float(alive.var(ddof=1)) - var_exact) / max(var_exact, 1e-12)
        assert rel_var_err < 0.20, f"T={T_now}: var={alive.var(ddof=1):.3f}, exact={var_exact:.3f}"

    assert int(eng.null_events().sum()) > 0

    # Bit-for-bit parity between ContinuousSchedule wrapping a step function and PiecewiseSchedule
    bp = [0.0, 1.0, 2.5]
    segs = np.array([[0.2], [0.9], [0.4]], dtype=np.float64)
    pw_sched = gp.piecewise_schedule(bp, segs)

    def step_fn(t: float):
        if t < 1.0:
            return [0.2]
        if t < 2.5:
            return [0.9]
        return [0.4]

    ct_sched = gp.continuous_schedule(step_fn, majorant=[0.9])
    e_pw = gp.GStoreTimevarEngine(decay_gm, pw_sched, n=64, seed=55, device="cpu", variant="base")
    e_ct = gp.GStoreTimevarEngine(decay_gm, ct_sched, n=64, seed=55, device="cpu", variant="base")
    e_pw.run(4.0, chunks=4)
    e_ct.run(4.0, chunks=4)
    for k in ("S", "EV", "NUL", "PR", "CX", "ST", "NIMG"):
        assert np.array_equal(getattr(e_pw, k), getattr(e_ct, k)), f"Continuous vs Piecewise mismatch on {k}"

    # Strict majorant violation checks (never silently clamp!)
    bad_maj = gp.continuous_schedule(lambda t: [0.5 + 0.5 * t], majorant=[0.8])
    e_bad = gp.GStoreTimevarEngine(decay_gm, bad_maj, n=8, seed=1, device="cpu")
    with pytest.raises(ValueError, match="exceeded declared majorant"):
        e_bad.run(2.0)

    # Zero majorant on an active rule must be caught loudly
    zero_maj = gp.continuous_schedule(lambda t: [0.3], majorant=[0.0])
    e_zero = gp.GStoreTimevarEngine(decay_gm, zero_maj, n=8, seed=1, device="cpu")
    with pytest.raises(ValueError, match="exceeded declared majorant"):
        e_zero.run(1.0)

    # Negative rate must raise
    neg_fn = gp.continuous_schedule(lambda t: [-0.1], majorant=[1.0])
    e_neg = gp.GStoreTimevarEngine(decay_gm, neg_fn, n=8, seed=1, device="cpu")
    with pytest.raises(ValueError, match="finite and >= 0"):
        e_neg.run(1.0)

    # Missing majorant must raise
    with pytest.raises(ValueError, match="majorant"):
        gp.continuous_schedule(k_smooth, majorant=None)

    # Explicit GPU device with ContinuousSchedule must raise cleanly
    for dev in ("gpu", "cuda", "metal"):
        with pytest.raises(ValueError, match="ContinuousSchedule"):
            gp.GStoreTimevarEngine(decay_gm, sched, n=4, seed=1, device=dev)


def _peak_schedules(gp):
    return {"segments": gp.piecewise_schedule([0.0, 50.0], [[0.05], [0.8]]),
            "continuous": gp.continuous_schedule(lambda t: [0.05], majorant=[0.8])}


@pytest.mark.parametrize("kind", ["segments", "continuous"])
@pytest.mark.parametrize("to", ["cleared", "multipliers"])
def test_leaving_a_schedule_of_absolute_rates_needs_a_rate_table(decay_gm, kind, to):
    """Under absolute rates the engine's table is the majorant (0.8 here), not a rate in force (0.05): clearing the
    schedule, or scaling the table by multipliers, must not take it silently."""
    from ezgillespz.nf import gstore_params as gp

    new = None if to == "cleared" else gp.piecewise_schedule([0.0], multipliers=[[1.0]])
    eng = gp.GStoreTimevarEngine(decay_gm, _peak_schedules(gp)[kind], n=8, seed=1, device="cpu", variant="base")
    eng.run(0.1)
    before = eng.B_raw.copy(), eng.schedule, eng.CUM.copy()
    with pytest.raises(ValueError, match="majorant"):
        eng.set_rates(schedule=new)
    assert np.array_equal(eng.B_raw, before[0]) and eng.schedule is before[1] and np.array_equal(eng.CUM, before[2])
    eng.set_rates([0.05], schedule=new)                       # stated: that rate from here on
    assert eng.B_raw[0, 0] == 0.05 and eng.schedule is new
    eng.run(0.1)
    assert eng.flags() == 0


def test_parameter_overrides_refuse_a_scaled_model():
    """scaled() changes the rates in memory; overrides by parameter name read the file and would undo it silently."""
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf import gstore_params as gp

    rules = gs.XmlRules(_xml("ft_tlbr"))
    plain, scaled = gs.GStoreModel(rules), gs.GStoreModel(rules.scaled(1, 10.0))
    assert np.array_equal(gp.normalize_rate_table(plain, {"kr": 0.2})[0], [gp.default_rates(plain)[0], 0.2])
    with pytest.raises(ValueError, match="scaled"):
        gp.normalize_rate_table(scaled, {"kr": 0.2})
    unbind = scaled.rule_names[1]
    assert np.array_equal(gp.normalize_rate_table(scaled, {unbind: 0.2})[0], [gp.default_rates(scaled)[0], 0.2])


def test_clearing_multipliers_keeps_the_rate_table(decay_gm):
    from ezgillespz.nf import gstore_params as gp

    sched = gp.piecewise_schedule([0.0], multipliers=[[0.5]])
    eng = gp.GStoreTimevarEngine(decay_gm, sched, rate_table=[0.3], n=4, seed=1, device="cpu", variant="base")
    eng.set_rates(schedule=None)
    assert eng.B_raw[0, 0] == 0.3 and not eng.has_tv


def test_timevar_engine_takes_the_walker_count_from_pi(decay_gm):
    from ezgillespz.nf import gstore_params as gp

    sched = gp.piecewise_schedule([0.0], [[[0.1]], [[0.4]]])
    eng = gp.GStoreTimevarEngine(decay_gm, sched, pi=[0, 1, 1], seed=1, device="cpu", variant="base")
    assert eng.n == 3 and list(eng.PI) == [0, 1, 1]
    assert gp.GStoreTimevarEngine(decay_gm, sched, seed=1, device="cpu", variant="base").n == 1


def test_time_before_first_breakpoint_raises(decay_gm):
    """Times before T_BREAK[0] must raise ValueError (never silently use segment 0)."""
    from ezgillespz.nf import gstore as gs
    from ezgillespz.nf import gstore_params as gp

    sched = gp.piecewise_schedule([2.0, 5.0], [[0.4], [0.8]])

    # t0 = 0.0 < T_BREAK[0] = 2.0 must raise at init
    with pytest.raises(ValueError, match="before schedule start breakpoint"):
        gp.GStoreTimevarEngine(decay_gm, sched, n=8, seed=1, device="cpu")

    # t0 = 2.0 >= T_BREAK[0] succeeds
    eng = gp.GStoreTimevarEngine(decay_gm, sched, n=16, seed=1, device="cpu", t0=2.0)
    eng.run(3.0)
    assert eng.flags() == 0
    assert eng.current_time() == pytest.approx(5.0)

    # Switching to a schedule starting in the future must raise
    future_sched = gp.piecewise_schedule([10.0], [[0.5]])
    with pytest.raises(ValueError, match="before schedule start breakpoint"):
        eng.set_rates(schedule=future_sched)

    # Kernel-level guard: direct call with t0 < T_BREAK[0] sets negative error flag (BADSEL)
    eng2 = gp.GStoreTimevarEngine(decay_gm, sched, n=4, seed=1, device="cpu", t0=2.0)
    cpu_walk, _, _ = gs.cpu_kernels(eng2.vflags, params=1, has_tv=1)
    cpu_walk(
        eng2.S, eng2.EV, eng2.MX, eng2.NUL, eng2.DRW, np.float64(0.5),
        np.float64(0.0), eng2.T_BREAK, eng2.THIN_THR.reshape(-1), np.int64(eng2.M), eng2.PI,
        *eng2._st(), *eng2._dims, *eng2._static,
    )
    assert eng2.flags() == 4
    assert np.all(eng2.EV == gs.BADSEL)


# ----------------------------------------------------------------------------- 4. Constant-rate thinning & TLBR protocol
def test_thinning_constant_rate_matches_unthinned_distribution(tlbr_gm):
    """Constant rate k thinned from majorant 2*k (p_acc = 0.5) matches unthinned k
    in distribution (mean/variance z-score & KS statistic) with ~50% null events."""
    from ezgillespz.nf import gstore
    from ezgillespz.nf import gstore_params as gp

    n = 400
    tau = 2.0
    base_rates = gp.default_rates(tlbr_gm)

    ref = gstore.Engine(tlbr_gm, n=n, seed=101, device="cpu", variant="base")
    ref.run(tau)
    assert ref.flags() == 0

    sched = gp.piecewise_schedule([0.0], multipliers=np.full((1, tlbr_gm.R), 0.5))
    thinned = gp.GStoreTimevarEngine(
        tlbr_gm,
        sched,
        n=n,
        rate_table=2.0 * base_rates[None, :],
        seed=202,
        device="cpu",
    )
    thinned.run(tau)
    assert thinned.flags() == 0

    ev_tot = int(thinned.events().sum())
    nul_tot = int(thinned.null_events().sum())
    assert ev_tot > 0 and nul_tot > 0
    null_frac = nul_tot / float(ev_tot + nul_tot)
    assert abs(null_frac - 0.5) < 0.02, f"expected ~0.5 null fraction, got {null_frac:.4f}"

    for name, a, b in (
        ("bonds", ref.bonds().astype(float), thinned.bonds().astype(float)),
        ("complexes", ref.complexes().astype(float), thinned.complexes().astype(float)),
        ("largest", ref.largest().astype(float), thinned.largest().astype(float)),
    ):
        se = math.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n)
        z = abs(a.mean() - b.mean()) / max(se, 1e-12)
        assert z < 3.5, f"{name}: mean mismatch |z|={z:.2f} (ref={a.mean():.3f}, thin={b.mean():.3f})"

    a_s = np.sort(ref.bonds())
    b_s = np.sort(thinned.bonds())
    vals = np.unique(np.concatenate([a_s, b_s]))
    cdf_a = np.searchsorted(a_s, vals, side="right") / float(n)
    cdf_b = np.searchsorted(b_s, vals, side="right") / float(n)
    ks_d = float(np.max(np.abs(cdf_a - cdf_b)))
    assert ks_d < 0.14, f"KS distance too large: {ks_d:.4f}"


def test_washout_and_restimulation_protocol_on_tlbr(tlbr_gm):
    """Ligand binding ON [0, 3) -> washout k_bind=0 [3, 23) -> re-stimulation k_bind=k0 [23, 28)."""
    from ezgillespz.nf import gstore_params as gp

    bind_r = [r for r in range(tlbr_gm.R) if tlbr_gm.r_npat[r] == 2][0]
    bind_name = tlbr_gm.rule_names[bind_r]
    k0 = float(tlbr_gm.rb[bind_r].k)

    sched = gp.piecewise_schedule(
        breakpoints=[0.0, 3.0, 23.0],
        rate_segments=[
            {bind_name: k0},
            {bind_name: 0.0},
            {bind_name: k0},
        ],
    )
    eng = gp.GStoreTimevarEngine(tlbr_gm, sched, n=64, seed=77, device="cpu")

    eng.run(3.0)
    assert eng.flags() == 0
    b_on = float(eng.bonds().mean())
    assert b_on > 5.0

    eng.run(20.0)
    assert eng.flags() == 0
    b_wash = float(eng.bonds().mean())
    assert eng.null_events().sum() > 0
    assert b_wash < b_on * 0.25, f"expected bond decay during washout: {b_on:.2f} -> {b_wash:.2f}"

    eng.run(5.0)
    assert eng.flags() == 0
    b_restim = float(eng.bonds().mean())
    assert b_restim > b_wash * 2.5, f"expected bond recovery on re-stimulation: {b_wash:.2f} -> {b_restim:.2f}"
    assert eng.current_time() == pytest.approx(28.0)


def test_piecewise_and_coop_cpu_parity(tlbr_gm):
    from ezgillespz.nf import gstore_params as gp

    bind_r = [r for r in range(tlbr_gm.R) if tlbr_gm.r_npat[r] == 2][0]
    bind_name = tlbr_gm.rule_names[bind_r]
    k0 = float(tlbr_gm.rb[bind_r].k)

    sched = gp.piecewise_schedule(
        [0.0, 1.0, 2.0, 3.0],
        [{bind_name: k0}, {bind_name: 0.3 * k0}, {bind_name: 0.0}, {bind_name: 0.8 * k0}],
    )

    a = gp.GStoreTimevarEngine(tlbr_gm, sched, n=24, seed=13, device="cpu", variant="base")
    b = gp.GStoreTimevarEngine(tlbr_gm, sched, n=24, seed=13, device="cpu", variant="base+coop")
    a.run(4.0, chunks=4)
    b.run(4.0, chunks=4)

    assert a.flags() == 0 and b.flags() == 0
    assert int(a.null_events().sum()) > 0
    for k in ("S", "EV", "NUL", "PR", "CX", "ST"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), f"base vs base+coop mismatch on {k}"


# ----------------------------------------------------------------------------- 5. Apple Metal bit-exact parity
@pytest.mark.skipif(not HAVE_METAL, reason="Apple Metal not available")
@pytest.mark.parametrize("variant", ["base", "base+coop"])
@pytest.mark.parametrize("compact_env", ["1", "0"])
def test_metal_params_timevar_matches_cpu_bit_for_bit(tlbr_gm, decay_gm, variant, compact_env, monkeypatch):
    from ezgillespz.nf import gstore_params as gp

    monkeypatch.setenv("EZG_GSTORE_COMPACT", compact_env)

    base_rates = gp.default_rates(tlbr_gm)
    bind_r = [r for r in range(tlbr_gm.R) if tlbr_gm.r_npat[r] == 2][0]
    unbind_r = [r for r in range(tlbr_gm.R) if tlbr_gm.r_npat[r] == 1][0]

    # (a) Per-walker parameter sweep (K=4, HAS_TV=0) + set_rates() mid-run
    scales = [0.25, 0.75, 1.0, 2.0]
    rate_table = np.tile(base_rates, (len(scales), 1))
    for k_idx, sc in enumerate(scales):
        rate_table[k_idx, bind_r] = base_rates[bind_r] * sc
    pi = np.tile(np.arange(len(scales), dtype=np.int32), 8)

    cpu_p = gp.GStoreParamEngine(tlbr_gm, rate_table=rate_table, pi=pi, seed=19, device="cpu", variant=variant)
    mtl_p = gp.GStoreParamEngine(tlbr_gm, rate_table=rate_table, pi=pi, seed=19, device="metal", variant=variant)
    cpu_p.run(3.0, chunks=2)
    mtl_p.run(3.0, chunks=2)

    assert cpu_p.flags() == 0 and mtl_p.flags() == 0
    for k in ("S", "EV", "NUL", "PR", "CX", "ST"):
        assert np.array_equal(getattr(cpu_p, k), getattr(mtl_p, k)), f"Metal sweep mismatch on {k}"

    rate_table2 = rate_table.copy()
    rate_table2[:, bind_r] *= 0.5
    cpu_p.set_rates(rate_table2)
    mtl_p.set_rates(rate_table2)
    cpu_p.run(2.0)
    mtl_p.run(2.0)
    for k in ("S", "EV", "NUL", "PR", "CX", "ST"):
        assert np.array_equal(getattr(cpu_p, k), getattr(mtl_p, k)), f"Metal post-set_rates mismatch on {k}"

    # (b) Per-walker piecewise-constant thinning (K=3, M=4 with p_acc in {0, 0.4, 0.75, 1.0})
    K = 3
    M = 4
    breakpoints = np.array([0.0, 1.5, 3.0, 4.5], dtype=np.float64)
    rates_3d = np.zeros((K, M, tlbr_gm.R), dtype=np.float64)
    for p_idx, sc in enumerate((0.5, 1.0, 1.8)):
        rates_3d[p_idx, :, unbind_r] = base_rates[unbind_r]
        rates_3d[p_idx, 0, bind_r] = base_rates[bind_r] * sc * 1.0
        rates_3d[p_idx, 1, bind_r] = base_rates[bind_r] * sc * 0.4
        rates_3d[p_idx, 2, bind_r] = 0.0
        rates_3d[p_idx, 3, bind_r] = base_rates[bind_r] * sc * 0.75
    sched = gp.piecewise_schedule(breakpoints, rates_3d)
    pi_tv = np.arange(36, dtype=np.int32) % K

    cpu_tv = gp.GStoreTimevarEngine(tlbr_gm, sched, n=36, pi=pi_tv, seed=31, device="cpu", variant=variant)
    mtl_tv = gp.GStoreTimevarEngine(tlbr_gm, sched, n=36, pi=pi_tv, seed=31, device="metal", variant=variant)
    cpu_tv.run(6.0, chunks=3)
    mtl_tv.run(6.0, chunks=3)

    assert cpu_tv.flags() == 0 and mtl_tv.flags() == 0
    assert int(cpu_tv.events().sum()) > 0 and int(cpu_tv.null_events().sum()) > 0
    for k in ("S", "EV", "NUL", "PR", "CX", "ST"):
        assert np.array_equal(getattr(cpu_tv, k), getattr(mtl_tv, k)), f"Metal timevar mismatch on {k}"

    # (c) Multi-run pure decay with non-zero t0 matches CPU bit-for-bit on Metal
    d_sched = gp.piecewise_schedule([1.0, 2.0, 3.5], [[0.1], [0.7], [0.0]])
    cpu_d = gp.GStoreTimevarEngine(decay_gm, d_sched, n=64, seed=88, device="cpu", variant=variant, t0=1.0)
    mtl_d = gp.GStoreTimevarEngine(decay_gm, d_sched, n=64, seed=88, device="metal", variant=variant, t0=1.0)
    for dt in (1.0, 1.5, 1.0):
        cpu_d.run(dt, chunks=2)
        mtl_d.run(dt, chunks=2)
    assert cpu_d.flags() == 0 and mtl_d.flags() == 0
    for k in ("S", "EV", "NUL", "ST", "NIMG"):
        assert np.array_equal(getattr(cpu_d, k), getattr(mtl_d, k)), f"Metal multi-run decay mismatch on {k}"


# ----------------------------------------------------------------------------- 6. CUDA bit-exact parity
@pytest.mark.skipif(not HAVE_CUDA, reason="CUDA not available")
@pytest.mark.parametrize("variant", ["base", "base+coop"])
def test_cuda_params_timevar_matches_cpu_bit_for_bit(tlbr_gm, decay_gm, variant):
    from ezgillespz.nf import gstore_params as gp

    base_rates = gp.default_rates(tlbr_gm)
    bind_r = [r for r in range(tlbr_gm.R) if tlbr_gm.r_npat[r] == 2][0]
    unbind_r = [r for r in range(tlbr_gm.R) if tlbr_gm.r_npat[r] == 1][0]

    # (a) Per-walker sweep
    scales = [0.25, 0.75, 1.0, 2.0]
    rate_table = np.tile(base_rates, (len(scales), 1))
    for k_idx, sc in enumerate(scales):
        rate_table[k_idx, bind_r] = base_rates[bind_r] * sc
    pi = np.tile(np.arange(len(scales), dtype=np.int32), 8)

    cpu_p = gp.GStoreParamEngine(tlbr_gm, rate_table=rate_table, pi=pi, seed=19, device="cpu", variant=variant)
    gpu_p = gp.GStoreParamEngine(tlbr_gm, rate_table=rate_table, pi=pi, seed=19, device="cuda", variant=variant)
    cpu_p.run(3.0, chunks=2)
    gpu_p.run(3.0, chunks=2)

    assert cpu_p.flags() == 0 and gpu_p.flags() == 0
    for k in ("S", "EV", "NUL", "PR", "CX", "ST"):
        assert np.array_equal(getattr(cpu_p, k), getattr(gpu_p, k)), f"CUDA sweep mismatch on {k}"

    # (b) Piecewise-constant thinning
    K = 3
    M = 4
    breakpoints = np.array([0.0, 1.5, 3.0, 4.5], dtype=np.float64)
    rates_3d = np.zeros((K, M, tlbr_gm.R), dtype=np.float64)
    for p_idx, sc in enumerate((0.5, 1.0, 1.8)):
        rates_3d[p_idx, :, unbind_r] = base_rates[unbind_r]
        rates_3d[p_idx, 0, bind_r] = base_rates[bind_r] * sc * 1.0
        rates_3d[p_idx, 1, bind_r] = base_rates[bind_r] * sc * 0.4
        rates_3d[p_idx, 2, bind_r] = 0.0
        rates_3d[p_idx, 3, bind_r] = base_rates[bind_r] * sc * 0.75
    sched = gp.piecewise_schedule(breakpoints, rates_3d)
    pi_tv = np.arange(36, dtype=np.int32) % K

    cpu_tv = gp.GStoreTimevarEngine(tlbr_gm, sched, n=36, pi=pi_tv, seed=31, device="cpu", variant=variant)
    gpu_tv = gp.GStoreTimevarEngine(tlbr_gm, sched, n=36, pi=pi_tv, seed=31, device="cuda", variant=variant)
    cpu_tv.run(6.0, chunks=3)
    gpu_tv.run(6.0, chunks=3)

    assert cpu_tv.flags() == 0 and gpu_tv.flags() == 0
    for k in ("S", "EV", "NUL", "PR", "CX", "ST"):
        assert np.array_equal(getattr(cpu_tv, k), getattr(gpu_tv, k)), f"CUDA timevar mismatch on {k}"

    # (c) Multi-run pure decay with non-zero t0 matches CPU bit-for-bit on CUDA
    d_sched = gp.piecewise_schedule([1.0, 2.0, 3.5], [[0.1], [0.7], [0.0]])
    cpu_d = gp.GStoreTimevarEngine(decay_gm, d_sched, n=64, seed=88, device="cpu", variant=variant, t0=1.0)
    gpu_d = gp.GStoreTimevarEngine(decay_gm, d_sched, n=64, seed=88, device="cuda", variant=variant, t0=1.0)
    for dt in (1.0, 1.5, 1.0):
        cpu_d.run(dt, chunks=2)
        gpu_d.run(dt, chunks=2)
    assert cpu_d.flags() == 0 and gpu_d.flags() == 0
    for k in ("S", "EV", "NUL", "ST", "NIMG"):
        assert np.array_equal(getattr(cpu_d, k), getattr(gpu_d, k)), f"CUDA multi-run decay mismatch on {k}"
