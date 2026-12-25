"""GPU engines reproduce the CPU walker for walker.  Skipped without a GPU.

`device="gpu"` uses CUDA where there is an NVIDIA driver and Apple Metal where there is an Apple GPU, so these
tests run on both; with EZG_BACKEND=hip it uses the AMD backend (ROCm), held to CUDA's exact bar (float64 on the device).  MSL has no double precision (Apple silicon GPUs do not implement fp64), so on Metal the
segment clock is a fixed-point 64-bit integer (`_py2msl.integer_clock`) and the segment end is an int64 computed
on the host from the float64 `tau` (`_py2msl.clock_threshold`); reaction choice and the waiting time's `-ln` are
exact integer arithmetic on both backends.  The one known remaining difference on Metal is the single-precision
division of the waiting time by the total rate, whose rounding with fast math off has not been checked on a Mac
(docs/KNOWN_ISSUES.md #19).  The last Mac measurement (99.976-100 % of walkers identical) predates the integer
clock, so until a Mac run shows exact agreement CUDA is held to exact walker-for-walker equality and Metal to a
small window of disagreement (MIN_IDENTICAL, MAX_EVENT_DIFF below).
"""
import os

import pytest

import ezgillespz as gg

from ezgillespz import _metal

SIM = CUDA = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"   # CUDA's own simulator
try:
    from ezgillespz._cuda import CUDA_IMPORT_ERROR, cuda as _cuda

    HAVE_CUDA = CUDA_IMPORT_ERROR is None and bool(_cuda.is_available())
except Exception:
    HAVE_CUDA = False

HAVE_HIP = False                         # AMD: opt-in with EZG_BACKEND=hip (device="gpu" then resolves to HIP)
if not HAVE_CUDA and os.environ.get("EZG_BACKEND", "").strip().lower() in ("hip", "amd", "rocm"):
    try:
        from ezgillespz._hip import HipBackend

        HAVE_HIP = HipBackend.is_available()
    except Exception:
        HAVE_HIP = False
METAL = (not HAVE_CUDA) and (not HAVE_HIP) and _metal.is_available()
EXACT = HAVE_CUDA or HAVE_HIP            # float64 on the device: held to exact walker-for-walker equality
pytestmark = pytest.mark.skipif(not (HAVE_CUDA or HAVE_HIP or METAL), reason="no CUDA, HIP or Metal GPU")
ENGINES = gg.ENGINES

# Metal: how many walkers must be identical, and how close the total event count
MIN_IDENTICAL = 0.995
MAX_EVENT_DIFF = 1e-5


def _assert_agrees(c, g, what):
    """CUDA and HIP reproduce the CPU exactly; Metal agrees to within the window kept until a Mac run (KNOWN_ISSUES #19)."""
    if EXACT:
        assert (c["X"] == g["X"]).all() and (c["events"] == g["events"]).all(), what
    else:
        assert _same(c, g).mean() >= MIN_IDENTICAL, what
        rel = abs(c["events"].sum() - g["events"].sum()) / max(c["events"].sum(), 1)
        assert rel <= MAX_EVENT_DIFF, what


def _same(c, g):
    """Walkers that finished with the same counts and the same number of events."""
    return ((c["X"] == g["X"]).all(axis=1) & (c["events"] == g["events"]))


@pytest.mark.parametrize("kind", ENGINES)
def test_gpu_equals_cpu(kind):
    m = gg.load_net("exmisa")
    tau = gg.prepare(m, 30 if CUDA else 2000)
    X = gg.tile(m.x0, 8 if CUDA else 4096)
    c = gg.make_engine(m, kind, "cpu").segment(X, 7, tau)
    g = gg.make_engine(m, kind, "gpu").segment(X, 7, tau)
    if EXACT:
        assert (c["X"] == g["X"]).all() and (c["events"] == g["events"]).all()
    else:
        identical = _same(c, g).mean()
        rel = abs(c["events"].sum() - g["events"].sum()) / max(c["events"].sum(), 1)
        assert identical >= MIN_IDENTICAL, "%s: only %.3f%% of walkers identical" % (kind, identical * 100)
        assert rel <= MAX_EVENT_DIFF, "%s: event totals differ by %.2e" % (kind, rel)


@pytest.mark.parametrize("layout", ["sums", "scan", "slots", "core", "all"])
def test_gpu_layouts_equal_cpu(layout):
    """Every item-major layout, with and without unsigned indices, gives the CPU's walkers; a functional model
    covers the arrays only functional rate laws use."""
    for name in ("Motivating_example", "toggle2_fn"):
        m = gg.load_net(name)
        tau = gg.prepare(m, 30 if SIM else 2000)
        X = gg.tile(m.x0, 8 if SIM else 4096)
        c = gg.make_engine(m, "compact", "cpu").segment(X, 5, tau)
        for unsigned in (False, True):
            g = gg.make_engine(m, "compact", "gpu", layout=layout, unsigned=unsigned).segment(X, 5, tau)
            _assert_agrees(c, g, (name, layout, unsigned))


def test_gpu_sorted_slots_equal_cpu():
    m = gg.load_net("Motivating_example")
    tau = gg.prepare(m, 30 if SIM else 2000)
    X = gg.tile(m.x0, 8 if SIM else 4096)
    c = gg.make_engine(m, "compact", "cpu", sort=True).segment(X, 6, tau)
    g = gg.make_engine(m, "compact", "gpu", sort=True, layout="scan", unsigned=True).segment(X, 6, tau)
    _assert_agrees(c, g, "sorted slots")


@pytest.mark.parametrize("kind", ("generated", "compact"))
def test_gpu_functional_rates(kind):
    m = gg.load_net("toggle2_fn")
    tau = gg.prepare(m, 30 if CUDA else 2000)
    X = gg.tile(m.x0, 8 if CUDA else 4096)
    c = gg.make_engine(m, kind, "cpu").segment(X, 3, tau)
    g = gg.make_engine(m, kind, "gpu").segment(X, 3, tau)
    if EXACT:
        assert (c["X"] == g["X"]).all(), kind
    else:
        assert _same(c, g).mean() >= MIN_IDENTICAL, kind


@pytest.mark.skipif(not EXACT, reason="nf.dmath rates are the CPU, CUDA and HIP paths (Metal keeps math.*)")
@pytest.mark.parametrize("kind", ("generated", "compact"))
def test_gpu_dmath_rates_equal_cpu(kind):
    """hill3_fn: every rate reads three observables (none tabulated), with a Hill exponent of 2.3 and exp, ln, tanh.
    With nf.dmath in the rate code (bng_expr.source det=True) GPU = CPU walker for walker; with libm / libdevice the
    rates differed in the last bit (17 % of values on an RTX 5070 Ti)."""
    m = gg.load_net(os.path.join(os.path.dirname(gg.__file__), "..", "models", "hill3_fn.net"))
    tau = gg.prepare(m, 30 if SIM else 2000)
    X = gg.tile(m.x0, 8 if SIM else 4096)
    c = gg.make_engine(m, kind, "cpu").segment(X, 7, tau)
    g = gg.make_engine(m, kind, "gpu").segment(X, 7, tau)
    assert (c["X"] == g["X"]).all() and (c["events"] == g["events"]).all(), kind


@pytest.mark.skipif(not HAVE_CUDA, reason="nf.dmath rates are the CPU and CUDA paths (Metal keeps math.*)")
@pytest.mark.parametrize("kind,opts", (("compact", {"thin": True}), ("generated", {"exact_choice": True})))
def test_gpu_dmath_rates_equal_cpu_thinned(kind, opts):
    """As above on the thinned engines (ezgillespz.thinning): compact with its functional-rate groups thinned, and the
    generated walker patched for the exact choice."""
    m = gg.load_net(os.path.join(os.path.dirname(gg.__file__), "..", "models", "hill3_fn.net"))
    tau = gg.prepare(m, 30 if SIM else 2000)
    X = gg.tile(m.x0, 8 if SIM else 4096)
    c = gg.make_engine(m, kind, "cpu", **opts).segment(X, 7, tau)
    g = gg.make_engine(m, kind, "gpu", **opts).segment(X, 7, tau)
    assert (c["X"] == g["X"]).all() and (c["events"] == g["events"]).all(), kind


@pytest.mark.parametrize("name", ("exmisa", "toggle2_fn"))
def test_gpu_wrap_guard_equals_cpu(name):
    """The generated walker with the exact wrap guard (guard=True, default off): GPU = CPU walker for walker, and both
    = the unguarded walker (no walker is flagged here); the count line's case flags every walker on both devices."""
    from ezgillespz import codegen_kernel as cg, species_kernel as sk
    m = gg.load_net(name)
    tau = gg.prepare(m, 30 if CUDA else 2000)
    X = gg.tile(m.x0, 8 if CUDA else 4096)
    c = cg.CpuEngineG(m, guard=True).segment(X, 4, tau)
    g = gg.make_engine(m, "generated", "gpu", guard=True).segment(X, 4, tau)
    u = gg.make_engine(m, "generated", "gpu").segment(X, 4, tau)
    assert (c["X"] == g["X"]).all() and (c["events"] == g["events"]).all(), name
    assert (u["X"] == g["X"]).all() and (u["events"] == g["events"]).all(), name
    if SIM:
        return                   # the simulator keeps counts in numpy int32 (they wrap); numba's CUDA counts are int64
    m2 = gg.NetModel("begin species\n 1 X %d\nend species\nbegin reactions\n 1 0 1 1.0\nend reactions\n" % ((1 << 31) - 3), "c")
    m2.set_scale(0)
    X2 = gg.tile(m2.x0, 8)
    c2 = cg.CpuEngineG(m2, guard=True).segment(X2, 1, 20.0)
    g2 = gg.make_engine(m2, "generated", "gpu", guard=True).segment(X2, 1, 20.0)
    assert (c2["events"] == sk.OVERFLOW).all() and (g2["events"] == sk.OVERFLOW).all()


@pytest.mark.parametrize("name", ("birth_death", "schlogl", "exmisa"))
def test_gpu_species_wrap_guard_equals_cpu(name):
    """The species kernel with the exact wrap guard (guard=True, default off): GPU = CPU walker for walker, and both =
    the unguarded GPU kernel (no walker is flagged here); a case that must flag flags every walker on both devices."""
    import numpy as np
    from ezgillespz import species_kernel as sk
    m = gg.load_net(name)
    tau = gg.prepare(m, 30 if CUDA else 2000)
    X = gg.tile(m.x0, 8 if CUDA else 4096)
    c = sk.CpuEngine3(m, guard=True).segment(X, 4, tau)
    g = gg.make_engine(m, "species-centred", "gpu", guard=True).segment(X, 4, tau)
    u = gg.make_engine(m, "species-centred", "gpu").segment(X, 4, tau)
    assert (c["X"] == g["X"]).all() and (c["events"] == g["events"]).all() and (c["max_total"] == g["max_total"]).all(), name
    assert (u["X"] == g["X"]).all() and (u["events"] == g["events"]).all(), name
    # the demo of KNOWN_ISSUES #35 at K1 = 3.5e18 (6 K1 wraps): every walker flags on both devices
    m2 = gg.NetModel("begin parameters\n 1 k0 1.0\n 2 k1 1.0\nend parameters\nbegin species\n 1 X 2\nend species\n"
                     "begin reactions\n 1 0 1 k0\n 2 1,1,1 1,1 k1\nend reactions\n", "demo")
    m2.set_scale(0)
    m2.K[1] = np.uint64(3500000000000000000)
    X2 = gg.tile(m2.x0, 8)
    c2 = sk.CpuEngine3(m2, guard=True).segment(X2, 5, 20.0)
    g2 = gg.make_engine(m2, "species-centred", "gpu", guard=True).segment(X2, 5, 20.0)
    assert (c2["events"] == sk.OVERFLOW).all() and (g2["events"] == sk.OVERFLOW).all()


@pytest.mark.parametrize("name", ("schlogl", "schlogl_fn", "Motivating_example"))
def test_gpu_more_models(name):
    m = gg.load_net(name)
    tau = gg.prepare(m, 30 if CUDA else 2000)
    X = gg.tile(m.x0, 8 if CUDA else 2048)
    c = gg.make_engine(m, "compact", "cpu").segment(X, 5, tau)
    g = gg.make_engine(m, "compact", "gpu").segment(X, 5, tau)
    if EXACT:
        assert (c["X"] == g["X"]).all(), name
    else:
        assert _same(c, g).mean() >= MIN_IDENTICAL, name


def test_gpu_engine_selection():
    """device='gpu' picks the backend this machine has; 'metal' / 'cuda' force one."""
    from ezgillespz._backend import CudaBackend, MetalBackend, get_backend

    m = gg.load_net("exmisa")
    gg.prepare(m, 100)
    assert gg.gpu_backend() == ("cuda" if HAVE_CUDA else "hip" if HAVE_HIP else "metal")
    assert type(gg.make_engine(m, "compact", "gpu")).__name__ == "GpuEngine5"
    if METAL:
        assert isinstance(gg.make_engine(m, "compact", "metal").backend, MetalBackend)
        assert isinstance(get_backend("cuda"), CudaBackend)      # constructible; not usable here
    if HAVE_CUDA:
        assert isinstance(gg.make_engine(m, "compact", "cuda").backend, CudaBackend)
    if HAVE_HIP:
        from ezgillespz._hip import HipBackend
        assert isinstance(gg.make_engine(m, "compact", "hip").backend, HipBackend)

@pytest.mark.parametrize("species,rules", [("scan", "generated"), ("bitmap", "generated"), ("scan", "incr"), ("bitmap", "incr")])
def test_gpu_rule_level_equals_cpu(species, rules):
    """The rule-level engine (not offered by make_engine, but used by the weighted-ensemble loop and the benchmarks)
    reproduces the CPU walker for walker on CUDA. Its CUDA entry has a skip-flagged-walker guard the other engines
    lack, which is where a code-generation slip once went unnoticed."""
    if not HAVE_CUDA:
        pytest.skip("Metal: the rule kernel amplifies a one-ulp waiting-time difference (KNOWN_ISSUES)")
    import numpy as np
    from ezgillespz import rule_kernel as rk
    rm = rk.RuleModel.load(os.path.join(gg.MODELS_DIR, "rules"), "bcr")
    m = rm.net
    tau = (30.0 if CUDA else 2000.0) / m.propensities(m.x0)[0].sum()
    rk.choose_scale(rm, tau, 6)
    X = np.tile(m.x0, (16 if CUDA else 4096, 1)).astype(np.int32)
    c = rk.CpuEngineR(rm, m.ns, species=species, rules=rules).segment(X.copy(), 3, tau, 1)
    g = rk.GpuEngineR(rm, m.ns, species=species, rules=rules).segment(X.copy(), 3, tau, 1)
    assert c["flag"] is None and g["flag"] is None
    assert (c["X"] == g["X"]).all() and (c["events"] == g["events"]).all()


@pytest.mark.parametrize("species", ["scan", "bitmap"])
def test_gpu_rule_level_slots_equal_cpu(species):
    """GpuEngineR.segment_slots, the hand-over the weighted-ensemble loop uses, reproduces CpuEngineR.segment_slots."""
    if not HAVE_CUDA:
        pytest.skip("Metal: the rule kernel amplifies a one-ulp waiting-time difference (KNOWN_ISSUES)")
    import numpy as np
    from ezgillespz import rule_kernel as rk
    rm = rk.RuleModel.load(os.path.join(gg.MODELS_DIR, "rules"), "egfr")
    m = rm.net
    tau = (30.0 if CUDA else 2000.0) / m.propensities(m.x0)[0].sum()
    rk.choose_scale(rm, tau, 6)
    X = np.tile(m.x0, (8 if CUDA else 4096, 1)).astype(np.int32)
    c = rk.CpuEngineR(rm, m.ns, species=species)
    g = rk.GpuEngineR(rm, m.ns, species=species)
    a = c.segment_slots(*c.pack(X), 4, tau)
    b = g.segment_slots(*g.pack(X), 4, tau)
    assert a["flag"] is None and b["flag"] is None
    for key in ("SID", "CNT", "N", "events"):
        assert np.array_equal(a[key], b[key]), key


def test_gpu_weighted_ensemble_with_rule_engine():
    """The weighted-ensemble loop runs with a rule-level engine on the GPU (it needs GpuEngineR.segment_slots)."""
    import numpy as np
    from ezgillespz import rule_kernel as rk, weighted_ensemble as we
    rm = rk.RuleModel.load(os.path.join(gg.MODELS_DIR, "rules"), "egfr")
    m = rm.net
    tau = 20.0 / m.propensities(m.x0)[0].sum()
    sim = we.WeightedEnsemble(m, np.ones((1, m.ns)), we.RectBins([np.arange(0.0, 1e9, 1e8)]), 4, tau,
                              engine="rule", device="gpu", rule_model=rm, seed=3)
    sim.run(2)
    assert np.isclose(sim.w.sum(), 1.0) and sim.engine.kind == "rule"


@pytest.mark.parametrize("kind", ["compact", "generated", "rule"])
def test_gpu_reused_buffers_across_segments(kind):
    """With reuse_workspace=True engines keep their device buffers between segments; later segments, which start on
    buffers holding the previous segment's leftovers, still reproduce the CPU. release() drops them."""
    import numpy as np
    from ezgillespz import compact_kernel as ck, codegen_kernel as cg, rule_kernel as rk
    if kind == "rule":
        rm = rk.RuleModel.load(os.path.join(gg.MODELS_DIR, "rules"), "egfr")
        m = rm.net
        tau = (30.0 if SIM else 1000.0) / m.propensities(m.x0)[0].sum()
        rk.choose_scale(rm, tau, 6)
        g, c = rk.GpuEngineR(rm, m.ns, reuse_workspace=True), rk.CpuEngineR(rm, m.ns)
    else:
        m = gg.load_net("Motivating_example" if kind == "compact" else "exmisa")
        tau = gg.prepare(m, 30 if SIM else 1000)
        if kind == "compact":
            cap = ck.capacity_for(m.ns, m.ns)
            g, c = ck.GpuEngine5(m, cap, reuse_workspace=True), ck.CpuEngine5(m, cap)
        else:
            g, c = cg.GpuEngineG(m, reuse_workspace=True), cg.CpuEngineG(m, simd=False)
    X = np.tile(m.x0, (8 if SIM else 2048, 1)).astype(np.int32)
    for seg in range(3):
        a, b = g.segment(X, 10 + seg, tau), c.segment(X, 10 + seg, tau)
        assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["events"], b["events"]), seg
        X = b["X"]
    g.release()


def test_gpu_count_handover_rejects_wide_counts():
    """Under CUDA the slot counts cross the bus as int32: a count of 2^31 raises instead of wrapping."""
    if not HAVE_CUDA:
        pytest.skip("the int32 hand-over is CUDA's")
    import numpy as np
    from ezgillespz import compact_kernel as ck
    m = gg.load_net("birth_death")
    gg.prepare(m, 100)
    g = ck.GpuEngine5(m, 16)
    SID, CNT, N = g.pack(np.tile(m.x0, (2, 1)).astype(np.int32))
    CNT = CNT.astype(np.int64)
    CNT[0, 0] = 2 ** 31
    with pytest.raises(ValueError, match="2\\^31"):
        g.segment_slots(SID, CNT, N, 1, 0.1)


@pytest.mark.parametrize("species", ["scan", "bitmap"])
def test_gpu_rule_level_segment_slots_equals_cpu(species):
    if not HAVE_CUDA:
        pytest.skip("Metal")
    import numpy as np
    from ezgillespz import rule_kernel as rk
    rm = rk.RuleModel.load(os.path.join(gg.MODELS_DIR, "rules"), "bcr")
    m = rm.net
    tau = (30.0 if CUDA else 2000.0) / m.propensities(m.x0)[0].sum()
    rk.choose_scale(rm, tau, 6)
    X = np.tile(m.x0, (16 if CUDA else 4096, 1)).astype(np.int32)
    ce = rk.CpuEngineR(rm, m.ns, species=species, rules="generated")
    ge = rk.GpuEngineR(rm, m.ns, species=species, rules="generated")
    cs = ce.pack(X.copy()); gs = ge.pack(X.copy())
    for k in range(2):
        c = ce.segment_slots(*cs, 11 + k, tau, 1)
        g = ge.segment_slots(*gs, 11 + k, tau, 1)
        assert c["flag"] is None and g["flag"] is None
        assert (c["N"] == g["N"]).all() and (c["events"] == g["events"]).all()
        assert (ce.unpack(c["SID"], c["CNT"], c["N"]) == ge.unpack(g["SID"], g["CNT"], g["N"])).all()
        cs = (c["SID"], c["CNT"], c["N"]); gs = (g["SID"], g["CNT"], g["N"])


@pytest.mark.parametrize("kind", ["species-centred", "compact", "generated"])
def test_gpu_we_max_launch_events(kind):
    """KNOWN_ISSUES #40: with max_launch_events the launch split comes from the expected events only, so two GPU
    weighted-ensemble runs in one process (the first one compiling the kernel) are bit-identical, and the CPU with
    the same option reproduces them walker for walker (CUDA; Metal keeps a window, see the module docstring).
    sort=False: the CPU deals sorted walkers out to its threads, so with sorting the two devices order walkers differently."""
    import numpy as np
    from ezgillespz import weighted_ensemble as we
    m = gg.load_net("schlogl")

    # The small sizes on CUDA, the simulator AND a real card: launches per iteration grow with max_launch_events=40
    # (1, 98, 163, 302, ...), so 24 walkers/bin x 40 iterations, run twice on the GPU and once on the CPU, took a real
    # card past the suite's 1800 s watchdog; 8 x 6 already needs several launches (max(u0) > 1) and takes ~2 min.
    small = SIM or HAVE_CUDA

    def run(device):
        sim = we.WeightedEnsemble(m, [[1.0]], we.RectBins([np.arange(100.0, 400, 10.0)]), 8 if small else 24, 0.25,
                                  target=lambda pc: pc[:, 0] >= 400, engine=kind, device=device, seed=11, sort=False,
                                  max_launch_events=40)
        used = []
        orig = sim.engine.chunks
        sim.engine.chunks = lambda e: used.append(orig(e)) or used[-1]
        sim.run(6 if small else 40)
        return sim, used

    g0, u0 = run("gpu")
    g1, u1 = run("gpu")
    assert max(u0) > 1 and u0 == u1, (u0, u1)
    assert g0.events == g1.events and np.array_equal(g0.w, g1.w) and np.array_equal(g0.ens.dense(), g1.ens.dense())
    if EXACT:
        c, uc = run("cpu")
        assert uc == u0
        assert c.events == g0.events and np.array_equal(c.w, g0.w) and np.array_equal(c.ens.dense(), g0.ens.dense())
