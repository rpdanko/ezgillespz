"""CPU engines: agreement with each other, internal consistency, and exact answers."""
import math
import numpy as np
import pytest
import ezgillespz as gg
from ezgillespz import compact_kernel as ck, kernel_variant as kv


@pytest.fixture(scope="module")
def exmisa():
    m = gg.load_net("exmisa")
    tau = gg.prepare(m, 300)
    return m, tau


def test_generated_equals_reaction_centred(exmisa):
    """Both pick the reaction from running sums in reaction order with the same two random numbers per event,
    so they must agree walker for walker."""
    m, tau = exmisa
    X = gg.tile(m.x0, 200)
    a = gg.make_engine(m, "generated", "cpu").segment(X, 5, tau)
    b = gg.make_engine(m, "reaction-centred", "cpu").segment(X, 5, tau)
    assert (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all()


@pytest.mark.parametrize("kind", ["compact", "species-centred", "reaction-centred"])
def test_state_consistent_after_run(exmisa, kind):
    """Everything a kernel maintains incrementally (sums, trees, bitmaps, slots) equals a rebuild from the counts."""
    m, tau = exmisa
    o = gg.make_engine(m, kind, "cpu").segment(gg.tile(m.x0, 128), 3, tau)
    assert o["consistent"] is True
    assert (o["events"] > 0).all()


def test_reproducible(exmisa):
    m, tau = exmisa
    e = gg.make_engine(m, "compact", "cpu")
    X = gg.tile(m.x0, 64)
    assert (e.segment(X, 9, tau)["X"] == e.segment(X, 9, tau)["X"]).all()


def test_unsigned_index_variant_identical(exmisa):
    """Unsigned indices (the CPU default) give the walkers of signed indices, by either way of building them."""
    m, tau = exmisa
    X = gg.tile(m.x0, 64)
    a = ck.CpuEngine5(m, 16, unsigned=False).segment(X, 4, tau)
    b = kv.make().CpuEngine5(m, 16, unsigned=False).segment(X, 4, tau)
    c = ck.CpuEngine5(m, 16).segment(X, 4, tau)
    assert (a["X"] == b["X"]).all() and (a["X"] == c["X"]).all() and (a["events"] == c["events"]).all()


def test_sort_slots():
    """Sorted slot tables hold the same state, in order of copy number (ties by species number)."""
    m = gg.load_net("Motivating_example")
    gg.prepare(m, 100)
    rng = np.random.default_rng(3)
    X = np.zeros((50, m.ns), np.int32)
    k = min(40, m.ns)
    X[:, :k] = np.where(rng.random((50, k)) < 0.3, rng.integers(1, 6, (50, k)), 0)
    e = ck.CpuEngine5(m, 48)
    SID, CNT, N = e.pack(X)
    S2, C2 = ck.sort_slots(SID, CNT, N)
    assert (e.unpack(SID, CNT, N) == e.unpack(S2, C2, N)).all()
    for i in range(len(N)):
        k = N[i]
        assert (np.diff(C2[i, :k]) <= 0).all()
        same = np.diff(C2[i, :k]) == 0
        assert (np.diff(S2[i, :k])[same] > 0).all()


def test_sorted_slots_consistent_and_unbiased(exmisa):
    """With sorted slots the kernel's stored state stays consistent, and the distribution is unchanged."""
    m, tau = exmisa
    X = gg.tile(m.x0, 4000)
    a = ck.CpuEngine5(m, 16).segment(X, 21, tau)
    b = ck.CpuEngine5(m, 16, sort=True).segment(X, 22, tau)
    assert b["consistent"] is True
    ma, mb = a["X"].mean(0), b["X"].mean(0)
    se = np.sqrt(a["X"].var(0) / len(X) + b["X"].var(0) / len(X))
    keep = se > 0
    assert (np.abs(ma - mb)[keep] < 5 * se[keep]).all()


@pytest.mark.parametrize("kind", gg.ENGINES)
def test_birth_death_is_poisson(kind):
    """0 -> A at rate 20, A -> 0 at rate 1 per molecule, from A = 0: A(T) is Poisson with mean 20 (1 - e^-T)."""
    m = gg.load_net("birth_death")
    m.set_scale(40)
    n, T = 20000, 2.0
    X = gg.make_engine(m, kind, "cpu").segment(gg.tile(m.x0, n), 11, T)["X"][:, 0]
    lam = 20 * (1 - math.exp(-T))
    assert abs(X.mean() - lam) < 4 * math.sqrt(lam / n)
    assert abs(X.var() - lam) < 4 * lam * math.sqrt(2.0 / n) + 0.05


def test_functional_tables_match_evaluation():
    """Lookup tables and in-kernel evaluation of a functional rate give identical walkers from the same seeds."""
    m = gg.load_net("schlogl_fn")
    tau = gg.prepare(m, 300)
    X = gg.tile(m.x0, 128)
    for kind in ("generated", "compact"):
        m.set_tables(True); a = gg.make_engine(m, kind, "cpu").segment(X, 2, tau)["X"]
        m.set_tables(False); b = gg.make_engine(m, kind, "cpu").segment(X, 2, tau)["X"]
        m.set_tables(True)
        assert (a == b).all(), kind


NEGKEY = ("begin species\n 1 A 5\n 2 B 5\nend species\n"
          "begin groups\n 1 d 1*1,-1*2\n 2 e 1*2,-1*1\nend groups\n"
          "begin functions\n 1 f() if((d < 0.0), 4.0, 0.25)\n"
          " 2 g() 0.25 + 0.5*if((d < 0.0), 1.0, 0.0) + 0.25*if((e < 0.0), 1.0, 0.0)\nend functions\n"
          "begin reactions\n 1 0 1 1.0\n 2 0 2 1.0\n 3 1 0 f()\n 4 2 0 g()\nend reactions\n")


def test_functional_tables_match_evaluation_for_a_negative_observable():
    """An observable with a negative weight can go below zero; the table is then not read (it starts at zero) and
    the rate is evaluated, so tables on and off still give identical walkers. One- and two-observable tables."""
    m = gg.NetModel(NEGKEY, "negkey")
    tau = gg.prepare(m, 300)
    X = gg.tile(m.x0, 512)
    for kind in ("generated", "compact"):
        m.set_tables(True)
        assert m.ft_obs[0] >= 0 and m.ft_obs2[0] < 0 and m.ft_obs2[1] >= 0          # f: one observable, g: two
        a = gg.make_engine(m, kind, "cpu").segment(X, 2, tau)
        m.set_tables(False); b = gg.make_engine(m, kind, "cpu").segment(X, 2, tau)
        m.set_tables(True)
        assert a["X"] is not None and b["X"] is not None, kind
        d = b["X"][:, 0].astype(np.int64) - b["X"][:, 1]
        assert (d < 0).any() and (d > 0).any(), kind                                # both signs were visited
        assert (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all(), kind


def test_functional_rates_rejected_by_species_and_reaction_kernels():
    m = gg.load_net("schlogl_fn")
    gg.prepare(m, 100)
    for kind in ("species-centred", "reaction-centred"):
        with pytest.raises(ValueError):
            gg.make_engine(m, kind, "cpu")


def test_compact_capacity_flag():
    """A walker that needs more slots than the capacity is flagged, never silently wrong."""
    m = gg.load_net("Motivating_example")
    tau = gg.prepare(m, 3000)
    o = ck.CpuEngine5(m, 16).segment(gg.tile(m.x0, 32), 1, tau)
    assert o["flag"] in (None, "capacity")
    if o["flag"] == "capacity":
        assert o["X"] is None


def test_unsigned_species_and_reaction_kernels_identical(exmisa):
    """Unsigned indices (now the default) give the walkers of signed indices in the species- and reaction-centred
    kernels, and the stored state stays consistent."""
    from ezgillespz import species_kernel as sk, network as nw
    m, tau = exmisa
    X = gg.tile(m.x0, 64)
    for make in (lambda u: sk.CpuEngine3(m, 6, unsigned=u), lambda u: nw.CpuEngine2(m, 6, unsigned=u)):
        a = make(False).segment(X, 4, tau, count=True)
        b = make(True).segment(X, 4, tau, count=True)
        assert (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all() and (a["counts"] == b["counts"]).all()
        assert b["consistent"] is True


@pytest.mark.parametrize("name", ["exmisa", "erk_activation"])
def test_generated_styles_identical(name):
    """Every generated-code style (cumulative, fused tree, blocked, cached propensities) gives the same walkers."""
    from ezgillespz import codegen_kernel as cg
    m = gg.load_net(name)
    tau = gg.prepare(m, 300)
    X = gg.tile(m.x0, 64)
    ref = cg.CpuEngineG(m, style="stored").segment(X, 6, tau)
    for style in ("twopass", "tree", "blocked", "incremental", "incremental_chain", "incremental_blocked"):
        o = cg.CpuEngineG(m, style=style).segment(X, 6, tau)
        assert (o["X"] == ref["X"]).all() and (o["events"] == ref["events"]).all(), style


def test_native_cpu_ops_match_portable():
    """Where the CPU's native popcount and high product could be built (they are checked when built), they equal the
    portable helpers."""
    import numba as nb
    from ezgillespz import _cpu, species_kernel as sk
    popc, mulhi = _cpu.cpu_intrinsics()
    rng = np.random.default_rng(5)
    a = rng.integers(0, np.iinfo(np.uint64).max, 300, dtype=np.uint64, endpoint=True) >> rng.integers(0, 64, 300).astype(np.uint64)
    b = rng.integers(0, np.iinfo(np.uint64).max, 300, dtype=np.uint64, endpoint=True)
    for fn, ref, k in ((mulhi, sk._mulhi, 2), (popc, sk._popc, 1)):
        if fn is None:
            continue

        @nb.njit
        def call(x, y):
            return fn(x, y) if k == 2 else fn(x)
        g = nb.njit(ref)
        for x, y in zip(a, b):
            assert int(call(x, y)) == int(g(*((x, y)[:k])))


@pytest.mark.parametrize("name", ["birth_death", "schlogl", "exmisa"])
def test_simd_generated_walker_identical(name):
    """The 8-lane SIMD walker (ezgillespz._simd) gives the scalar walker's results in every array, for a number of
    walkers that is not a multiple of 8, over two chunks."""
    pytest.importorskip("llvmlite")
    from ezgillespz import _simd, codegen_kernel as cg
    m = gg.load_net(name)
    tau = gg.prepare(m, 300)
    if not _simd.usable(m):
        pytest.skip("SIMD does not apply here (EZG_SIMD=0, RK_CLOCK=libm or the model)")
    try:
        w = _simd.SimdWalker(m)
    except Exception as e:                                  # pragma: no cover - depends on the installation
        pytest.skip("llvmlite JIT unavailable: %s" % e)
    eng = cg.CpuEngineG(m, simd=False)
    A, B = eng._probe(45, tau, 3), eng._probe(45, tau, 3)
    for _ in range(2):
        eng._run(*A, tau / 2, eng.FT)
        w.run(*B, tau / 2, threads=3)
    for a, b in zip(A, B):
        assert np.array_equal(a, b)
    A, B = eng._probe(48, tau, 4), eng._probe(48, tau, 4)        # a multiple of 8, with int64 counts handed in
    B[0] = B[0].astype(np.int64)
    eng._run(*A, tau, eng.FT)
    w.run(*B, tau)
    for a, b in zip(A, B):
        assert np.array_equal(a, b)
    on = cg.CpuEngineG(m, simd=True)
    assert on.simd is not None
    a = eng.segment(gg.tile(m.x0, 77), 5, tau, chunks=2)
    b = on.segment(gg.tile(m.x0, 77), 5, tau, chunks=2)
    for k in ("X", "events", "max_total"):
        assert np.array_equal(a[k], b[k]), k


def test_generated_auto_style_compile_budget():
    """The automatic CPU style caches propensities only for small dependency graphs (Numba's compile time grows with
    the refresh code); the cached block form, asked for explicitly, gives the cumulative form's walkers."""
    from ezgillespz import codegen_kernel as cg
    assert cg._resolved_style(gg.load_net("exmisa"), "auto", None, "cpu")[0] == "incremental_chain"
    assert cg._resolved_style(gg.load_net("erk_activation"), "auto", None, "cpu")[0] == "tree"
    m = gg.load_net("sir_ring_20")
    assert cg._resolved_style(m, "auto", None, "cpu")[0] == "tree"
    tau = gg.prepare(m, 200)
    X = gg.tile(m.x0, 32)
    a = cg.CpuEngineG(m, style="incremental_blocked", simd=False).segment(X, 8, tau)
    b = cg.CpuEngineG(m, style="stored", simd=False).segment(X, 8, tau)
    assert (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all()


def test_too_deep_style_raises_clearly():
    """The residual chain nests one branch per reaction; past Python's 100 levels the error says so."""
    from ezgillespz import codegen_kernel as cg
    m = gg.load_net("sir_ring_20")
    m.set_scale(40)
    with pytest.raises(ValueError, match="100 levels"):
        cg.make_walker(m, "incremental_chain")


def test_gpu_generated_style_choice():
    """The GPU's automatic style weighs divergence: ExMISA fires about 8 different reactions per warp step, so the
    per-reaction refresh of cached propensities would run 8 times over and the cumulative form is kept; ERK fires
    about 2, and the cached form is chosen."""
    from ezgillespz import codegen_kernel as cg
    ex, erk = gg.load_net("exmisa"), gg.load_net("erk_activation")
    assert cg._resolved_style(ex, "auto", None, "gpu")[0] == "stored"
    est = cg._warp_costs(erk, ("blocked", "incremental_blocked"), 8)
    assert est["incremental_blocked"] < cg.GPU_CACHED_MARGIN * est["blocked"]      # the estimate favours caching ...
    assert cg._resolved_style(erk, "auto", None, "gpu")[0] == "blocked"           # ... but 442 edges exceed the budget


def _partner_deltas_reference(model, L):                               # the PR's per-bit Python version, unchanged
    from ezgillespz.species_kernel import U, U1
    ns, nr = model.ns, model.nr
    owners = []
    for c in range(ns):
        row = [o for o in range(ns) if (L.PRTB[c, o >> 6] >> U(o & 63)) & U1]
        owners.append(row)
    idx_dtype = np.uint16 if ns <= np.iinfo(np.uint16).max else np.int32
    op_partner = []; gc_one = np.full(ns, -1, np.int32)
    for c in range(ns):
        ps = [psp for psp in range(ns) if (L.OWNB[c, psp >> 6] >> U(psp & 63)) & U1]
        op_partner.extend(ps)
        qs = list(map(int, L.su_q[L.su_ptr[c]:L.su_ptr[c + 1]])) + list(map(int, L.sh_q[L.sh_ptr[c]:L.sh_ptr[c + 1]]))
        for k in range(int(L.op[c]), int(L.op[c + 1])):
            qs.extend(map(int, L.rq[L.prs[k]:L.prs[k + 1]]))
        if len(qs) == 1: gc_one[c] = qs[0]
    uptr, uowner, udelta = [0], [], []; cptr, cowner, cdelta, codv = [0], [], [], []
    for q in range(nr):
        dv = {int(model.si[e]): int(model.sv[e]) for e in range(int(model.sp[q]), int(model.sp[q + 1]))}
        acc = {}
        for c, dc in dv.items():
            base = int(L.tp[c])
            for kk, o in enumerate(owners[c]):
                acc[o] = acc.get(o, 0) + int(L.tK[base + kk]) * dc
        for o in sorted(acc):
            d = acc[o] & ((1 << 64) - 1)
            if d:
                od = dv.get(o, 0)
                if od: cowner.append(o); cdelta.append(d); codv.append(od)
                else: uowner.append(o); udelta.append(d)
        uptr.append(len(uowner)); cptr.append(len(cowner))
    return (np.asarray(op_partner or [0], idx_dtype), gc_one, np.asarray(uptr, np.int32), np.asarray(uowner or [0], idx_dtype),
            np.asarray(udelta or [0], np.uint64), np.asarray(cptr, np.int32), np.asarray(cowner or [0], idx_dtype),
            np.asarray(cdelta or [0], np.uint64), np.asarray(codv or [0], np.int32))


@pytest.mark.parametrize("name", ["exmisa", "Motivating_example", "metapop_sir_100", "egfr_net", "fceri_ji"])
def test_reaction_partner_deltas_match_reference(name):
    """The numpy partner-delta tables equal those of the first, per-bit Python version, array for array."""
    from ezgillespz import compact_kernel as ck
    from ezgillespz.species_kernel import Layout3
    m = gg.load_net(name)
    m.set_scale(40)
    L = Layout3(m, 6)
    for a, b in zip(ck._reaction_partner_deltas(m, L), _partner_deltas_reference(m, L)):
        assert a.dtype == b.dtype and np.array_equal(a, b)


def test_make_engine_defaults_and_auto_options():
    """make_engine keeps "compact" as its default; with kind="auto" each engine takes only its own options."""
    from ezgillespz import compact_kernel as ck, codegen_kernel as cg
    m = gg.load_net("exmisa")
    gg.prepare(m, 200)
    assert isinstance(gg.make_engine(m), ck.CpuEngine5)
    e = gg.make_engine(m, "auto", unsigned=True, sort=True, capacity=16)          # compact's options on a small model
    assert isinstance(e, cg.CpuEngineG)
    big = gg.load_net("Motivating_example")
    gg.prepare(big, 100)
    assert isinstance(gg.make_engine(big, "generated", simd=False), cg.CpuEngineG)
    assert isinstance(gg.make_engine(big, "auto", simd=False, unsigned=False), ck.CpuEngine5)  # simd is not compact's


def test_slot_count_grid_has_no_walker_limit():
    """The count hand-over launches a one-dimensional grid: no 65,535-block dimension to overflow at 10^6 walkers."""
    from ezgillespz import compact_kernel as ck
    for n, C in ((1, 1), (600_000, 128), (1_000_000, 512)):
        blocks, threads = ck._SlotCounts._grid(n, C)
        assert 1 <= blocks <= ck._SlotCounts.MAX_BLOCKS and threads == ck._SlotCounts.BLOCK


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="needs fork")
def test_simd_pools_survive_fork():
    """A forked child gets fresh thread pools (inherited executors have no threads and would never run work)."""
    import os
    from ezgillespz import _simd
    assert _simd._pool(2).submit(lambda: 3).result(timeout=10) == 3
    pid = os.fork()
    if pid == 0:                                            # child
        try:
            ok = _simd._pool(2).submit(lambda: 7).result(timeout=10) == 7
        except Exception:
            ok = False
        os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
def test_generated_compile_on_a_big_stack_thread(exmisa, monkeypatch):
    """Windows compiles the generated walker in a 255 MiB-stack thread (LLVM overflowed the 1 MB main-thread stack on
    egfr_net). Forced here on any platform: same walkers, and errors reach the caller."""
    from ezgillespz import codegen_kernel as cg
    assert cg._on_big_stack(lambda: 7, big=True) == 7
    with pytest.raises(ZeroDivisionError):
        cg._on_big_stack(lambda: 1 // 0, big=True)
    m, tau = exmisa
    X = gg.tile(m.x0, 200)
    a = gg.make_engine(m, "generated", "cpu").segment(X, 5, tau)
    monkeypatch.setattr(cg, "_CACHE", {})
    real = cg._on_big_stack
    calls = []
    monkeypatch.setattr(cg, "_on_big_stack", lambda fn: calls.append(1) or real(fn, big=True))
    b = cg.CpuEngineG(m).segment(X, 5, tau)
    assert calls and (a["X"] == b["X"]).all() and (a["events"] == b["events"]).all()


def test_big_stack_size_is_valid_on_windows():
    """CPython on Windows refuses threading.stack_size(n) for n >= 256 MiB (ValueError 'size not valid'); the 256 MB
    default of 4c55e96 failed every generated-engine test on the desktop. The size asked for on
    win32 must stay below that whatever stack_mb is; other platforms get stack_mb MiB unchanged."""
    from ezgillespz import codegen_kernel as cg
    for mb in (1, 64, 255, 256, 1024):
        assert 32768 <= cg._stack_bytes(mb, "win32") < 256 << 20
    import inspect
    default = inspect.signature(cg._on_big_stack).parameters["stack_mb"].default
    assert cg._stack_bytes(default, "win32") == default << 20      # the default itself is not silently capped
    assert cg._stack_bytes(256, "linux") == 256 << 20


def test_make_engine_refuses_generated_on_a_big_network(exmisa, monkeypatch):
    """kind="generated" on egfr_net (3,749 reactions) compiled for 5 h 40 min without finishing on the desktop:
    make_engine refuses it above GENERATED_MAX_REACTIONS and names the kernels to use instead, before
    any compile starts. Below the limit nothing changes; the engine classes themselves still build it."""
    m, tau = exmisa
    assert m.nr <= gg.GENERATED_MAX_REACTIONS
    monkeypatch.setattr(gg, "GENERATED_MAX_REACTIONS", m.nr - 1)          # exmisa stands in for a big network
    with pytest.raises(ValueError, match=r"refuses it above %d reactions \(this model has %d\).*compact.*ezgillespz\.nf"
                       % (m.nr - 1, m.nr)):
        gg.make_engine(m, "generated", "cpu")
    gg.make_engine(m, "compact", "cpu")                                     # the other kinds are untouched
    big = gg.load_net("egfr_net"); gg.prepare(big, 50)
    monkeypatch.setattr(gg, "GENERATED_MAX_REACTIONS", 1000)
    with pytest.raises(ValueError, match="this model has 3749"):
        gg.make_engine(big, "generated", "cpu")                             # refused at once, no compile


def test_simd_default_off_and_guard_skips_probe(exmisa, monkeypatch):
    """CpuEngineG defaults to simd=False (no probe on construction); guard=True skips the SIMD probe even for
    simd=None and refuses simd=True."""
    from ezgillespz import codegen_kernel as cg
    m, _ = exmisa
    def boom(*a, **kw):
        raise AssertionError("SIMD probe should not run")
    monkeypatch.setattr(cg.CpuEngineG, "_simd_matches", boom)
    monkeypatch.setattr(cg.CpuEngineG, "_simd_faster", boom)
    eng = cg.CpuEngineG(m)
    assert eng.simd is None and eng.simd_reason == "off"
    g_def = cg.CpuEngineG(m, guard=True)
    assert g_def.simd is None and g_def.simd_reason == "off"
    g_auto = cg.CpuEngineG(m, guard=True, simd=None)
    assert g_auto.simd is None and "guard=True" in g_auto.simd_reason
    with pytest.raises(ValueError, match="guard=True"):
        cg.CpuEngineG(m, guard=True, simd=True)


def test_codegen_overflowing_model_does_not_hang():
    """Building a default CpuEngineG (and simd=None) or calling _rounds on an overflowing model finishes quickly:
    overflowed walkers (EV < 0) are excluded from _rounds' progress and rate estimates, and guard=True skips SIMD."""
    import time
    from ezgillespz import codegen_kernel as cg
    # The wrap-guard test model: 0 -> X with X0 = 2^31 - 3 overflows int32 after 3 events under guard=True.
    m_guard = gg.NetModel(
        "begin species\n 1 X %d\nend species\nbegin reactions\n 1 0 1 1.0\nend reactions\n" % ((1 << 31) - 3),
        "ovf_guard",
    )
    m_guard.set_scale(0)
    t0 = time.perf_counter()
    eng_g = cg.CpuEngineG(m_guard, guard=True)
    assert eng_g.simd is None and eng_g.simd_reason == "off"
    eng_g_auto = cg.CpuEngineG(m_guard, guard=True, simd=None)
    assert eng_g_auto.simd is None and "guard=True" in eng_g_auto.simd_reason
    st = eng_g._probe(32, 1.0, 1)
    taus, _ = eng_g._rounds(st, 100)
    assert len(taus) == 1 and (st[2] < 0).all()
    assert time.perf_counter() - t0 < 20.0

    # An unguarded model whose propensity crosses 2^62 after a single event (X -> 2X at scale 2^61).
    m_ovf = gg.NetModel(
        "begin species\n 1 X 1\nend species\nbegin reactions\n 1 1 1,1 1.0\nend reactions\n",
        "ovf_unguarded",
    )
    m_ovf.set_scale(61)
    t1 = time.perf_counter()
    eng_def = cg.CpuEngineG(m_ovf)
    assert eng_def.simd is None and eng_def.simd_reason == "off"
    eng_auto = cg.CpuEngineG(m_ovf, simd=None)
    assert eng_auto.simd is None
    st2 = eng_def._probe(32, 1.0, 2)
    taus2, _ = eng_def._rounds(st2, 100)
    assert len(taus2) <= 2 and (st2[2] < 0).all()
    with pytest.raises(RuntimeError, match="overflowed or stopped"):
        eng_def._simd_faster(None)
    assert time.perf_counter() - t1 < 20.0

    # Mixed state in _rounds: one walker starts flagged (EV < 0) while another runs normally; done stays positive.
    m_ok = gg.load_net("birth_death")
    gg.prepare(m_ok, 100)
    eng_ok = cg.CpuEngineG(m_ok)
    st3 = eng_ok._probe(8, 1.0, 3)
    st3[2][0] = -(1 << 40)
    t2 = time.perf_counter()
    taus3, _ = eng_ok._rounds(st3, 20)
    assert len(taus3) >= 1 and (st3[2][1:] >= 20).any()
    assert time.perf_counter() - t2 < 10.0

