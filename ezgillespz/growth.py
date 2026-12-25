"""
Exact growth and division: cells whose volume grows with their mass, and host events (division, say) at the exact
event that triggers them, on the species-centred kernel (CPU, CUDA, and Apple Metal).

A growing cell's volume is V = M / m_ref, with M = sum_s w_s x_s an integer mass that every firing updates (a protein
count, amino acids, ...); the model's rate constants are those at M = m_ref. Rates scale with the volume per reaction:

  vc = 1   rate x 1/V   two-molecule reactions (the default for them)
  vc = 2   rate x V     synthesis that grows with the cell (the default for zero-order reactions, zero_order=True)
  vc = 0   unchanged    one-molecule reactions (and zero-order ones with zero_order=False)

Nothing is approximated: there are no volume levels or segments in the law. Each walker runs with the rate tables of a
mass bound (class-1 rates at M_lo <= M, class-2 rates at M_hi >= M) and the kernel thins every class-1/2 proposal to the
rate at the current mass (accept M_lo / M, or M / M_hi; species_kernel.build3(grow=True)). The bounds come from an
integer grid m_ref + k dm (dm = max(1, round(step m_ref))); `step` only sets how many proposals are rejected and how
often a walker stops to change bounds, never the answer - except that each level's class-1/2 constant
(K m_ref / M_lo or K M_hi / m_ref) is an integer on the model's scale, rounded once more (error up to 0.5 / K_level,
flagged against rate_tol as the base constants are; ~1e-13 at the scale prepare() picks). A walker stops right after the event that

  - brings its mass to divide_at (or its own stop mass): the cell divides there, at that event's exact time. By default
    every species but the fixed ($) ones is split binomially (p = 1/2) and the walker follows one daughter (a lineage,
    as in a mother machine); handler= replaces this;
  - fires a reaction listed in pause_rx: handler(X, idx, reason=3, t) acts on the cell (a chromosome finished, say);

and then runs on for the rest of its time (exact: the process is Markov). The binomial split draws from a generator
seeded by (seed, walker, division number), so a run is reproducible and the CPU and the GPU give the same walkers, as
for every kernel here (GPU = CPU walker for walker from the same seeds).

    import ezgillespz as gg
    from ezgillespz.growth import GrowthEngine
    m = gg.load_net("models/growing_cell.net"); gg.prepare(m, 500)            # the scale, at mass m_ref
    eng = GrowthEngine(m, mass="Mass", m_ref=40, divide_at=80, device="cpu")     # or device="gpu"
    out = eng.segment(gg.tile(m.x0, 4096), seed=1, tau=10.0)                     # X, events, divisions, mass, ...

With no reaction scaling with the volume, no divide_at and no pause_rx, the walkers are those of the species-centred
engine (make_engine(model, "species-centred")), draw for draw: the growth code adds no random number then.
Constant-rate reactions only (the species-centred kernel's own limit); three-molecule reactions need an explicit vc.
"""
import copy, ctypes, math, os, struct, threading, time
import numpy as np
from . import _inputs
import numba as nb

from . import species_kernel as sk

I64MAX = np.iinfo(np.int64).max
RATE_TABLES = ("Uc", "Hc", "su_K", "sh_K", "pK", "rK", "tK", "zK", "K", "suC", "zC")   # the tables that hold rate constants
_RATE_SET = frozenset(RATE_TABLES)
_NAMES = list(sk._STATIC_NAMES3)
_COMPILED = {}

_PCG64_MUL = 0x2360ED051FC65DA44385DF649FCCF645
_PCG64_MASK128 = (1 << 128) - 1
_FAST_RNG_TLS = threading.local()


@nb.njit(cache=False)
def _ss4_pcg64_u64s(ent_rows, out_u0, out_u1, out_u2, out_u3):
    """Bit-exact NumPy SeedSequence(ent_row, pool_size=4).generate_state(4, uint64)."""
    INIT_A = np.uint32(0x43B0D7E5)
    MULT_A = np.uint32(0x931E8875)
    INIT_B = np.uint32(0x8B51F9DD)
    MULT_B = np.uint32(0x58F38DED)
    MIX_L = np.uint32(0xCA01F9DD)
    MIX_R = np.uint32(0x4973F715)
    m, k = ent_rows.shape
    pool = np.empty(4, np.uint32)
    raw = np.empty(8, np.uint32)
    for r in range(m):
        hc = INIT_A
        for i in range(4):
            v = ent_rows[r, i] if i < k else np.uint32(0)
            v ^= hc
            hc = np.uint32(hc * MULT_A)
            v = np.uint32(v * hc)
            v ^= (v >> np.uint32(16))
            pool[i] = v
        for i_src in range(4):
            for i_dst in range(4):
                if i_src != i_dst:
                    v = pool[i_src] ^ hc
                    hc = np.uint32(hc * MULT_A)
                    v = np.uint32(v * hc)
                    v ^= (v >> np.uint32(16))
                    res = np.uint32(MIX_L * pool[i_dst] - MIX_R * v)
                    res ^= (res >> np.uint32(16))
                    pool[i_dst] = res
        for i_src in range(4, k):
            for i_dst in range(4):
                v = ent_rows[r, i_src] ^ hc
                hc = np.uint32(hc * MULT_A)
                v = np.uint32(v * hc)
                v ^= (v >> np.uint32(16))
                res = np.uint32(MIX_L * pool[i_dst] - MIX_R * v)
                res ^= (res >> np.uint32(16))
                pool[i_dst] = res
        hc = INIT_B
        for i in range(8):
            dv = pool[i & 3] ^ hc
            hc = np.uint32(hc * MULT_B)
            dv = np.uint32(dv * hc)
            dv ^= (dv >> np.uint32(16))
            raw[i] = dv
        out_u0[r] = np.uint64(raw[0]) | (np.uint64(raw[1]) << np.uint64(32))
        out_u1[r] = np.uint64(raw[2]) | (np.uint64(raw[3]) << np.uint64(32))
        out_u2[r] = np.uint64(raw[4]) | (np.uint64(raw[5]) << np.uint64(32))
        out_u3[r] = np.uint64(raw[6]) | (np.uint64(raw[7]) << np.uint64(32))


def _tls_pcg64():
    """Return a thread-local reusable (PCG64, Generator, state_dict, inner_state_dict)."""
    rec = getattr(_FAST_RNG_TLS, "rec", None)
    if rec is None:
        bg = np.random.PCG64()
        gen = np.random.Generator(bg)
        inner = {"state": 0, "inc": 1}
        st_dict = {"bit_generator": "PCG64", "state": inner, "has_uint32": 0, "uinteger": 0}
        rec = (bg, gen, st_dict, inner)
        _FAST_RNG_TLS.rec = rec
    return rec


def _pcg64_seed_batch(ent_rows: np.ndarray):
    """Compute lists (u0, u1, u2, u3) of SeedSequence outputs for uint32 entropy matrix (m, k)."""
    m = len(ent_rows)
    u0 = np.empty(m, np.uint64)
    u1 = np.empty(m, np.uint64)
    u2 = np.empty(m, np.uint64)
    u3 = np.empty(m, np.uint64)
    _ss4_pcg64_u64s(ent_rows, u0, u1, u2, u3)
    return u0.tolist(), u1.tolist(), u2.tolist(), u3.tolist()


def _reseed_pcg64(bg, st_dict, inner, u0: int, u1: int, u2: int, u3: int):
    initstate = (u0 << 64) | u1
    initseq = (u2 << 64) | u3
    inc = ((initseq << 1) | 1) & _PCG64_MASK128
    inner["state"] = (((inc + initstate) & _PCG64_MASK128) * _PCG64_MUL + inc) & _PCG64_MASK128
    inner["inc"] = inc
    bg.state = st_dict


def _source(gpu):
    """Entries over a list of walkers idx, walker idx[j] with row row[j] of the stacked rate tables."""
    sig = ", ".join(n + "2" if n in RATE_TABLES else n for n in _NAMES)
    call = ", ".join(n + "2[r]" if n in RATE_TABLES else n for n in _NAMES)
    head = "j = cuda.grid(1)\n    if j < idx.shape[0]:" if gpu else "for j in nb.prange(idx.shape[0]):"
    ind = "        "
    return f'''
def k_init(idx, row, X, P, B, W, ns, nwords, nz, ngen, Zc2, bshift, nlev, {sig}):
    {head}
{ind}i = idx[j]
{ind}r = row[j]
{ind}init3(i, X, P, B, W, ns, nwords, nz, ngen, Zc2[r], bshift, nlev, {call})

def k_walk(idx, row, X, P, B, W, S, EV, MX, TAU, CNT, do_count, ns, nwords, nz, ngen, Zc2, bshift, nlev, invs, {sig},
           MW, MLO, MHI, MSTOP, VC, DM, RF, PR, TP):
    {head}
{ind}i = idx[j]
{ind}r = row[j]
{ind}s, ev, mx = walk3(i, X, P, B, W, S[i], TAU[i], CNT, do_count, ns, nwords, nz, ngen, Zc2[r], bshift, nlev, invs,
{ind}                  {call}, MW, MLO, MHI, MSTOP, VC, DM, RF, PR, TP)
{ind}S[i] = s
{ind}if ev < 0:
{ind}    EV[i] = ev
{ind}elif EV[i] >= 0:
{ind}    EV[i] += ev
{ind}if mx > MX[i]:
{ind}    MX[i] = mx
'''


def kernels(gpu):
    """(k_init, k_walk) of the growth walker, compiled once per process for the CPU or for CUDA."""
    key = "gpu" if gpu else "cpu"
    if key not in _COMPILED:
        if gpu:
            from ._cuda import cuda
            init3, walk3 = sk.build3(cuda.jit(device=True), grow=True)
            ns_ = {"init3": init3, "walk3": walk3, "cuda": cuda}
            exec(_source(True), ns_)
            _COMPILED[key] = (cuda.jit(ns_["k_init"]), cuda.jit(ns_["k_walk"]))
        else:
            # Built as the plain CPU walker is (species_kernel.cpu_kernels3): native popcount / mulhi, unsigned
            # indices, NRT off (walk3_grow allocates nothing). The same walkers as the portable build, 1.2-1.9x faster
            # per segment (review of 6 Dec 2026; tests/test_growth.py checks the identity).
            popc, mulhi = sk.cpu_intrinsics()
            init3, walk3 = sk.unsigned_builder(vars(sk), "build3")[0](sk._cpu_jit(), popc=popc, mulhi=mulhi, grow=True)
            ns_ = {"init3": init3, "walk3": walk3, "nb": nb}
            exec(_source(False), ns_)
            jitp = sk._cpu_jit(parallel=True)
            _COMPILED[key] = (jitp(ns_["k_init"]), jitp(ns_["k_walk"]))
    return _COMPILED[key]


def _portable_cpu_kernels():
    """The CPU growth walker as built before S2 (portable helpers, signed indices, NRT on): the identity reference."""
    init3, walk3 = sk.build3(nb.njit(error_model="numpy"), grow=True)
    ns_ = {"init3": init3, "walk3": walk3, "nb": nb}
    exec(_source(False), ns_)
    return (nb.njit(parallel=True, error_model="numpy")(ns_["k_init"]),
            nb.njit(parallel=True, error_model="numpy")(ns_["k_walk"]))


def volume_classes(model, zero_order=True):
    """The default vc: 1 for two-molecule reactions, 2 for zero-order ones (if zero_order), 0 for the rest and for
    volume-free rates (a parameter named nv_*: model.volume_free)."""
    vc = np.zeros(model.nr, np.int32)
    vfree = getattr(model, "volume_free", np.zeros(model.nr, bool))
    for j, rs in enumerate(model.reactants):
        if vfree[j]:
            continue
        if len(rs) == 2:
            vc[j] = 1
        elif len(rs) == 0 and zero_order:
            vc[j] = 2
        elif len(rs) > 2:
            raise ValueError("reaction %d has %d reactants: its rate scales as V^%d, which is not handled; pass vc= "
                             "with 0 for it if it should not scale" % (j + 1, len(rs), 1 - len(rs)))
    return vc


def _collect_devfn_closure(root_fns, marker):
    """Collect transitive MetalDevFn closures starting from `root_fns`."""
    closure = {"math": math, "U": np.uint64, "I64": np.int64, "F": np.float32, "T": np.float64}
    seen, queue = set(), list(root_fns)
    while queue:
        fn = queue.pop()
        code = getattr(fn.fn, "__code__", None)
        names = code.co_freevars if code is not None else ()
        for var, cell in zip(names, getattr(fn.fn, "__closure__", None) or ()):
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if not isinstance(v, marker) or not getattr(v, "__name__", None):
                continue
            closure.setdefault(var, v)
            closure.setdefault(v.__name__, v)
            if v.__name__.startswith("_"):
                closure.setdefault(v.__name__.lstrip("_"), v)
            if id(v) not in seen:
                seen.add(id(v))
                queue.append(v)
    return closure


class _MetalGrowthPair:
    """Native Apple Metal kernels for GrowthEngine & SplitGrowthEngine.

    Transpiles `species_kernel.build3(..., grow=True)` (`init3` + `walk3_grow`) directly to MSL
    with bit-exact IEEE-754 software float64 (`f64_t`) for the per-walker clock/pause times
    (`t`, `TAU`, `TP`), packed constant static tables + contiguous per-level stacked rate rows,
    and single-command-buffer (`init + walk`) dispatch fusion.
    """

    def __init__(self, model, L, vc, dmj, rf):
        from . import _metal
        from ._backend import KernelSpec, _analyze_hoist, _exact_msl_literal
        from ._py2msl import F32, F64, I32, I64, U64, Transpiler, agx_opt_flags, function_ast

        self._metal = _metal
        self.L = L
        st0 = list(L.static3())
        pw = int(L.nwords + L.nsw)
        nr_w = max(int(model.nr), 1)

        # Pack the 35 level-invariant static tables + (VC, DM, RF) into one 8-byte-aligned constant blob.
        const_items = [(nm, np.ascontiguousarray(a)) for nm, a in zip(_NAMES, st0) if nm not in _RATE_SET]
        const_items.extend([
            ("VC", np.ascontiguousarray(vc, np.int32)),
            ("DM", np.ascontiguousarray(dmj, np.int64)),
            ("RF", np.ascontiguousarray(rf, np.int32)),
        ])
        blob = bytearray()
        t_off = {}
        t_meta = {}
        for nm, arr in const_items:
            while len(blob) % 8:
                blob.append(0)
            t_off[nm] = len(blob)
            t_meta[nm] = (_metal.msl_type_of(arr.dtype), int(arr.shape[1]) if arr.ndim > 1 else 1, arr.ndim, arr.size)
            blob += arr.tobytes()
        if not blob:
            blob.extend(b"\x00" * 8)
        self.tbl = _metal.to_device(np.frombuffer(bytes(blob), np.uint8))

        # Offsets (in uint64 elements) of each level's stacked rate tables inside one row of `rate_buf`.
        # Layout per level row: [Zc, *Uc, *Hc, *su_K, *sh_K, *pK, *rK, *tK, *zK, *K, *suC, *zC].
        rate_off = {}
        pos = 1
        for nm in RATE_TABLES:
            arr = np.ascontiguousarray(st0[_NAMES.index(nm)])
            if arr.ndim != 1 or arr.dtype != np.uint64:
                raise TypeError(f"growth rate table {nm!r} must be 1-D uint64, got {arr.dtype} {arr.shape}")
            rate_off[nm] = pos
            pos += int(arr.size)
        self.rate_off = rate_off
        self.row_stride = pos

        tbl_qual = "constant" if len(blob) <= 65536 else "const device"
        env_fuse = os.environ.get("EZG_METAL_GROW_FUSE", "auto").strip().lower()
        fuse_mode = ("1" if int(L.ns) <= 64 else "noinline") if env_fuse == "auto" else env_fuse
        agx_opts = agx_opt_flags()
        cache_key = (
            "metal_growth_v2",
            tbl_qual,
            fuse_mode,
            int(L.ns), int(L.nwords), int(L.nsw), int(L.nz), int(L.ngen),
            int(L.nb), int(L.nnodes), int(L.bshift), int(L.nlev),
            int(model.nr), int(model.scale_bits),
            tuple((nm, t_off[nm], t_meta[nm][0], t_meta[nm][1]) for nm, _ in const_items),
            tuple((nm, rate_off[nm]) for nm in RATE_TABLES),
            self.row_stride,
            tuple(sorted(agx_opts)),
            sk.CLOCK,
        )
        cached = _COMPILED.get(cache_key)
        if cached is None:
            init3, walk3_grow = sk.build3(_metal.MetalDevFn, grow=True)
            closure = _collect_devfn_closure((init3, walk3_grow), _metal.MetalDevFn)
            gbl = dict(vars(sk))

            # Element types for all array parameters
            elem = {
                "X": I32, "P": U64, "B": U64, "W": U64, "CNT": I32,
                "MW": I64, "MLO": I64, "MHI": I64, "MSTOP": I64, "PR": I32, "TP": F64,
            }
            state_arrays = {
                "X": int(L.ns), "P": pw, "B": int(L.nb), "W": int(L.nnodes), "CNT": nr_w,
                "MW": 1, "MLO": 1, "MHI": 1, "MSTOP": 1, "PR": 1, "TP": 1,
            }
            for nm, (mt, d1, _nd, _sz) in t_meta.items():
                elem[nm] = mt
                state_arrays[nm] = d1
            for nm in RATE_TABLES:
                elem[nm] = U64
                state_arrays[nm] = 1

            scalars = {
                "ns": I32, "nwords": I32, "nz": I32, "ngen": I32,
                "bshift": I32, "nlev": I32, "Zc": U64, "invs": F32,
                "do_count": I32, "s": U64, "tau": F64, "i": I32,
            }
            invs_val = np.float32(2.0 ** -model.scale_bits)
            raw_fixed = {
                "ns": int(L.ns), "nwords": int(L.nwords), "nz": int(L.nz), "ngen": int(L.ngen),
                "bshift": int(L.bshift), "nlev": int(L.nlev), "invs": invs_val,
            }
            fixed_map = {nm: (scalars[nm], val, _exact_msl_literal(scalars[nm], val))
                         for nm, val in raw_fixed.items()}

            tp = Transpiler(
                gbl, closure,
                native={"popc": ("popcount", "int"), "mulhi": ("mulhi", "ulong"),
                        "clz64": ("clz", "int"), "ctz": ("ctz", "int")},
                float_type=F32, agx_opts=agx_opts,
                soft_f64=True, soft_f64_int64=False,
            )
            tp.ensure_soft_f64_clock_helpers()
            tp._arrays = dict(elem)
            tp._const_ptrs = set(t_meta)
            tp._readonly_arrays = set(RATE_TABLES) | {"MLO", "MHI", "MSTOP"}
            tp._const_qual = tbl_qual
            tp._small_2d_tables = {
                nm for nm, (_mt, _d1, nd, sz) in t_meta.items()
                if nd > 1 and sz < (1 << 31)
            }
            tp._fixed_scalars = fixed_map

            init_ast = tp._prune_ast(function_ast(init3.fn))
            walk_ast = tp._prune_ast(function_ast(walk3_grow.fn))
            init_params = [a.arg for a in init_ast.args.args]
            walk_params = [a.arg for a in walk_ast.args.args]

            # AST-verified row-pointer hoisting for per-walker 2-D arrays (X, P, B, W, CNT)
            i_arr_spec = {"X": (np.int32, int(L.ns)), "P": (np.uint64, pw),
                          "B": (np.uint64, int(L.nb)), "W": (np.uint64, int(L.nnodes))}
            w_arr_spec = dict(i_arr_spec, CNT=(np.int32, nr_w))
            i_spec = KernelSpec("k_init_grow", init3, scalars={}, tables=[], arrays=i_arr_spec, subs={"i": None})
            w_spec = KernelSpec("k_walk_grow", walk3_grow, scalars={}, tables=[], arrays=w_arr_spec, subs={"i": None})
            hoisted_by_fn, fn_params = _analyze_hoist(
                [i_spec, w_spec],
                {"init3": init_ast, "walk3_grow": walk_ast},
                {"arrays": state_arrays},
                tp,
            )
            tp._hoisted_by_fn = hoisted_by_fn
            tp._fn_params = fn_params

            def _ptypes(pnames):
                return {nm: (elem[nm] if nm in elem else scalars[nm]) for nm in pnames}

            pt_init = _ptypes(init_params)
            pt_walk = _ptypes(walk_params)
            init_src = tp._emit_static_fn(
                init_ast, pt_init, tp._infer_fn(init_ast, pt_init),
                name="init3", ret_t="void",
                array_params={nm: pt_init[nm] for nm in init_params if nm in elem},
            )
            walk_src = tp._emit_static_fn(
                walk_ast, pt_walk, tp._infer_fn(walk_ast, pt_walk),
                name="walk3_grow",
                array_params={nm: pt_walk[nm] for nm in walk_params if nm in elem},
            )

            # Build k_init_grow and k_walk_grow entry kernels
            def _table_decls(pnames_set):
                out = [f"    const device ulong* _rr = rate_buf + (ulong)(uint)r * {self.row_stride}UL;"]
                out.append("    ulong Zc = _rr[0];")
                for nm in RATE_TABLES:
                    if nm in pnames_set:
                        out.append(f"    const device ulong* {nm} = _rr + {rate_off[nm]}UL;")
                for nm, (mt, _d1, _nd, _sz) in t_meta.items():
                    if nm in pnames_set:
                        out.append(f"    {tbl_qual} {mt}* {nm} = ({tbl_qual} {mt}*)(tbl + {t_off[nm]}UL);")
                return out

            def _hoist_decls(fn_nm, pnames):
                out = []
                kh = hoisted_by_fn.get(fn_nm, set())
                for nm in pnames:
                    if nm in kh:
                        mt = elem[nm]
                        ln = int(state_arrays[nm])
                        out.append(f"    device {mt}* {nm}_row = {nm} + (ulong)(uint)i * {ln}UL;")
                return out

            def _call_args(fn_nm, pnames):
                drops = tp._fn_drop_args.get(fn_nm, set())
                kh = hoisted_by_fn.get(fn_nm, set())
                args = []
                for pos, nm in enumerate(pnames):
                    if pos in drops:
                        continue
                    if nm == "i":
                        args.append("i")
                    elif nm == "s":
                        args.append("S[i]")
                    elif nm == "tau":
                        args.append("TAU[i]")
                    elif nm == "do_count":
                        args.append("(int)_fc_do_count")
                    elif nm in elem:
                        if nm in kh:
                            args.append(f"{nm}_row")
                        else:
                            args += [nm, str(state_arrays[nm])]
                    else:
                        args.append(nm)
                return ", ".join(args)

            if fuse_mode == "noinline" and init_src.startswith("static "):
                init_src = "static __attribute__((noinline)) " + init_src[len("static "):]

            walk_ret_t = tp._fn_ret["walk3_grow"]
            k_round_src = ""
            if fuse_mode != "0":
                all_pnames = set(init_params) | set(walk_params)
                seen_h = set()
                fused_hoist = []
                for fn_nm, pnames in (("init3", init_params), ("walk3_grow", walk_params)):
                    kh = hoisted_by_fn.get(fn_nm, set())
                    for nm in pnames:
                        if nm in kh and nm not in seen_h:
                            seen_h.add(nm)
                            mt = elem[nm]
                            ln = int(state_arrays[nm])
                            fused_hoist.append(f"    device {mt}* {nm}_row = {nm} + (ulong)(uint)i * {ln}UL;")
                round_body = [
                    "    if (gid >= _scl.ntodo) return;",
                    "    int i = idx[gid];",
                    "    int r = row[gid];",
                ] + _table_decls(all_pnames) + fused_hoist + [
                    f"    init3({_call_args('init3', init_params)});",
                    f"    {walk_ret_t} _r = walk3_grow({_call_args('walk3_grow', walk_params)});",
                    "    S[i] = _r.f0;",
                    "    if (_r.f1 < 0L) { EV[i] = _r.f1; } else if (EV[i] >= 0L) { EV[i] += _r.f1; }",
                    "    if (_r.f2 > MX[i]) { MX[i] = _r.f2; }",
                ]
                k_round_src = (
                    "kernel void k_round_grow(\n"
                    "    const device int* idx [[buffer(0)]],\n"
                    "    const device int* row [[buffer(1)]],\n"
                    "    device int* X [[buffer(2)]],\n"
                    "    device ulong* P [[buffer(3)]],\n"
                    "    device ulong* B [[buffer(4)]],\n"
                    "    device ulong* W [[buffer(5)]],\n"
                    "    device ulong* S [[buffer(6)]],\n"
                    "    device long* EV [[buffer(7)]],\n"
                    "    device ulong* MX [[buffer(8)]],\n"
                    "    const device f64_t* TAU [[buffer(9)]],\n"
                    "    device int* CNT [[buffer(10)]],\n"
                    "    device long* MW [[buffer(11)]],\n"
                    "    const device long* MLO [[buffer(12)]],\n"
                    "    const device long* MHI [[buffer(13)]],\n"
                    "    const device long* MSTOP [[buffer(14)]],\n"
                    "    device int* PR [[buffer(15)]],\n"
                    "    device f64_t* TP [[buffer(16)]],\n"
                    f"    {tbl_qual} uchar* tbl [[buffer(17)]],\n"
                    "    const device ulong* rate_buf [[buffer(18)]],\n"
                    "    constant _GrowScalars& _scl [[buffer(19)]],\n"
                    "    uint gid [[thread_position_in_grid]])\n"
                    "{\n" + "\n".join(round_body) + "\n}\n"
                )

            init_body = [
                "    if (gid >= _scl.ntodo) return;",
                "    int i = idx[gid];",
                "    int r = row[gid];",
            ] + _table_decls(set(init_params)) + _hoist_decls("init3", init_params) + [
                f"    init3({_call_args('init3', init_params)});",
            ]
            k_init_src = (
                "kernel void k_init_grow(\n"
                "    const device int* idx [[buffer(0)]],\n"
                "    const device int* row [[buffer(1)]],\n"
                "    device int* X [[buffer(2)]],\n"
                "    device ulong* P [[buffer(3)]],\n"
                "    device ulong* B [[buffer(4)]],\n"
                "    device ulong* W [[buffer(5)]],\n"
                f"    {tbl_qual} uchar* tbl [[buffer(6)]],\n"
                "    const device ulong* rate_buf [[buffer(7)]],\n"
                "    constant _GrowScalars& _scl [[buffer(8)]],\n"
                "    uint gid [[thread_position_in_grid]])\n"
                "{\n" + "\n".join(init_body) + "\n}\n"
            )

            walk_body = [
                "    if (gid >= _scl.ntodo) return;",
                "    int i = idx[gid];",
                "    int r = row[gid];",
            ] + _table_decls(set(walk_params)) + _hoist_decls("walk3_grow", walk_params) + [
                f"    {walk_ret_t} _r = walk3_grow({_call_args('walk3_grow', walk_params)});",
                "    S[i] = _r.f0;",
                "    if (_r.f1 < 0L) { EV[i] = _r.f1; } else if (EV[i] >= 0L) { EV[i] += _r.f1; }",
                "    if (_r.f2 > MX[i]) { MX[i] = _r.f2; }",
            ]
            k_walk_src = (
                "kernel void k_walk_grow(\n"
                "    const device int* idx [[buffer(0)]],\n"
                "    const device int* row [[buffer(1)]],\n"
                "    device int* X [[buffer(2)]],\n"
                "    device ulong* P [[buffer(3)]],\n"
                "    device ulong* B [[buffer(4)]],\n"
                "    device ulong* W [[buffer(5)]],\n"
                "    device ulong* S [[buffer(6)]],\n"
                "    device long* EV [[buffer(7)]],\n"
                "    device ulong* MX [[buffer(8)]],\n"
                "    const device f64_t* TAU [[buffer(9)]],\n"
                "    device int* CNT [[buffer(10)]],\n"
                "    device long* MW [[buffer(11)]],\n"
                "    const device long* MLO [[buffer(12)]],\n"
                "    const device long* MHI [[buffer(13)]],\n"
                "    const device long* MSTOP [[buffer(14)]],\n"
                "    device int* PR [[buffer(15)]],\n"
                "    device f64_t* TP [[buffer(16)]],\n"
                f"    {tbl_qual} uchar* tbl [[buffer(17)]],\n"
                "    const device ulong* rate_buf [[buffer(18)]],\n"
                "    constant _GrowScalars& _scl [[buffer(19)]],\n"
                "    uint gid [[thread_position_in_grid]])\n"
                "{\n" + "\n".join(walk_body) + "\n}\n"
            )

            header = (
                "#include <metal_stdlib>\n"
                "#pragma clang fp contract(off)\n"
                "using namespace metal;\n\n"
                "constant long _fc_do_count [[function_constant(0)]];\n"
                "struct _GrowScalars {\n"
                "    uint ntodo;\n"
                "    uint _pad;\n"
                "};\n\n"
            )
            msl = (
                header
                + "".join(tp.const_array_defs())
                + "".join(tp.agx_helper_defs())
                + "".join(tp._struct_defs)
                + "".join(tp._emitted_fns)
                + init_src
                + walk_src
                + (k_round_src if fuse_mode != "0" else (k_init_src + k_walk_src))
            )

            init_sig = [
                ("idx", "array", "int", "i"), ("row", "array", "int", "i"),
                ("X", "array", "int", "i"), ("P", "array", "ulong", "Q"),
                ("B", "array", "ulong", "Q"), ("W", "array", "ulong", "Q"),
                ("tbl", "array", "uchar", "B"), ("rate_buf", "array", "ulong", "Q"),
                ("scl", "bytes", "uchar", "B"),
            ]
            walk_sig = [
                ("idx", "array", "int", "i"), ("row", "array", "int", "i"),
                ("X", "array", "int", "i"), ("P", "array", "ulong", "Q"),
                ("B", "array", "ulong", "Q"), ("W", "array", "ulong", "Q"),
                ("S", "array", "ulong", "Q"), ("EV", "array", "long", "q"),
                ("MX", "array", "ulong", "Q"), ("TAU", "array", "ulong", "Q"),
                ("CNT", "array", "int", "i"), ("MW", "array", "long", "q"),
                ("MLO", "array", "long", "q"), ("MHI", "array", "long", "q"),
                ("MSTOP", "array", "long", "q"), ("PR", "array", "int", "i"),
                ("TP", "array", "ulong", "Q"), ("tbl", "array", "uchar", "B"),
                ("rate_buf", "array", "ulong", "Q"), ("scl", "bytes", "uchar", "B"),
            ]
            if fuse_mode != "0":
                k_round = _metal.MetalKernel(msl, "k_round_grow", walk_sig, default_fc=((0, 0),))
                cached = (msl, None, None, k_round)
            else:
                k_init = _metal.MetalKernel(msl, "k_init_grow", init_sig)
                k_walk = _metal.MetalKernel(msl, "k_walk_grow", walk_sig, default_fc=((0, 0),))
                cached = (msl, k_init, k_walk, None)
            _COMPILED[cache_key] = cached

        self.msl, self.k_init, self.k_walk, self.k_round = cached
        self._pipes = {}

    def pack_rate_rows(self, rows):
        """Pack list of (Zc, [rate_table_arrays...]) into one contiguous (n_levels, row_stride) uint64 MetalArray."""
        nlev = len(rows)
        mat = np.empty((nlev, self.row_stride), dtype=np.uint64)
        for r, (zc, tables) in enumerate(rows):
            mat[r, 0] = np.uint64(int(zc))
            for nm, arr in zip(RATE_TABLES, tables):
                off = self.rate_off[nm]
                a = np.ascontiguousarray(arr, dtype=np.uint64)
                mat[r, off:off + a.size] = a
        return self._metal.to_device(mat)

    def launch_round(self, ntodo: int, tpb: int, st: dict, rate_buf, count: bool):
        """Execute init3 + walk3_grow for `ntodo` walkers in one Metal command buffer."""
        nt = int(ntodo)
        if nt <= 0:
            return
        eff_tpb = int(tpb)
        if nt < eff_tpb:
            eff_tpb = max(32, ((nt + 31) // 32) * 32)
        blocks = (nt + eff_tpb - 1) // eff_tpb
        if self.k_round is not None:
            key = 1 if count else 0
            pipe = self._pipes.get(key)
            if pipe is None:
                pipe = self.k_round.pipeline(fc=((0, key),))
                self._pipes[key] = pipe
            disp = st.get("_disp")
            if disp is None:
                w_bufs = (
                    st["d_idx"], st["d_row"], st["dX"], st["dP"], st["dB"], st["dW"],
                    st["dS"], st["dEV"], st["dMX"], st["dTAU"], st["dC"],
                    st["dMW"], st["dMLO"], st["dMHI"], st["dMS"], st["dPR"], st["dTP"],
                    self.tbl, rate_buf,
                )
                nbufs = len(w_bufs)
                c_bufs = (ctypes.c_void_p * nbufs)(*(a._ptr for a in w_bufs))
                c_bidxs = (ctypes.c_int * nbufs)(*range(nbufs))
                sbuf = (ctypes.c_uint32 * 2)(nt, 0)
                gpu_s = ctypes.c_double(0.0)
                lib = self._metal._get_lib()
                q = self._metal._get_queue()
                disp = [lib, q, c_bufs, c_bidxs, nbufs, sbuf, gpu_s, rate_buf._ptr]
                st["_disp"] = disp
            else:
                lib, q, c_bufs, c_bidxs, nbufs, sbuf, gpu_s, last_rb = disp
                if rate_buf._ptr != last_rb:
                    c_bufs[nbufs - 1] = rate_buf._ptr
                    disp[7] = rate_buf._ptr
                sbuf[0] = nt
            self._metal._dispatch_stats.gpu_seconds = None
            rc = lib.mrt_dispatch_full(
                q, pipe, blocks, eff_tpb, 0,
                c_bufs, c_bidxs, None, nbufs,
                None, 0,
                ctypes.cast(sbuf, ctypes.c_void_p), 8, nbufs,
                None, None, None, 0,
                0,
                ctypes.byref(gpu_s),
            )
            if rc:
                raise RuntimeError("Metal k_round_grow dispatch failed: " + (lib.mrt_error() or b"").decode())
            self._metal._dispatch_stats.gpu_seconds = gpu_s.value or None
            return
        sbytes = struct.pack("<II", nt, 0)
        fc = ((0, 1 if count else 0),)
        i_bufs = [st["d_idx"], st["d_row"], st["dX"], st["dP"], st["dB"], st["dW"], self.tbl, rate_buf]
        w_bufs = [
            st["d_idx"], st["d_row"], st["dX"], st["dP"], st["dB"], st["dW"],
            st["dS"], st["dEV"], st["dMX"], st["dTAU"], st["dC"],
            st["dMW"], st["dMLO"], st["dMHI"], st["dMS"], st["dPR"], st["dTP"],
            self.tbl, rate_buf,
        ]
        ops = [
            {
                "pipe": self.k_init.pipeline(),
                "groups": blocks,
                "tpb": eff_tpb,
                "arrays": i_bufs,
                "inline_bytes": sbytes,
                "inline_idx": len(i_bufs),
                "repeat": 1,
            },
            {
                "pipe": self.k_walk.pipeline(fc=fc),
                "groups": blocks,
                "tpb": eff_tpb,
                "arrays": w_bufs,
                "inline_bytes": sbytes,
                "inline_idx": len(w_bufs),
                "repeat": 1,
            },
        ]
        self._metal.dispatch_batch(ops, single_encoder=True)


class GrowthEngine:
    """Exact growth and division on the species-centred kernel; see the module docstring.

    model       a NetModel with its fixed-point scale set (gg.prepare): rate constants at mass m_ref
    mass        integer weight per species (array), or the name of a group of the .net file
    m_ref       the mass at which the model's rate constants hold (V = 1)
    divide_at   divide when a walker's mass reaches this (None: never)
    vc          volume class per reaction (default volume_classes(model, zero_order))
    pause_rx    reactions after whose firing the walker stops and handler(X, idx, 3, t) is called
    handler     handler(X, idx, reason, t): X the host array of every walker's counts, idx the walkers that stopped for
                `reason` (2: mass reached its stop, 3: a pause_rx reaction fired), t their times in the segment. It
                changes X[idx] in place (and may call set_stop). Replaces the default division for reason 2.
    step        grid step of the mass bounds, relative to m_ref
    device      "cpu", "gpu" (CUDA or Metal), "cuda", or "metal"
    """

    def __init__(self, model, mass, m_ref, divide_at=None, vc=None, zero_order=True, pause_rx=None, handler=None,
                 step=0.05, device="cpu", tpb=128):
        if getattr(model, "scale_bits", None) is None:
            raise ValueError("set the fixed-point scale first (ezgillespz.prepare or model.set_scale)")
        sk._no_functions(model)
        if device not in ("cpu", "gpu", "cuda", "metal"):
            raise ValueError("device must be 'cpu', 'gpu', 'cuda', or 'metal'")
        self.m, self.tpb = model, tpb
        self.backend = None
        self.metal = False
        self.gpu = False
        if device != "cpu":
            from ._backend import get_backend
            be = get_backend("auto" if device == "gpu" else device)
            if be is None:
                from ._backend import no_gpu_error
                raise no_gpu_error()
            from ._backend import refuse_hip
            refuse_hip(be, "the growth engine")
            self.backend = be
            self.gpu = True
            self.metal = (be.name == "metal")
        w = model.groups[mass] if isinstance(mass, str) else np.asarray(mass, np.float64)
        if w.shape != (model.ns,) or not np.all(w == np.rint(w)) or (w < 0).any():
            raise ValueError("mass weights must be one non-negative integer per species")
        self.wm = np.rint(w).astype(np.int64)
        self.m_ref = int(m_ref)
        if self.m_ref <= 0:
            raise ValueError("m_ref must be a positive integer")
        self.dm = max(1, int(round(float(step) * self.m_ref)))
        self.divide_at = None if divide_at is None else int(divide_at)
        if self.divide_at is not None and self.divide_at <= 0:
            raise ValueError("divide_at must be a positive mass (None: never divide)")
        self.vc = volume_classes(model, zero_order) if vc is None else np.ascontiguousarray(vc, np.int32)
        if self.vc.shape != (model.nr,) or not np.isin(self.vc, (0, 1, 2)).all():
            raise ValueError("vc must hold 0, 1 or 2 for every reaction")
        self.rf = np.zeros(model.nr, np.int32)
        if pause_rx is not None:
            self.rf[np.asarray(pause_rx, np.int64)] = 1
        self.handler = handler
        dmj = np.zeros(model.nr, np.int64)
        for j in range(model.nr):
            for p in range(model.sp[j], model.sp[j + 1]):
                dmj[j] += int(model.sv[p]) * int(self.wm[model.si[p]])
        self.dmj = dmj
        self.leveled = bool((self.vc != 0).any())       # without volume scaling the tables do not depend on the mass
        self._levels, self._rows = {}, []                 # (M_lo, M_hi) -> row of the stacked tables; row -> its tables
        self._lev_base = 0
        self._lev_tbl = None
        self._empty_row = -1
        self.L = sk.Layout3(model, 6)
        if self.metal:
            self._metal_pair = _MetalGrowthPair(model, self.L, self.vc, self.dmj, self.rf)
            self._init = self._walk = None
        else:
            self._metal_pair = None
            self._init, self._walk = kernels(self.gpu)
            if self.gpu:
                from ._cuda import cuda
                self.cuda = cuda
        self._stacked = None
        self.stats = {}

    # ---- the mass grid and the rate tables of each level
    def grid(self, k):
        return self.m_ref + int(k) * self.dm

    def level_of(self, M):
        """Largest k with grid(k) <= M, per walker."""
        return np.floor_divide(np.asarray(M, np.int64) - self.m_ref, self.dm)

    def bounds(self, M):
        """(M_lo, M_hi) per walker: M_lo one to two grid steps below M (at least 1), M_hi one to two above. An empty
        cell gets (0, 0): its class-1/2 proposals are all rejected (V = 0; its tables are those of (1, m_ref)), and it
        pauses to re-level at the first event that gives it mass (adversarial review 16 Nov 2026:
        with a positive M_hi it never paused, and every class-1 proposal stayed rejected while 0 < M <= M_hi)."""
        M = np.asarray(M, np.int64)
        if not self.leveled:
            return np.zeros(len(M), np.int64), np.full(len(M), I64MAX, np.int64)
        lev = self.level_of(M) - 1
        lo = np.maximum(self.m_ref + lev * self.dm, 1)
        hi = self.m_ref + (lev + 3) * self.dm
        lo[M == 0] = 0                                # an empty cell: class-1 and class-2 rates are zero (V = 0)
        hi[M == 0] = 0
        return lo, hi

    def _row(self, lo, hi):
        """The row of the stacked tables holding the class-1 rates at mass lo and the class-2 rates at mass hi."""
        if (lo, hi) not in self._levels:
            K0 = self.m.K
            K = K0.copy()
            worst = (0.0, None)
            for j in np.nonzero(self.vc)[0]:
                k = int(K0[j])
                if k == 0:
                    continue
                num, den = (k * self.m_ref, lo) if self.vc[j] == 1 else (k * hi, self.m_ref)
                k = (num + den // 2) // den
                if not 1 <= k < 2 ** 62:
                    raise OverflowError("reaction %d's rate at mass %d leaves the fixed-point range; choose the "
                                        "scale with more headroom or a narrower mass range" % (j + 1, lo if self.vc[j] == 1 else hi))
                err = (k * den - num) / num             # this level's constant is rounded a second time (sweep 1 Dec G1)
                if abs(err) > abs(worst[0]):
                    worst = (err, j)
                K[j] = k
            self._check_level_rounding(worst, lo, hi)
            mm = copy.copy(self.m)
            mm.K = K
            L = sk.Layout3(mm, 6)
            st0, st = self.L.static3(), L.static3()
            for nm, a, b in zip(_NAMES, st0, st):
                if nm not in RATE_TABLES and not np.array_equal(a, b):
                    raise RuntimeError("the rate tables of mass %d changed the kernel layout (%s)" % (lo, nm))
            self._levels[(lo, hi)] = len(self._rows)
            self._rows.append((L.Zc, [st[_NAMES.index(n)] for n in RATE_TABLES]))
            self._stacked = None
        return self._levels[(lo, hi)]

    def _check_level_rounding(self, worst, lo, hi):
        """A level's class-1 / class-2 constant K m_ref / lo (or K hi / m_ref) is rounded to an integer: relative error
        up to 0.5 / K_level, which depends on the level grid (step). Flagged as the model's base constants are
        (network.NetModel.check_rounding: rate_tol, rounding warn / raise / ignore) - it was unchecked (sweep 1 Dec G1:
        z -26 at set_scale(3))."""
        err, j = worst
        if j is None:
            return
        from . import network as nbm
        m = self.m
        mode = getattr(m, "rounding", "warn")
        tol = nbm.RATE_TOL if getattr(m, "rate_tol", None) is None else float(m.rate_tol)
        if mode == "ignore" or not abs(err) > tol:
            return
        msg = ("%s: the growth level tables at masses (%d, %d) round the constant of reaction %d (%s) on scale 2^%d with "
               "relative error %+.3e (rate_tol %.0e); a finer scale (each bit halves it) or a coarser mass step avoids it"
               % (getattr(m, "name", "model"), lo, hi, j + 1, m.reaction_text(j), m.scale_bits, err, tol))
        if mode == "raise":
            raise nbm.RateRoundingError(msg)
        import warnings
        warnings.warn(msg, nbm.RateRoundingWarning, stacklevel=4)

    def _rows_for(self, lo, hi):
        """The table row per walker for bounds (lo, hi); an empty cell (hi = 0) uses the tables of (1, m_ref), whose
        class-1/2 proposals its kernel bounds reject anyway."""
        lo_a = np.asarray(lo, np.int64)
        hi_a = np.asarray(hi, np.int64)
        if len(lo_a) == 0:
            return np.zeros(0, np.int64)
        pos = hi_a > 0
        a_eff = np.where(pos, np.maximum(lo_a, 1), 1)
        b_eff = np.where(pos, hi_a, self.m_ref)
        if int(a_eff.max()) < (1 << 31) and int(b_eff.max()) < (1 << 31):
            keys = (a_eff << 32) | b_eff
            uniq, inv = np.unique(keys, return_inverse=True)
            rmap = np.array([self._row(int(k >> 32), int(k & 0xFFFFFFFF)) for k in uniq], np.int64)
            return rmap[inv]
        return np.array([self._row(int(a), int(b)) for a, b in zip(a_eff, b_eff)], np.int64)

    def _bounds_and_rows(self, M):
        """Fast combined bounds(M) + row lookup using a dense level cache (exact same result as bounds + _rows_for)."""
        M = np.asarray(M, np.int64)
        n = len(M)
        if not self.leveled:
            self._row(self.m_ref, self.m_ref)
            return np.zeros(n, np.int64), np.full(n, I64MAX, np.int64), np.zeros(n, np.int64)
        if n == 0:
            z = np.zeros(0, np.int64)
            return z, z, z
        lev = np.floor_divide(M - self.m_ref, self.dm) - 1
        lo = np.maximum(self.m_ref + lev * self.dm, 1)
        hi = self.m_ref + (lev + 3) * self.dm
        empty = M == 0
        has_empty = bool(empty.any())
        if has_empty:
            lo[empty] = 0
            hi[empty] = 0
        tbl = self._lev_tbl
        if tbl is not None:
            lmin = int(lev.min())
            lmax = int(lev.max())
            base = self._lev_base
            if lmin >= base and lmax < base + len(tbl):
                row = tbl[lev - base]
                if not has_empty:
                    if (row >= 0).all():
                        return lo, hi, row
                elif self._empty_row >= 0:
                    row = row.copy()
                    row[empty] = self._empty_row
                    if (row >= 0).all():
                        return lo, hi, row
        row = self._rows_for(lo, hi)
        if has_empty:
            self._empty_row = int(self._row(1, self.m_ref))
        nz_lev = lev[~empty] if has_empty else lev
        if len(nz_lev):
            lmin = int(nz_lev.min())
            lmax = int(nz_lev.max())
            if tbl is None:
                if lmax - lmin < 4096:
                    pad_lo = lmin - 4
                    pad_hi = lmax + 16
                    new_tbl = np.full(pad_hi - pad_lo + 1, -1, np.int64)
                    nz_row = row[~empty] if has_empty else row
                    new_tbl[nz_lev - pad_lo] = nz_row
                    self._lev_base = pad_lo
                    self._lev_tbl = new_tbl
            else:
                new_base = min(self._lev_base, lmin - 4)
                new_end = max(self._lev_base + len(tbl) - 1, lmax + 16)
                if new_end - new_base < 4096:
                    if new_base < self._lev_base or new_end >= self._lev_base + len(tbl):
                        new_tbl = np.full(new_end - new_base + 1, -1, np.int64)
                        off = self._lev_base - new_base
                        new_tbl[off:off + len(tbl)] = tbl
                        tbl = new_tbl
                        self._lev_base = new_base
                        self._lev_tbl = tbl
                    nz_row = row[~empty] if has_empty else row
                    tbl[nz_lev - self._lev_base] = nz_row
        return lo, hi, row

    def _tables(self):
        if self._stacked is None:
            if self.metal:
                self._stacked = self._metal_pair.pack_rate_rows(self._rows)
            else:
                Zc2 = np.array([int(z) for z, _ in self._rows], np.uint64)
                rate = {n: np.ascontiguousarray(np.stack([t[q] for _, t in self._rows])) for q, n in enumerate(RATE_TABLES)}
                static = [rate[n] if n in RATE_TABLES else np.ascontiguousarray(a) for n, a in zip(_NAMES, self.L.static3())]
                if self.gpu:
                    c = self.cuda
                    Zc2, static = c.to_device(Zc2), [c.to_device(a) for a in static]
                self._stacked = (Zc2, static)
        return self._stacked

    def _metal_alloc_state(self, X, S, mstop, MW, count):
        """Allocate Metal unified-memory state + private scratch for one segment/batch."""
        from . import _metal
        L, m = self.L, self.m
        n = len(X)
        n1 = max(n, 1)
        dX = _metal.to_device(np.ascontiguousarray(X, dtype=np.int32))
        dS = _metal.to_device(np.ascontiguousarray(S, dtype=np.uint64))
        dEV = _metal.device_array(n1, np.int64, zero=True)
        dMX = _metal.device_array(n1, np.uint64, zero=True)
        dC = _metal.device_array((n, m.nr) if count else (1, 1), np.int32, zero=True)
        dP = _metal.device_array((n1, L.nwords + L.nsw), np.uint64,
                                 storage_mode=_metal.STORAGE_PRIVATE, zero=False)
        dB = _metal.device_array((n1, L.nb), np.uint64,
                                 storage_mode=_metal.STORAGE_PRIVATE, zero=False)
        dW = _metal.device_array((n1, L.nnodes), np.uint64,
                                 storage_mode=_metal.STORAGE_PRIVATE, zero=False)
        dMW = _metal.to_device(np.ascontiguousarray(MW, dtype=np.int64))
        dMLO = _metal.device_array(n1, np.int64, zero=False)
        dMHI = _metal.device_array(n1, np.int64, zero=False)
        dMS = _metal.to_device(np.ascontiguousarray(mstop, dtype=np.int64))
        dTAU = _metal.device_array(n1, np.uint64, zero=False)
        dPR = _metal.device_array(n1, np.int32, zero=False)
        dTP = _metal.device_array(n1, np.uint64, zero=False)
        d_idx = _metal.device_array(n1, np.int32, zero=False)
        d_row = _metal.device_array(n1, np.int32, zero=False)
        return {
            "dX": dX, "dS": dS, "dEV": dEV, "dMX": dMX, "dC": dC,
            "dP": dP, "dB": dB, "dW": dW,
            "dMW": dMW, "dMLO": dMLO, "dMHI": dMHI, "dMS": dMS, "dTAU": dTAU,
            "dPR": dPR, "dTP": dTP, "d_idx": d_idx, "d_row": d_row,
            "X": dX._owned_view(),
            "S": dS._owned_view(),
            "EV": dEV._owned_view()[:n],
            "MX": dMX._owned_view()[:n],
            "CNT": dC._owned_view(),
            "MW": dMW._owned_view()[:n],
            "MLO": dMLO._mapped_view()[:n],
            "MHI": dMHI._mapped_view()[:n],
            "MS": dMS._owned_view()[:n],
            "TAU_f64": dTAU._mapped_view()[:n].view(np.float64),
            "PR": dPR._mapped_view()[:n],
            "TP_f64": dTP._mapped_view()[:n].view(np.float64),
            "idx": d_idx._mapped_view()[:n],
            "row": d_row._mapped_view()[:n],
        }

    def _metal_launch_round(self, mst, todo, row, lo, hi, rem, count):
        """Fill per-round unified-memory views and execute fused (k_init_grow + k_walk_grow)."""
        nt = len(todo)
        mst["idx"][:nt] = todo
        mst["row"][:nt] = row
        mst["MLO"][todo] = lo
        mst["MHI"][todo] = hi
        mst["TAU_f64"][todo] = rem[todo]
        rate_buf = self._tables()
        self._metal_pair.launch_round(nt, self.tpb, mst, rate_buf, bool(count))

    def set_stop(self, idx, mstop):
        """From inside a handler: the walkers idx stop next when their mass reaches mstop."""
        self._mstop[np.asarray(idx, np.int64)] = mstop

    def divide(self, X, idx, seed):
        """The default division: binomial split of every non-fixed species, the walker follows one daughter."""
        idx_a = np.asarray(idx, np.int64)
        k_n = len(idx_a)
        if k_n == 0:
            return
        fixed = getattr(self.m, "fixed", None)
        has_fixed = bool(fixed is not None and np.any(fixed))
        wm = self.wm
        mstop = self._mstop
        ndiv = self._ndiv
        if has_fixed:
            mfix_arr = np.where(fixed, X[idx_a], 0).astype(np.int64) @ wm
            bad = mfix_arr >= mstop[idx_a]
            if bad.any():
                bpos = int(np.flatnonzero(bad)[0])
                bi = int(idx_a[bpos])
                raise ValueError("walker %d: its fixed ($) species carry mass %d, at or above its stop mass %d, so no "
                                 "division can bring it below; raise divide_at (or the set_stop mass) or give the "
                                 "fixed species mass 0" % (bi, int(mfix_arr[bpos]), int(mstop[bi])))
        else:
            bad = mstop[idx_a] <= 0
            if bad.any():
                bi = int(idx_a[int(np.flatnonzero(bad)[0])])
                raise ValueError("walker %d: its fixed ($) species carry mass 0, at or above its stop mass %d, so no "
                                 "division can bring it below; raise divide_at (or the set_stop mass) or give the "
                                 "fixed species mass 0" % (bi, int(mstop[bi])))

        seed_i = int(seed)
        nd_sel = ndiv[idx_a]
        use_fast = (
            0 <= seed_i < 0x100000000
            and int(idx_a.min()) >= 0 and int(idx_a.max()) < 0x100000000
            and int(nd_sel.min()) >= 0 and int(nd_sel.max()) < 0x100000000
        )
        if use_fast:
            ent = np.empty((k_n, 3), np.uint32)
            ent[:, 0] = np.uint32(seed_i)
            ent[:, 1] = idx_a.astype(np.uint32)
            ent[:, 2] = nd_sel.astype(np.uint32)
            u0_l, u1_l, u2_l, u3_l = _pcg64_seed_batch(ent)
            bg, gen, st_dict, inner = _tls_pcg64()
            ns = X.shape[1]
            idx_list = idx_a.tolist()
            ms_list = mstop[idx_a].tolist()
            if ns <= 8:
                wm_list = wm.tolist()
                fix_list = fixed.tolist() if has_fixed else None
                binom = gen.binomial
                for pos in range(k_n):
                    i = idx_list[pos]
                    ms_i = ms_list[pos]
                    _reseed_pcg64(bg, st_dict, inner, u0_l[pos], u1_l[pos], u2_l[pos], u3_l[pos])
                    xi = X[i]
                    while True:
                        m_new = 0
                        if fix_list is None:
                            for s in range(ns):
                                v = binom(int(xi[s]), 0.5)
                                xi[s] = v
                                m_new += v * wm_list[s]
                        else:
                            for s in range(ns):
                                xs = int(xi[s])
                                v = binom(xs, 0.5)
                                if fix_list[s]:
                                    v = xs
                                xi[s] = v
                                m_new += v * wm_list[s]
                        if m_new < ms_i:
                            break
                        nd_next = int(ndiv[i]) + 1
                        ndiv[i] = nd_next
                        if nd_next < 0x100000000:
                            r1 = np.array([[seed_i, i, nd_next]], np.uint32)
                            ru0, ru1, ru2, ru3 = _pcg64_seed_batch(r1)
                            _reseed_pcg64(bg, st_dict, inner, ru0[0], ru1[0], ru2[0], ru3[0])
                        else:
                            bg.state = np.random.default_rng([seed_i, i, nd_next]).bit_generator.state
                return
            for pos in range(k_n):
                i = idx_list[pos]
                ms_i = ms_list[pos]
                _reseed_pcg64(bg, st_dict, inner, u0_l[pos], u1_l[pos], u2_l[pos], u3_l[pos])
                while True:
                    x = X[i].astype(np.int64)
                    b = gen.binomial(x, 0.5)
                    res = np.where(fixed, x, b) if has_fixed else b
                    X[i] = res.astype(X.dtype)
                    if int(res @ wm) < ms_i:
                        break
                    nd_next = int(ndiv[i]) + 1
                    ndiv[i] = nd_next
                    if nd_next < 0x100000000:
                        r1 = np.array([[seed_i, i, nd_next]], np.uint32)
                        ru0, ru1, ru2, ru3 = _pcg64_seed_batch(r1)
                        _reseed_pcg64(bg, st_dict, inner, ru0[0], ru1[0], ru2[0], ru3[0])
                    else:
                        bg.state = np.random.default_rng([seed_i, i, nd_next]).bit_generator.state
            return

        fixed_a = fixed if fixed is not None else np.zeros(self.m.ns, bool)
        for i in idx_a:
            while True:                               # a daughter that kept (nearly) everything divides again
                rng = np.random.default_rng([seed_i, int(i), int(ndiv[i])])
                x = X[i].astype(np.int64)
                res = np.where(fixed_a, x, rng.binomial(x, 0.5))
                X[i] = res.astype(X.dtype)
                if int(res @ wm) < mstop[i]:
                    break
                ndiv[i] += 1

    # ---- one segment of length tau for every walker
    def segment(self, X, seed, tau, count=False, max_rounds=1000000, mstop=None):
        """mstop: the walkers' stop masses to start from (out["mstop"] of the previous segment, so masses a handler
        set with set_stop carry over); None starts every walker at divide_at."""
        _inputs.segment_args(X, self.m.ns, tau)   # sweep 1 Dec F1 / G2: fractions, 2^32 + 5 and negative counts ran
        m, L, gpu, metal = self.m, self.L, self.gpu, self.metal
        X = np.ascontiguousarray(X, dtype=np.int32).copy()
        n = len(X)
        self._ndiv = np.zeros(n, np.int64)
        if mstop is None:
            self._mstop = np.full(n, I64MAX if self.divide_at is None else self.divide_at, np.int64)
        else:
            self._mstop = np.array(mstop, np.int64).reshape(-1).copy()
            if self._mstop.shape != (n,):
                raise ValueError("mstop must have one stop mass per walker (%d), got %d" % (n, self._mstop.size))
        S = sk.seeds_for(n, seed)
        EV = np.zeros(n, np.int64)
        MX = np.zeros(n, np.uint64)
        CNT = np.zeros((n, m.nr) if count else (1, 1), np.int32)
        MW = X.astype(np.int64) @ self.wm
        rem = np.full(n, float(tau))
        PR, TP = np.zeros(n, np.int32), np.zeros(n)
        invs = sk.F(2.0 ** -m.scale_bits)
        args = (L.ns, L.nwords, L.nz, L.ngen)
        mst = None
        if metal:
            mst = self._metal_alloc_state(X, S, self._mstop, MW, count)
            X, MW, PR, TP, EVh = mst["X"], mst["MW"], mst["PR"], mst["TP_f64"], mst["EV"]
            self._mstop = mst["MS"]
        elif gpu:
            c = self.cuda
            dX, dS, dEV, dMX, dC = (c.to_device(a) for a in (X, S, EV, MX, CNT))
            dP = c.device_array((n, L.nwords + L.nsw), np.uint64)
            dB = c.device_array((n, L.nb), np.uint64)
            dW = c.device_array((n, L.nnodes), np.uint64)
            dVC, dDM, dRF = c.to_device(self.vc), c.to_device(self.dmj), c.to_device(self.rf)
            dPR, dTP = c.to_device(PR), c.to_device(TP)
        else:
            P = np.empty((n, L.nwords + L.nsw), np.uint64)
            B = np.empty((n, L.nb), np.uint64)
            W = np.empty((n, L.nnodes), np.uint64)
        pauses = {1: 0, 2: 0, 3: 0}
        last = np.zeros(n, np.int32)
        todo = np.arange(n, dtype=np.int64)
        launches = 0
        t0 = time.perf_counter()
        while len(todo):
            launches += 1
            if launches > max_rounds:
                raise RuntimeError("too many pauses in one segment")
            lo, hi, row = self._bounds_and_rows(MW[todo])
            if metal:
                self._metal_launch_round(mst, todo, row, lo, hi, rem, count)
            else:
                Zc2, static = self._tables()
                MLO = np.zeros(n, np.int64); MHI = np.zeros(n, np.int64)
                MLO[todo], MHI[todo] = lo, hi
                TAU = np.zeros(n)
                TAU[todo] = rem[todo]
                if gpu:
                    blocks = (len(todo) + self.tpb - 1) // self.tpb
                    d_idx, d_row = c.to_device(todo), c.to_device(row)
                    dMW, dMLO, dMHI, dMS, dTAU = (c.to_device(a) for a in (MW, MLO, MHI, self._mstop, TAU))
                    self._init[blocks, self.tpb](d_idx, d_row, dX, dP, dB, dW, *args, Zc2, L.bshift, L.nlev, *static)
                    self._walk[blocks, self.tpb](d_idx, d_row, dX, dP, dB, dW, dS, dEV, dMX, dTAU, dC, int(count), *args,
                                                 Zc2, L.bshift, L.nlev, invs, *static,
                                                 dMW, dMLO, dMHI, dMS, dVC, dDM, dRF, dPR, dTP)
                    c.synchronize()
                    MW, PR, TP, EVh = dMW.copy_to_host(), dPR.copy_to_host(), dTP.copy_to_host(), dEV.copy_to_host()
                else:
                    self._init(todo, row, X, P, B, W, *args, Zc2, L.bshift, L.nlev, *static)
                    self._walk(todo, row, X, P, B, W, S, EV, MX, TAU, CNT, int(count), *args, Zc2, L.bshift, L.nlev, invs,
                               *static, MW, MLO, MHI, self._mstop, self.vc, self.dmj, self.rf, PR, TP)
                    EVh = EV
            ev_t = EVh[todo]
            if (ev_t < 0).any():
                raise OverflowError("fixed-point overflow or a broken selection (events < 0) in %d walkers"
                                    % int((ev_t < 0).sum()))
            pr = PR[todo]
            pr_nz = pr != 0
            if not pr_nz.any():
                last[todo] = 0
                todo = todo[:0]
                break
            paused = todo[pr_nz]
            pr_p = pr[pr_nz]
            tp_p = TP[paused]
            rem_p = rem[paused] - tp_p
            rem[paused] = rem_p
            again = (tp_p == 0.0) & (last[paused] == pr_p) & (pr_p != 1)
            if again.any():
                first_a = int(np.flatnonzero(again)[0])
                raise RuntimeError("walker %d stopped again at once (reason %d): the handler did not clear it"
                                   % (paused[first_a], pr_p[first_a]))
            last[todo] = 0
            last[paused] = pr_p
            p1_cnt = int((pr_p == 1).sum())
            pauses[1] += p1_cnt
            if p1_cnt < len(pr_p):
                m2 = pr_p == 2
                m3 = pr_p == 3
                n2 = int(m2.sum())
                n3 = int(m3.sum())
                pauses[2] += n2
                pauses[3] += n3
                act = paused[pr_p >= 2]
                if len(act):
                    if gpu and not metal:
                        X = dX.copy_to_host()
                    if n2:
                        sel2 = paused[m2]
                        if self.handler is not None:
                            self.handler(X, sel2, 2, float(tau) - rem[sel2])
                        else:
                            self.divide(X, sel2, seed)
                        self._ndiv[sel2] += 1
                    if n3:
                        sel3 = paused[m3]
                        if self.handler is not None:
                            self.handler(X, sel3, 3, float(tau) - rem[sel3])
                        else:
                            raise RuntimeError("a pause_rx reaction fired and no handler was given")
                    MW[act] = X[act].astype(np.int64) @ self.wm
                    if gpu and not metal:
                        dX = c.to_device(X)
            todo = paused[rem_p > 0.0]
        if metal:
            X, EV, MX, CNT, MW, S = mst["X"], mst["EV"], mst["MX"], mst["CNT"], mst["MW"], mst["S"]
        elif gpu:
            c.synchronize()
            X, EV, MX, CNT, S = dX.copy_to_host(), dEV.copy_to_host(), dMX.copy_to_host(), dC.copy_to_host(), dS.copy_to_host()
        self.stats = {"launches": launches, "pauses": pauses, "levels": len(self._rows)}
        return {"X": X, "events": EV, "max_total": MX, "counts": CNT, "divisions": self._ndiv.copy(), "mass": MW,
                "seeds": S, "seconds": time.perf_counter() - t0, "launches": launches, "pauses": pauses,
                "mstop": self._mstop.copy()}
