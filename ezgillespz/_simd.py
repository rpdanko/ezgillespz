"""Eight walkers per CPU core: the generated-code walker in SIMD lanes.

The scalar walkers (codegen_kernel) run one walker per thread, and an event is a chain of dependent integer
operations, so a core spends most of its time waiting on latencies. Here eight walkers advance in lockstep, one per
lane of 8 x 64-bit vectors (one AVX-512 register, two AVX2 registers); a walker that finishes is masked off until all
eight are done. The arithmetic is the scalar walker's, lane by lane, so every walker is identical:

    propensities   fixed-point products (64-bit, modulo 2^64), kept from one event to the next; one is recomputed,
                   for all eight lanes, when a live lane has just changed one of its reactants (cached=True), so
                   every value is what a full recomputation gives; running sums every event
    clock          the integer -ln of species_kernel._nlog_int; the leading bit by count-leading-zeros (the same
                   exponent as the cascade), the 32 x 32-bit products as 32 x 32 -> 64 multiplies (the operands fit)
    reaction       r = high half of z * total (from 32-bit halves, as species_kernel._mulhi), and the number of
                   running sums at or below r, as the "stored" style counts it
    update         per species, the net change of the chosen reaction (a select per reaction that changes it)

The module writes LLVM IR for one model (rate constants and changes as literals) and compiles it for the host CPU
through llvmlite, which every Numba installation has. It is opt-in on CpuEngineG (simd=False is the default; simd=None
times both and picks SIMD only after reproducing the scalar walker exactly on a test batch and running faster with all
threads; simd=True forces it after the exactness check). EZG_SIMD=0 turns it off.

Measured on one Xeon core (this IR compiled for the host, against C versions of the scalar walkers, ns per event):

    model           reactions   scalar before   best scalar style now   SIMD AVX-512 (full / cached)   AVX2, cached
    exmisa              16          32.5              19.5                     10.7 / 9.5                 17.0
    erk_activation      65          62.1              17.1                     20.4 / 20.1                45.7
    sir_ring_20        120          93.5              20.8                     65.9 / 65.6               115.5

so the lanes pay only on small networks: beyond a few dozen reactions the running sums, the comparisons that pick
the reaction and the per-species selects, all proportional to the network, cost more than the scalar cached-
propensity walkers spend per event, whether or not the propensities are cached. Hyperthreading helps the latency-bound scalar walker more than this
one, so CpuEngineG(simd=None) times both on the machine, with all threads, before choosing.
"""
import ctypes
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .species_kernel import (GAMMA, M1, M2, LIMIT, OVERFLOW, CLOCK, NLOG_C, NLOG_N, NLOG_LN2, NLOG_A1, NLOG_A2, NLOG_A3,
                             NLOG_A4, NLOG_H, NLOG_S, NLOG_ONE, NLOG_Q, F)

W = 8                                      # lanes
ENABLED = os.environ.get("EZG_SIMD", "1").strip().lower() not in ("0", "off", "no", "false")
MAX_REACTIONS = 48                         # above this the scalar cached-propensity walkers do less work per event


def usable(model):
    """Mass action only (functional rates use tables per walker), the integer clock, and a small network."""
    return (ENABLED and CLOCK == "int" and not getattr(model, "has_functions", False)
            and 1 <= model.nr <= MAX_REACTIONS and model.ns >= 1)


# ----------------------------------------------------------------------------- IR text
def _i64(v):
    v = int(v) & ((1 << 64) - 1)
    return v - (1 << 64) if v >= (1 << 63) else v


def _fhex(v):
    """An IR float literal for the float32 value v (IR writes floats as the hex of the equal double)."""
    return "0x%016X" % struct.unpack("<Q", struct.pack("<d", float(np.float32(v))))[0]


def _splat(ty, v):
    return "<" + ", ".join("%s %s" % (ty, v) for _ in range(W)) + ">"


def _deltas(model):
    D = np.zeros((model.nr, model.ns), np.int64)
    for q in range(model.nr):
        for p in range(int(model.sp[q]), int(model.sp[q + 1])):
            D[q, int(model.si[p])] += int(model.sv[p])
    return D


class _Fn:
    def __init__(self):
        self.lines, self.n = [], 0

    def __call__(self, rhs):
        self.n += 1
        name = "%%t%d" % self.n
        self.lines.append("  %s = %s" % (name, rhs))
        return name


def walker_ir(model, opaque=True, cached=True):
    """LLVM IR for `ezg_walk(X, S, EV, MX, n, tau)`: walkers 0..n-1 (n a multiple of 8) for time tau, in place, as
    codegen_kernel's CPU run does: X (n, ns) int32 counts, S uint64 generator states, EV int64 (+= events),
    MX uint64 (largest total). The arrays are passed as addresses.

    cached: keep every propensity from one event to the next and recompute one (for all eight lanes) only when a
    lane has just changed one of its reactants; the values are those a full recomputation gives."""
    nr, ns = model.nr, model.ns
    V, M, VF, VD = "<8 x i64>", "<8 x i1>", "<8 x float>", "<8 x double>"
    P = (lambda t: "ptr") if opaque else (lambda t: t + "*")
    C = lambda v: _splat("i64", _i64(v))
    TRUE = _splat("i1", "true")
    D = _deltas(model)
    K = [int(k) for k in model.K]

    head = ["@ezg_nc = private unnamed_addr constant [64 x i64] [%s], align 8" % ", ".join("i64 %d" % int(v) for v in NLOG_C),
            "@ezg_nn = private unnamed_addr constant [64 x i64] [%s], align 8" % ", ".join("i64 %d" % int(v) for v in NLOG_N),
            "declare %s @llvm.ctlz.v8i64(%s, i1)" % (V, V), ""]

    # ---------------------------------------------------------------- entry and lane loads
    E = _Fn()
    E.lines += ["  %%X = inttoptr i64 %%xp to %s" % P("i32"), "  %%S = inttoptr i64 %%sp to %s" % P("i64"),
                "  %%EV = inttoptr i64 %%evp to %s" % P("i64"), "  %%MX = inttoptr i64 %%mxp to %s" % P("i64"),
                "  %%tau0 = insertelement %s undef, double %%tau, i32 0" % VD,
                "  %%tauv = shufflevector %s %%tau0, %s undef, <8 x i32> zeroinitializer" % (VD, VD),
                "  br label %batch"]
    B = _Fn()
    B.n = 100000
    x0, s0 = [], None
    for k in range(ns):
        v = "zeroinitializer"
        for l in range(W):
            idx = B("add i64 %%b, %d" % l)
            off = B("mul i64 %s, %d" % (idx, ns))
            off = B("add i64 %s, %d" % (off, k))
            p = B("getelementptr inbounds i32, %s %%X, i64 %s" % (P("i32"), off))
            e = B("load i32, %s %s, align 4" % (P("i32"), p))
            e = B("sext i32 %s to i64" % e)
            v = B("insertelement %s %s, i64 %s, i32 %d" % (V, v, e, l))
        x0.append(v)
    v = "zeroinitializer"
    for l in range(W):
        idx = B("add i64 %%b, %d" % l)
        p = B("getelementptr inbounds i64, %s %%S, i64 %s" % (P("i64"), idx))
        e = B("load i64, %s %s, align 8" % (P("i64"), p))
        v = B("insertelement %s %s, i64 %s, i32 %d" % (V, v, e, l))
    s0 = v

    # ---------------------------------------------------------------- one event for the eight lanes
    L = _Fn()
    L.n = 200000
    x = ["%%x%d" % k for k in range(ns)]

    def mix(z):
        a = L("lshr %s %s, %s" % (V, z, C(30))); b = L("xor %s %s, %s" % (V, z, a)); c = L("mul %s %s, %s" % (V, b, C(M1)))
        d = L("lshr %s %s, %s" % (V, c, C(27))); e = L("xor %s %s, %s" % (V, c, d)); f = L("mul %s %s, %s" % (V, e, C(M2)))
        g = L("lshr %s %s, %s" % (V, f, C(31)))
        return L("xor %s %s, %s" % (V, f, g))

    def smul32(a, b):                       # both operands fit 32 signed bits: one 32 x 32 -> 64 multiply
        a = L("sext <8 x i32> %s to %s" % (L("trunc %s %s to <8 x i32>" % (V, a)), V))
        if not b.startswith("<"):
            b = L("sext <8 x i32> %s to %s" % (L("trunc %s %s to <8 x i32>" % (V, b)), V))
        return L("mul %s %s, %s" % (V, a, b))

    def gather(table, j):
        v = "zeroinitializer"
        for l in range(W):
            jl = L("extractelement %s %s, i32 %d" % (V, j, l))
            p = L("getelementptr inbounds [64 x i64], %s @%s, i64 0, i64 %s" % (P("[64 x i64]"), table, jl))
            e = L("load i64, %s %s, align 8" % (P("i64"), p))
            v = L("insertelement %s %s, i64 %s, i32 %d" % (V, v, e, l))
        return v

    def nlog(k):
        xx = L("add %s %s, %s" % (V, L("shl %s %s, %s" % (V, k, C(1))), C(1)))
        lz = L("call %s @llvm.ctlz.v8i64(%s %s, i1 false)" % (V, V, xx))
        e = L("sub %s %s, %s" % (V, C(63), lz))
        m = L("shl %s %s, %s" % (V, xx, L("sub %s %s, %s" % (V, C(30), e))))
        j = L("and %s %s, %s" % (V, L("lshr %s %s, %s" % (V, m, C(24))), C(63)))
        cj, nj = gather("ezg_nc", j), gather("ezg_nn", j)
        m32 = C(0xFFFFFFFF)                 # m < 2^31 and C_j < 2^31: masking exposes a 32 x 32 -> 64 multiply
        prod = L("mul %s %s, %s" % (V, L("and %s %s, %s" % (V, m, m32)), L("and %s %s, %s" % (V, cj, m32))))
        mp = L("ashr %s %s, %s" % (V, L("add %s %s, %s" % (V, prod, C(NLOG_H))), C(NLOG_S)))
        t = L("sub %s %s, %s" % (V, mp, C(NLOG_ONE)))
        step = lambda q, a: L("add %s %s, %s" % (V, C(a), L("ashr %s %s, %s" % (V, L("add %s %s, %s" % (V, q, C(NLOG_H))), C(NLOG_S)))))
        q = step(smul32(t, C(NLOG_A4)), NLOG_A3)
        q = step(smul32(t, q), NLOG_A2)
        q = step(smul32(t, q), NLOG_A1)
        lnm = L("add %s %s, %s" % (V, L("ashr %s %s, %s" % (V, L("add %s %s, %s" % (V, smul32(t, q), C(NLOG_H))), C(NLOG_S))), nj))
        a = L("mul %s %s, %s" % (V, L("sub %s %s, %s" % (V, C(25), e)), C(NLOG_LN2)))
        Ev = L("sub %s %s, %s" % (V, L("ashr %s %s, %s" % (V, L("add %s %s, %s" % (V, a, C(512))), C(10))), lnm))
        Ev = L("select %s %s, %s %s, %s %s" % (M, L("icmp slt %s %s, %s" % (V, Ev, C(1))), V, C(1), V, Ev))
        return L("fmul %s %s, %s" % (VF, L("sitofp %s %s to %s" % (V, Ev, VF)), _splat("float", _fhex(NLOG_Q))))

    def mulhi(z, t):
        m32 = C(0xFFFFFFFF)
        zl = L("and %s %s, %s" % (V, z, m32)); zh = L("lshr %s %s, %s" % (V, z, C(32)))
        tl = L("and %s %s, %s" % (V, t, m32)); th = L("lshr %s %s, %s" % (V, t, C(32)))
        ll = L("mul %s %s, %s" % (V, zl, tl)); lh = L("mul %s %s, %s" % (V, zl, th))
        hl = L("mul %s %s, %s" % (V, zh, tl)); hh = L("mul %s %s, %s" % (V, zh, th))
        mid = L("add %s %s, %s" % (V, L("add %s %s, %s" % (V, L("lshr %s %s, %s" % (V, ll, C(32))), L("and %s %s, %s" % (V, lh, m32)))),
                                    L("and %s %s, %s" % (V, hl, m32))))
        u = L("add %s %s, %s" % (V, hh, L("lshr %s %s, %s" % (V, lh, C(32)))))
        u = L("add %s %s, %s" % (V, u, L("lshr %s %s, %s" % (V, hl, C(32)))))
        return L("add %s %s, %s" % (V, u, L("lshr %s %s, %s" % (V, mid, C(32)))))

    def term(q, xs, F_):
        a, prev, mm = C(K[q]), -1, 0
        for sp_ in model.reactants[q]:
            mm = mm + 1 if sp_ == prev else 0
            prev = sp_
            f = xs[sp_] if mm == 0 else F_("sub %s %s, %s" % (V, xs[sp_], C(mm)))
            a = F_("mul %s %s, %s" % (V, a, f))
        return a                            # a zero-order reaction: the constant vector itself

    changing = set(int(k) for k in range(ns) if D[:, k].any())
    varies = [any(sp_ in changing for sp_ in model.reactants[q]) for q in range(nr)]
    if cached:
        a_in = [term(q, x0, B) for q in range(nr)]       # a reaction whose reactants never change keeps this value
        acur = ["%%a%d" % q if varies[q] else a_in[q] for q in range(nr)]
    c = []
    for q in range(nr):                     # propensities and running sums
        a = acur[q] if cached else term(q, x, L)
        if c:
            c.append(L("add %s %s, %s" % (V, c[-1], a)))
        else:
            c.append(a if a.startswith("%") else L("add %s %s, zeroinitializer" % (V, a)))
    tot = c[-1]
    z0 = L("icmp eq %s %s, zeroinitializer" % (V, tot))
    nz0 = L("xor %s %s, %s" % (M, z0, TRUE))
    ovc = L("icmp uge %s %s, %s" % (V, tot, C(LIMIT)))
    live = L("and %s %%A, %s" % (M, nz0))
    ov = L("and %s %s, %s" % (M, live, ovc))
    A1 = L("and %s %s, %s" % (M, live, L("xor %s %s, %s" % (M, ovc, TRUE))))
    ev1 = L("select %s %s, %s %s, %s %%ev" % (M, ov, V, C(OVERFLOW), V))
    up = L("and %s %s, %s" % (M, A1, L("icmp ugt %s %s, %%mx" % (V, tot))))
    mxN = L("select %s %s, %s %s, %s %%mx" % (M, up, V, tot, V))
    s1 = L("add %s %%s, %s" % (V, C(GAMMA)))
    z1 = mix(s1)
    s2 = L("add %s %s, %s" % (V, s1, C(GAMMA)))
    z2 = mix(s2)
    sN = L("select %s %s, %s %s, %s %%s" % (M, A1, V, s2, V))
    dt = L("fdiv %s %s, %s" % (VF, nlog(L("lshr %s %s, %s" % (V, z1, C(40)))),
                              L("fmul %s %s, %s" % (VF, L("uitofp %s %s to %s" % (V, tot, VF)),
                                                    _splat("float", _fhex(F(2.0 ** -model.scale_bits)))))))
    tn = L("fadd %s %%t, %s" % (VD, L("fpext %s %s to %s" % (VF, dt, VD))))
    tN = L("select %s %s, %s %s, %s %%t" % (M, A1, VD, tn, VD))
    A2 = L("and %s %s, %s" % (M, A1, L("xor %s %s, %s" % (M, L("fcmp ogt %s %s, %%tauv" % (VD, tn)), TRUE))))
    r = mulhi(z2, tot)
    j = "zeroinitializer"
    for q in range(nr - 1):
        j = L("add %s %s, %s" % (V, j, L("zext %s %s to %s" % (M, L("icmp uge %s %s, %s" % (V, r, c[q])), V))))
    eq = {}
    xN = []
    for k in range(ns):
        qs = [q for q in range(nr) if D[q, k] != 0]
        if not qs:
            xN.append(x[k])
            continue
        d = "zeroinitializer"
        for q in qs:
            if q not in eq:
                eq[q] = L("icmp eq %s %s, %s" % (V, j, C(q)))
            d = L("select %s %s, %s %s, %s %s" % (M, eq[q], V, C(D[q, k]), V, d))
        xN.append(L("select %s %s, %s %s, %s %s" % (M, A2, V, L("add %s %s, %s" % (V, x[k], d)), V, x[k])))
    evN = L("add %s %s, %s" % (V, ev1, L("zext %s %s to %s" % (M, A2, V))))
    latch, aN = "loop", {}
    if cached:
        chg = {}
        for k in sorted(changing):          # did any live lane just change species k?
            moved = L("and %s %s, %s" % (M, A2, L("icmp ne %s %s, %s" % (V, xN[k], x[k]))))
            chg[k] = L("icmp ne i8 %s, 0" % L("bitcast %s %s to i8" % (M, moved)))
        prev_block = "loop"
        for q in [q for q in range(nr) if varies[q]]:
            sp_set = sorted(set(sp_ for sp_ in model.reactants[q] if sp_ in changing))
            need = chg[sp_set[0]]
            for sp_ in sp_set[1:]:
                need = L("or i1 %s, %s" % (need, chg[sp_]))
            L.lines.append("  br i1 %s, label %%rc%d, label %%rj%d" % (need, q, q))
            L.lines.append("rc%d:" % q)
            new = term(q, xN, L)
            L.lines.append("  br label %%rj%d" % q)
            L.lines.append("rj%d:" % q)
            aN[q] = L("phi %s [ %s, %%rc%d ], [ %%a%d, %%%s ]" % (V, new, q, q, prev_block))
            prev_block = "rj%d" % q
        latch = prev_block
    anyl = L("icmp ne i8 %s, 0" % L("bitcast %s %s to i8" % (M, A2)))
    L.lines.append("  br i1 %s, label %%loop, label %%done" % anyl)

    phis = ["  %s = phi %s [ %s, %%batch ], [ %s, %%%s ]" % (x[k], V, x0[k], xN[k], latch) for k in range(ns)]
    phis += ["  %%a%d = phi %s [ %s, %%batch ], [ %s, %%%s ]" % (q, V, a_in[q], aN[q], latch) for q in aN]
    phis += ["  %%s = phi %s [ %s, %%batch ], [ %s, %%%s ]" % (V, s0, sN, latch),
             "  %%t = phi %s [ zeroinitializer, %%batch ], [ %s, %%%s ]" % (VD, tN, latch),
             "  %%ev = phi %s [ zeroinitializer, %%batch ], [ %s, %%%s ]" % (V, evN, latch),
             "  %%mx = phi %s [ zeroinitializer, %%batch ], [ %s, %%%s ]" % (V, mxN, latch),
             "  %%A = phi %s [ %s, %%batch ], [ %s, %%%s ]" % (M, TRUE, A2, latch)]

    # ---------------------------------------------------------------- stores
    Dn = _Fn()
    Dn.n = 300000
    for k in range(ns):
        for l in range(W):
            idx = Dn("add i64 %%b, %d" % l)
            off = Dn("add i64 %s, %d" % (Dn("mul i64 %s, %d" % (idx, ns)), k))
            p = Dn("getelementptr inbounds i32, %s %%X, i64 %s" % (P("i32"), off))
            e = Dn("trunc i64 %s to i32" % Dn("extractelement %s %s, i32 %d" % (V, xN[k], l)))
            Dn.lines.append("  store i32 %s, %s %s, align 4" % (e, P("i32"), p))
    for l in range(W):
        idx = Dn("add i64 %%b, %d" % l)
        p = Dn("getelementptr inbounds i64, %s %%S, i64 %s" % (P("i64"), idx))
        Dn.lines.append("  store i64 %s, %s %s, align 8" % (Dn("extractelement %s %s, i32 %d" % (V, sN, l)), P("i64"), p))
        p = Dn("getelementptr inbounds i64, %s %%EV, i64 %s" % (P("i64"), idx))
        old = Dn("load i64, %s %s, align 8" % (P("i64"), p))
        Dn.lines.append("  store i64 %s, %s %s, align 8" % (Dn("add i64 %s, %s" % (old, Dn("extractelement %s %s, i32 %d" % (V, evN, l)))),
                                                           P("i64"), p))
        p = Dn("getelementptr inbounds i64, %s %%MX, i64 %s" % (P("i64"), idx))
        old = Dn("load i64, %s %s, align 8" % (P("i64"), p))
        nv = Dn("extractelement %s %s, i32 %d" % (V, mxN, l))
        Dn.lines.append("  store i64 %s, %s %s, align 8" % (Dn("select i1 %s, i64 %s, i64 %s" % (Dn("icmp ugt i64 %s, %s" % (nv, old)), nv, old)),
                                                           P("i64"), p))
    Dn.lines += ["  %bn = add i64 %b, 8", "  %more = icmp ult i64 %bn, %n", "  br i1 %more, label %batch, label %exit"]

    B.lines.append("  br label %loop")
    body = (["define void @ezg_walk(i64 %xp, i64 %sp, i64 %evp, i64 %mxp, i64 %n, double %tau) {", "entry:"] + E.lines +
            ["batch:", "  %b = phi i64 [ 0, %entry ], [ %bn, %done ]"] + B.lines +
            ["loop:"] + phis + L.lines + ["done:"] + Dn.lines + ["exit:", "  ret void", "}"])
    return "\n".join(head + body) + "\n"


# ----------------------------------------------------------------------------- compiling and running
def _opaque():
    import llvmlite.binding as llvm
    return tuple(llvm.llvm_version_info) >= (15,)


def _compile_llvmlite(ir):
    """(objects to keep alive, address of ezg_walk), compiled for the host CPU through llvmlite's MCJIT."""
    import llvmlite.binding as llvm
    for f in ("initialize", "initialize_native_target", "initialize_native_asmprinter"):
        try:
            getattr(llvm, f)()
        except Exception:
            pass
    target = llvm.Target.from_default_triple()
    tm = target.create_target_machine(cpu=llvm.get_host_cpu_name(), features=llvm.get_host_cpu_features().flatten(),
                                      opt=3)
    mod = llvm.parse_assembly(ir)
    mod.verify()
    ee = llvm.create_mcjit_compiler(mod, tm)
    ee.finalize_object()
    addr = ee.get_function_address("ezg_walk")
    if not addr:
        raise RuntimeError("ezg_walk not found after compilation")
    return (ee, mod, tm), addr


_PROTO = ctypes.CFUNCTYPE(None, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                          ctypes.c_double)
_POOLS = {}
_LOCK = threading.Lock()


def _after_fork_in_child():
    """A forked child inherits the executors but not their threads: work submitted to them would never run."""
    global _LOCK
    _POOLS.clear()
    _LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _pool(T):
    key = (os.getpid(), T)                    # and keyed on the process, in case a fork hook did not run
    with _LOCK:
        if key not in _POOLS:
            _POOLS[key] = ThreadPoolExecutor(max_workers=T)
        return _POOLS[key]


class SimdWalker:
    """The compiled 8-lane walker for one model at its current scale."""

    def __init__(self, model, compile=None, opaque=None, cached=True):
        self.ns = model.ns
        ir = walker_ir(model, _opaque() if opaque is None else opaque, cached)
        self._keep, addr = (compile or _compile_llvmlite)(ir)
        self._fn = _PROTO(addr)

    def run(self, X, S, EV, MX, tau, threads=None):
        """In place, as codegen_kernel's CPU run: X (n, ns) int32, S uint64, EV int64 (+= events), MX uint64 (max).
        Walkers are padded to a multiple of 8 with copies of the last one, whose results are dropped; chunks of
        walkers run on `threads` threads (ctypes releases the GIL during each call)."""
        n = len(X)
        if n == 0:
            return
        npad = -(-n // W) * W
        exact = (X.ndim == 2 and X.shape[1] == self.ns and X.dtype == np.int32 and S.dtype == np.uint64
                 and EV.dtype == np.int64 and MX.dtype == np.uint64
                 and X.flags.c_contiguous and S.flags.c_contiguous and EV.flags.c_contiguous and MX.flags.c_contiguous)
        if npad != n or not exact:                       # the compiled walker reads raw int32 / uint64 / int64 rows
            pad = npad - n
            Xp = np.ascontiguousarray(np.concatenate([X, np.repeat(X[-1:], pad, 0)]), dtype=np.int32)
            Sp = np.ascontiguousarray(np.concatenate([S, np.repeat(S[-1:], pad)]), dtype=np.uint64)
            EVp = np.ascontiguousarray(np.concatenate([EV, np.zeros(pad, EV.dtype)]), dtype=np.int64)
            MXp = np.ascontiguousarray(np.concatenate([MX, np.zeros(pad, MX.dtype)]), dtype=np.uint64)
        else:
            Xp, Sp, EVp, MXp = X, S, EV, MX
        if threads is None:
            import numba as nb
            threads = nb.get_num_threads()
        T = max(1, int(threads))
        chunk = max(W, (npad // (T * 8)) // W * W)            # about 8 chunks per thread, handed out as threads free up
        ns, xa, sa, ea, ma = self.ns, Xp.ctypes.data, Sp.ctypes.data, EVp.ctypes.data, MXp.ctypes.data

        def work(o):
            m = min(chunk, npad - o)
            self._fn(xa + o * ns * 4, sa + o * 8, ea + o * 8, ma + o * 8, m, float(tau))
        offsets = list(range(0, npad, chunk))
        if T > 1 and len(offsets) > 1:
            list(_pool(T).map(work, offsets))
        else:
            for o in offsets:
                work(o)
        if Xp is not X:
            X[...] = Xp[:n]; S[...] = Sp[:n]; EV[...] = EVp[:n]; MX[...] = MXp[:n]
