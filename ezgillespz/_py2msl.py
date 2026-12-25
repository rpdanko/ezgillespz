"""
Python -> Metal Shading Language, for the numba-compatible subset the ezgillespz kernels are written in.

The kernels exist once, as Python: build3 / build5 in species_kernel.py and compact_kernel.py, walker_source in
codegen_kernel.py, and the device functions they close over.  The CPU engines hand those to Numba; the CUDA
engines hand them to numba.cuda; the Metal engines hand them to this module, which type-infers them and emits MSL.
No algorithm is written twice.

Typical use (see MetalEngine3 / MetalEngine5 / MetalEngineG)::

    tp = Transpiler(module_globals, closure_vars, native={"mulhi": ("mulhi", U64)})
    tp._arrays = {"G": "ulong", "K": "ulong", ...}        # device-pointer parameters, element type
    pt = {name: msl_type for each parameter}              # scalars and array element types
    at = tp._infer_fn(function_ast(fn.fn), pt)
    msl = tp._emit_static_fn(function_ast(fn.fn), pt, at, name="walk5",
                             array_params={...})          # arrays are (device T*, long stride) pairs

Naming and shapes: a kernel that binds more than 31 buffers (Metal's limit) packs its read-only tables into one
blob buffer and its scalars into another; the kernel entry the engines write then reads typed slices out of them
at fixed byte offsets.  Tuple returns become an MSL struct, since MSL has no tuples.

MSL has no double precision on Apple silicon, so the engines map the kernels' T (float64) cast to float32; see
docs/KNOWN_ISSUES.md.
"""

from __future__ import annotations

import ast
import inspect
import math
import os
import struct as _struct
import textwrap

import numpy as np


# ---------------------------------------------------------------------------
# AGX optimization flags (default: all enabled; env var allows clean AB/BA ablation)
# ---------------------------------------------------------------------------

def agx_opt_flags() -> frozenset[str]:
    """Active Apple AGX arithmetic optimization flags from EZG_METAL_AGX_OPT."""
    raw = os.environ.get("EZG_METAL_AGX_OPT", "all").strip().lower()
    if raw in ("", "all", "1", "true", "on"):
        return frozenset({"nlog", "combscale", "fastconv", "u32mul", "mulhi_j"})
    if raw in ("none", "0", "false", "off"):
        return frozenset()
    return frozenset(tok.strip() for tok in raw.split(",") if tok.strip())


def agx_nlog_msl_helpers() -> str:
    """Bit-exact Apple AGX _nlog_rawE + _u35_to_f32 MSL helpers (0 / 2^24 mismatches vs CPU _nlog_int).

    Uses packed constant int2 _NLOG_CN[64] (single 64-bit load for C and N) and drops the dead
    E < 1 clamp (verified E in [32, 18606527949] over all 2^24 inputs).
    """
    from . import species_kernel as sk
    cn = ", ".join(f"int2({int(c)}, {int(n)})" for c, n in zip(sk.NLOG_C, sk.NLOG_N))
    ln2 = int(sk.NLOG_LN2)
    a3 = int(sk.NLOG_A3)
    return (
        f"constant int2 _NLOG_CN[64] = {{{cn}}};\n"
        "static inline float _u35_to_f32(ulong x) {\n"
        "    uint2 v = as_type<uint2>(x);\n"
        "    uint shifted = (v.y << 29) | (v.x >> 3) | ((v.x & 7u) != 0u ? 1u : 0u);\n"
        "    return (v.y == 0u) ? (float)v.x : ((float)shifted * 8.0f);\n"
        "}\n"
        "static inline float _nlog_rawE(ulong k) {\n"
        "    uint x = ((uint)k << 1) | 1u;\n"
        "    uint e = 31u - metal::clz(x);\n"
        "    uint m = x << (30u - e);\n"
        "    uint j = (m >> 24) & 63u;\n"
        "    int2 cn = _NLOG_CN[j];\n"
        "    int mp = (int)(((ulong)m * (ulong)(uint)cn.x + 536870912UL) >> 30);\n"
        "    int t = mp - 1073741824;\n"
        f"    int q = {a3} + ((2 - t) >> 2);\n"
        "    q = (-536870912) + (int)(((long)t * (long)q + 536870912L) >> 30);\n"
        "    q = 1073741824 + (int)(((long)t * (long)q + 536870912L) >> 30);\n"
        "    int lnm = (int)(((long)t * (long)q + 536870912L) >> 30) + cn.y;\n"
        f"    ulong E = (ulong)((((long)(25u - e) * {ln2}L + 512L) >> 10) - (long)lnm);\n"
        "    return _u35_to_f32(E);\n"
        "}\n"
    )


def agx_clock_msl_helpers(u64_to_f32: bool = True, fast_ticks: bool = True) -> str:
    """Bit-exact Apple AGX _u64_to_f32_lt62 and _f32_clock_ticks MSL helpers."""
    parts = []
    if u64_to_f32:
        parts.append(
            "static inline float _u64_to_f32_lt62(ulong x) {\n"
            "    uint2 v = as_type<uint2>(x);\n"
            "    if (v.y == 0u) return (float)v.x;\n"
            "    uint lz = metal::clz(v.y);\n"
            "    uint sh = 32u - lz;\n"
            "    uint hi32 = (v.y << lz) | (v.x >> sh);\n"
            "    uint sticky = ((v.x << lz) != 0u) ? 1u : 0u;\n"
            "    float f = (float)(hi32 | sticky);\n"
            "    return as_type<float>(as_type<uint>(f) + (sh << 23));\n"
            "}\n"
        )
    if fast_ticks:
        parts.append(
            "static inline long _f32_clock_ticks(float _clkt) {\n"
            "    float f = ((_clkt < 4611686018427387904.0f) ? _clkt : 4611686018427387904.0f) + 0.5f;\n"
            "    uint bits = as_type<uint>(f);\n"
            "    int sh = (int)(bits >> 23) - 150;\n"
            "    uint mant = (bits & 0x7FFFFFu) | 0x800000u;\n"
            "    if (sh >= 0) {\n"
            "        return (long)((ulong)mant << (uint)sh);\n"
            "    }\n"
            "    return (long)((sh > -24) ? (mant >> (uint)(-sh)) : 0u);\n"
            "}\n"
        )
    return "".join(parts)


def clock_scale_eff(tau, invs) -> float:
    """Combined exact power-of-two scale float32(clock_scale(tau) * 2^-30 / invs)."""
    cs = clock_scale(tau)
    with np.errstate(over="ignore", under="ignore"):
        return float(np.float32(float(cs) * (2.0 ** -30) / float(invs)))

# ---------------------------------------------------------------------------
# Type lattice
# ---------------------------------------------------------------------------

U64, I64, I32, U32, F32, F64 = "ulong", "long", "int", "uint", "float", "double"
I16, U16, I8, U8 = "short", "ushort", "char", "uchar"
BOOL = "bool"
INTLIT   = "__intlit__"    # integer literal – flexible, adopts context
FLOATLIT = "__floatlit__"  # float literal   – flexible, adopts context
UNKNOWN  = "__unknown__"

_SIGNED_INT  = {I64, I32, I16, I8}
_UNSIGNED_INT = {U64, U32, U16, U8}
_INT_TYPES   = _SIGNED_INT | _UNSIGNED_INT
_FLOAT_TYPES = {F32, F64}
_NUM_TYPES   = _INT_TYPES | _FLOAT_TYPES
_WEAK        = {INTLIT, FLOATLIT}

_RANK = {BOOL: 0, I8: 1, U8: 2, I16: 3, U16: 4, I32: 5, U32: 6, I64: 7, U64: 8, F32: 9, F64: 10}

# struct.pack format for each MSL type
_FMT = {U64: "Q", I64: "q", I32: "i", U32: "I", I16: "h", U16: "H", I8: "b", U8: "B", F32: "f", F64: "d", BOOL: "?"}

_MSL_CAST = {U64: "(ulong)", I64: "(long)", I32: "(int)", U32: "(uint)",
             I16: "(short)", U16: "(ushort)", I8: "(char)", U8: "(uchar)",
             F32: "(float)", F64: "(double)"}

_NP_TYPE_TO_MSL = {
    np.uint64:  U64, np.int64: I64, np.int32: I32, np.uint32: U32,
    np.int16: I16, np.uint16: U16, np.int8: I8, np.uint8: U8,
    np.float32: F32, np.float64: F64, np.bool_: BOOL,
}


def _np_to_msl(v) -> str | None:
    """MSL type string for a numpy scalar, a numpy scalar *class* (as used in the
    kernel sources' helper namespaces), or a plain Python numeric value."""
    # numpy scalar classes, e.g. np.float32 passed as U / F / T / I64
    if isinstance(v, type) and v in _NP_TYPE_TO_MSL:
        return _NP_TYPE_TO_MSL[v]
    if isinstance(v, np.uint64):
        return U64
    if isinstance(v, np.int64):
        return I64
    if isinstance(v, np.int32):
        return I32
    if isinstance(v, np.uint32):
        return U32
    if isinstance(v, np.int16):
        return I16
    if isinstance(v, np.uint16):
        return U16
    if isinstance(v, np.int8):
        return I8
    if isinstance(v, np.uint8):
        return U8
    if isinstance(v, np.float32):
        return F32
    if isinstance(v, (float, np.float64)):
        return F64
    if isinstance(v, (bool, np.bool_)):
        return BOOL
    if isinstance(v, int):
        return I32 if -(1 << 31) <= v < (1 << 31) else I64
    return None


def _join(a: str, b: str) -> str:
    """Unify two types (symmetric); raises if incompatible signed/unsigned mix."""
    if a == b:
        return a
    if a == UNKNOWN:
        return b
    if b == UNKNOWN:
        return a
    # weak literals adopt the other side
    if a in _WEAK and b not in _WEAK:
        if b in _FLOAT_TYPES:
            return b
        if a == INTLIT:
            return b    # intlit takes any int or float
        return b        # floatlit takes float types; if b is int, promote to double
    if b in _WEAK and a not in _WEAK:
        return _join(b, a)
    if a in _WEAK and b in _WEAK:
        # both weak: pick wider
        return F64 if FLOATLIT in (a, b) else INTLIT
    # both strong
    if a in _FLOAT_TYPES or b in _FLOAT_TYPES:
        # float wins; take wider
        return F64 if F64 in (a, b) else F32
    # both int
    ra, rb = _RANK.get(a, -1), _RANK.get(b, -1)
    if a in _SIGNED_INT and b in _UNSIGNED_INT or a in _UNSIGNED_INT and b in _SIGNED_INT:
        # sign conflict – take unsigned (matches numba's Python scalar behaviour
        # when one side is a uint64 constant; code is written to avoid true conflicts)
        return U64
    return a if ra >= rb else b


def _resolve_weak(t: str) -> str:
    """Resolve a weak type to its default strong type."""
    if t == INTLIT:
        return I32
    if t == FLOATLIT:
        return F64
    return t


def _literal_suffix(t: str, v, soft_f64: bool = False) -> str:
    """MSL literal representation of a numeric constant of type t."""
    t = _resolve_weak(t)
    if t == U64:
        iv = int(v) & 0xFFFFFFFFFFFFFFFF
        return f"0x{iv:016X}UL"
    if t == I64:
        return f"{int(v)}L"
    if t == I32:
        return f"{int(v)}"
    if t == U32:
        return f"{int(v) & 0xFFFFFFFF}U"
    if t == I16:
        return f"(short)({int(v)})"
    if t == U16:
        return f"(ushort)({int(v) & 0xFFFF})"
    if t == I8:
        return f"(char)({int(v)})"
    if t == U8:
        return f"(uchar)({int(v) & 0xFF})"
    if t == F32:
        fv = float(v)
        if math.isnan(fv):
            return "NAN"
        if math.isinf(fv):
            return "INFINITY" if fv > 0 else "(-INFINITY)"
        return f"{fv!r}f" if "." in repr(fv) or "e" in repr(fv) else f"{fv!r}.0f"
    if t == F64:
        if soft_f64:
            bits = _struct.unpack("<Q", _struct.pack("<d", float(v)))[0]
            return f"0x{bits:016X}UL"
        fv = float(v)
        if math.isnan(fv):
            return "NAN"
        if math.isinf(fv):
            return "INFINITY" if fv > 0 else "(-INFINITY)"
        return repr(fv) if "." in repr(fv) or "e" in repr(fv) else repr(fv) + ".0"
    if t == BOOL:
        return "true" if v else "false"
    return str(v)


# ---------------------------------------------------------------------------
# Constants table
# ---------------------------------------------------------------------------

_WELL_KNOWN: dict[str, tuple[str, object]] = {
    # name -> (msl_type, python_value)
    "UZERO":    (U64, np.uint64(0)),
    "U1":       (U64, np.uint64(1)),
    "LIMIT":    (U64, np.uint64(1 << 62)),
    "GAMMA":    (U64, np.uint64(0x9E3779B97F4A7C15)),
    "M1":       (U64, np.uint64(0xBF58476D1CE4E5B9)),
    "M2":       (U64, np.uint64(0x94D049BB133111EB)),
    "S30":      (U64, np.uint64(30)),
    "S27":      (U64, np.uint64(27)),
    "S31":      (U64, np.uint64(31)),
    "S32":      (U64, np.uint64(32)),
    "S40":      (U64, np.uint64(40)),
    "M32":      (U64, np.uint64(0xFFFFFFFF)),
    "C1":       (U64, np.uint64(0x5555555555555555)),
    "C2":       (U64, np.uint64(0x3333333333333333)),
    "C4":       (U64, np.uint64(0x0F0F0F0F0F0F0F0F)),
    "H01":      (U64, np.uint64(0x0101010101010101)),
    "SH1":      (U64, np.uint64(1)),
    "SH2":      (U64, np.uint64(2)),
    "SH4":      (U64, np.uint64(4)),
    "SH56":     (U64, np.uint64(56)),
    "HALF":     (F32, np.float32(0.5)),
    "INV24":    (F32, np.float32(2.0 ** -24)),
    "OVERFLOW": (I64, -(1 << 40)),
    "BADSEL":   (I64, -(1 << 41)),
    "OVERCAP":  (I64, -(1 << 42)),
    "BLK":      (I32, 4),
    "FLIM":     (F64, 4.0e18),
    "HASFN":    (BOOL, False),   # overridden by closure
}

_CAST_NAMES = {"U": U64, "I64": I64, "F": F32, "T": F64}

_MATH_FNS = {
    "exp", "log", "log2", "log10", "sqrt", "fabs",
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
    "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "floor", "ceil", "trunc", "rint", "fmod", "copysign", "pow",
}

_MATH_BOOL_FNS = {"isnan", "isinf", "isfinite"}

_MATH_CONSTS = {
    "inf": math.inf,
    "nan": math.nan,
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


# ---------------------------------------------------------------------------
# ------------------------------------------------------------------------------ integer clock
#
# The kernels accumulate the segment clock `t` in float64 on the CPU and in float32 on Metal (MSL has no
# double).  Left as a float the clock loses its last digits and, over a long segment, drifts far enough to
# move the segment boundary -- that drift is what makes a Metal walker differ from its CPU twin.
# Accumulating the clock as a scaled 64-bit integer keeps it exact: the increment is a float32, the scale
# is a power of two (so scaling is exact) and the scale is chosen per launch from tau, so a tick is always
# about 1e-16 of the segment whatever the model's timescale.
#
#   t = T(0.0)     ->  t = 0
#   t = t + T(x)   ->  _clkt = (x) * clkscale
#                      t = t + I64((_clkt if _clkt < 2**62 else 2**62) + 0.5)
#   t > tau        ->  t > I64((tau) * clkscale + 0.5)
#
# clkscale is a per-launch float32 scalar (clock_scale): a power of two with tau * clkscale in [2**52,
# 2**53), so tau converts to int64 exactly and one tick is ~1e-16 of the segment.  The increment is rounded
# to nearest (a fixed scale truncated, losing half a tick per event, always in the same direction), and the
# conversion is clamped to 2**62: that is above any threshold (at most 2**53) and far enough below int64's
# 2**63 that t += clamp cannot overflow, so one absurd waiting time (or an inf/nan rate) ends the segment
# exactly where the CPU's float clock would.
#
CLOCK_LIMIT = float(1 << 62)         # clamp for one increment: > any threshold, t + clamp < int64 max

CLOCK_SCALE_BITS = 52


def clock_scale(tau) -> float:
    """The per-launch clock scale: a power of two with tau * scale in [2**52, 2**53), exact in float32.

    `tau` is the segment length as the *host* has it (float64): the scale only depends on its magnitude, and
    the threshold built from it must come from the same float64 value the CPU engines compare against.
    """
    tau = float(tau)
    if not (tau > 0.0) or not math.isfinite(tau):
        return float(np.float32(2.0 ** 127)) if tau <= 0.0 else float(1 << 32)
    _m, p = math.frexp(tau)          # tau = m * 2**p with 0.5 <= m < 1
    k = CLOCK_SCALE_BITS + 1 - p
    if k > 127:
        k = 127
    if k >= -126:
        return math.ldexp(1.0, k)    # exact power of two in float32
    return float(np.float32(math.ldexp(1.0, k)))


def clock_threshold(tau) -> int:
    """tau in clock ticks: int(round(tau * clock_scale(tau))), from the float64 tau.

    Metal compares the integer clock against this instead of converting a float32 tau inside the kernel, so
    the segment ends where the CPU's float64 comparison puts it (a float32 tau moved it by up to 6e-8 of the
    segment, which separated 6 walkers in 20,000 in a CPU-only check)."""
    tau = float(tau)
    if tau <= 0.0:
        return -1
    if not math.isfinite(tau):
        return 1 << 62
    ticks = round(tau * clock_scale(tau))
    if ticks <= 0:
        return 0
    lim = 1 << 62
    return lim if ticks >= lim else ticks


def _match_wait_expr(node):
    """Match ``nlog(k_expr) / (F(tot_expr) * invs_name)`` -> (k_expr, tot_expr, invs_name) or None."""
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)):
        return None
    num, den = node.left, node.right
    if not (isinstance(num, ast.Call) and isinstance(num.func, ast.Name) and num.func.id == "nlog"
            and len(num.args) == 1):
        return None
    if not (isinstance(den, ast.BinOp) and isinstance(den.op, ast.Mult)):
        return None
    a, b = den.left, den.right
    if (isinstance(a, ast.Call) and isinstance(a.func, ast.Name) and a.func.id == "F"
            and len(a.args) == 1 and isinstance(b, ast.Name) and b.id in ("INVS", "invs")):
        return (num.args[0], a.args[0], b.id)
    return None


class _IntegerClock(ast.NodeTransformer):
    """Rewrite the float segment clock into a fixed-point integer one."""

    def __init__(self, fast_conv: bool = False, raw_nlog: bool = False):
        self.clocks = set()
        self.fast_conv = fast_conv
        self.raw_nlog = raw_nlog
        self.combined_invs: str | None = None
        self.used_fast_ticks: bool = False
        self.used_u64_to_f32: bool = False
        self.clock_read_as_seconds: bool = False

    def visit_Assign(self, node):
        target = node.targets[0] if len(node.targets) == 1 else None
        init = (isinstance(target, ast.Name) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name) and node.value.func.id == "T"
                and len(node.value.args) == 1 and isinstance(node.value.args[0], ast.Constant)
                and node.value.args[0].value == 0.0)
        if init:
            self.clocks.add(target.id)
            return ast.copy_location(ast.Assign(targets=[target], value=ast.Constant(value=0, kind=None)), node)
        step = (isinstance(target, ast.Name) and target.id in self.clocks
                and isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.Add)
                and isinstance(node.value.left, ast.Name) and node.value.left.id == target.id
                and isinstance(node.value.right, ast.Call) and isinstance(node.value.right.func, ast.Name)
                and node.value.right.func.id == "T" and len(node.value.right.args) == 1)
        if step:
            x = self.visit(node.value.right.args[0])
            tmp = ast.Name(id="_clkt", ctx=ast.Load())
            m = _match_wait_expr(x) if (self.fast_conv or self.raw_nlog) else None
            if m is not None:
                k_expr, tot_expr, invs_name = m
                if self.fast_conv:
                    self.used_u64_to_f32 = True
                    tot_f = ast.Call(func=ast.Name(id="_u64_to_f32_lt62", ctx=ast.Load()),
                                     args=[tot_expr], keywords=[])
                else:
                    tot_f = ast.Call(func=ast.Name(id="F", ctx=ast.Load()),
                                     args=[tot_expr], keywords=[])
                if self.raw_nlog:
                    self.combined_invs = invs_name
                    num_c = ast.Call(func=ast.Name(id="_nlog_rawE", ctx=ast.Load()),
                                     args=[k_expr], keywords=[])
                    quot = ast.BinOp(left=num_c, op=ast.Div(), right=tot_f)
                    scaled = ast.BinOp(left=quot, op=ast.Mult(),
                                       right=ast.Name(id="clkscale_eff", ctx=ast.Load()))
                else:
                    num_c = ast.Call(func=ast.Name(id="nlog", ctx=ast.Load()),
                                     args=[k_expr], keywords=[])
                    den = ast.BinOp(left=tot_f, op=ast.Mult(),
                                    right=ast.Name(id=invs_name, ctx=ast.Load()))
                    quot = ast.BinOp(left=num_c, op=ast.Div(), right=den)
                    scaled = ast.BinOp(left=quot, op=ast.Mult(),
                                       right=ast.Name(id="clkscale", ctx=ast.Load()))
            else:
                scaled = ast.BinOp(left=x, op=ast.Mult(), right=ast.Name(id="clkscale", ctx=ast.Load()))
            if self.fast_conv:
                self.used_fast_ticks = True
                cast = ast.Call(func=ast.Name(id="_f32_clock_ticks", ctx=ast.Load()),
                                args=[tmp], keywords=[])
            else:
                keep = ast.IfExp(
                    test=ast.Compare(left=tmp, ops=[ast.Lt()],
                                     comparators=[ast.Constant(value=CLOCK_LIMIT, kind=None)]),
                    body=tmp, orelse=ast.Constant(value=CLOCK_LIMIT, kind=None))
                rounded = ast.BinOp(left=keep, op=ast.Add(), right=ast.Constant(value=0.5, kind=None))
                cast = ast.Call(func=ast.Name(id="I64", ctx=ast.Load()), args=[rounded], keywords=[])
            return [ast.copy_location(ast.Assign(targets=[ast.Name(id="_clkt", ctx=ast.Store())],
                                                 value=scaled), node),
                    ast.copy_location(
                        ast.Assign(targets=[node.targets[0]],
                                   value=ast.BinOp(left=node.value.left, op=ast.Add(), right=cast)), node)]
        if isinstance(target, ast.Name) and target.id in self.clocks:
            raise NotImplementedError(f"unsupported assignment to integer clock {target.id!r}: {ast.unparse(node)}")
        node.value = self.visit(node.value)
        node.targets = [self.visit(tgt) for tgt in node.targets]
        return node

    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Name) and node.target.id in self.clocks:
            raise NotImplementedError(f"unsupported augmented assignment to integer clock {node.target.id!r}")
        return self.generic_visit(node)

    def _scale_bound(self, c):
        if isinstance(c, ast.Name) and c.id == "tau":
            return ast.Name(id="tauticks", ctx=ast.Load())
        scaled = ast.BinOp(left=c, op=ast.Mult(), right=ast.Name(id="clkscale", ctx=ast.Load()))
        rounded = ast.BinOp(left=scaled, op=ast.Add(), right=ast.Constant(value=0.5, kind=None))
        return ast.Call(func=ast.Name(id="I64", ctx=ast.Load()), args=[rounded], keywords=[])

    def visit_Compare(self, node):
        if len(node.comparators) == 1:
            if isinstance(node.left, ast.Name) and node.left.id in self.clocks:
                c = self.visit(node.comparators[0])
                node.comparators = [self._scale_bound(c)]
                return node
            if isinstance(node.comparators[0], ast.Name) and node.comparators[0].id in self.clocks:
                c = self.visit(node.left)
                node.left = self._scale_bound(c)
                return node
        return self.generic_visit(node)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self.clocks:
            # M1: outside init/step/direct-compare, expose the integer clock in seconds (T(t) / T(clkscale)).
            self.clock_read_as_seconds = True
            return ast.copy_location(
                ast.BinOp(
                    left=ast.Call(func=ast.Name(id="T", ctx=ast.Load()),
                                  args=[ast.Name(id=node.id, ctx=ast.Load())], keywords=[]),
                    op=ast.Div(),
                    right=ast.Call(func=ast.Name(id="T", ctx=ast.Load()),
                                   args=[ast.Name(id="clkscale", ctx=ast.Load())], keywords=[]),
                ),
                node,
            )
        return node


def integer_clock(fn_ast: ast.FunctionDef, fast_conv: bool = False, raw_nlog: bool = False):
    """The segment clock of `fn_ast`, as a fixed-point integer; (transformed, info_dict)."""
    tr = _IntegerClock(fast_conv=fast_conv, raw_nlog=raw_nlog)
    out = tr.visit(fn_ast)
    ast.fix_missing_locations(out)
    return out, {
        "uses_clock": bool(tr.clocks),
        "combined_invs": tr.combined_invs,
        "used_fast_ticks": tr.used_fast_ticks,
        "used_u64_to_f32": tr.used_u64_to_f32,
        "clock_read_as_seconds": tr.clock_read_as_seconds,
    }


def _is_inline_mulhi_block(stmts: list[ast.stmt], i: int):
    """Match codegen_kernel's 8-stmt inline 64-bit mulhi(A, B) -> (A_node, B_node, r_name) or None."""
    if i + 7 >= len(stmts):
        return None
    s0, s1, s2, s3, s4, s5, s6, s7 = stmts[i:i + 8]
    if not all(isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
               for s in (s0, s1, s2, s3, s4, s5, s6, s7)):
        return None
    names = [s.targets[0].id for s in (s0, s1, s2, s3, s4, s5, s6)]
    if names != ["zl", "zh", "tl", "th", "ll", "lh", "hl"]:
        return None
    if not (isinstance(s0.value, ast.BinOp) and isinstance(s0.value.op, ast.BitAnd)
            and isinstance(s0.value.right, ast.Name) and s0.value.right.id == "M32"):
        return None
    if not (isinstance(s1.value, ast.BinOp) and isinstance(s1.value.op, ast.RShift)
            and isinstance(s1.value.right, ast.Name) and s1.value.right.id == "S32"):
        return None
    if not (isinstance(s2.value, ast.BinOp) and isinstance(s2.value.op, ast.BitAnd)
            and isinstance(s2.value.right, ast.Name) and s2.value.right.id == "M32"):
        return None
    if not (isinstance(s3.value, ast.BinOp) and isinstance(s3.value.op, ast.RShift)
            and isinstance(s3.value.right, ast.Name) and s3.value.right.id == "S32"):
        return None
    if ast.dump(s0.value.left) != ast.dump(s1.value.left) or ast.dump(s2.value.left) != ast.dump(s3.value.left):
        return None
    return (s0.value.left, s2.value.left, s7.targets[0].id)


def _rewrite_mulhi_stmts(stmts: list[ast.stmt]) -> list[ast.stmt]:
    out = []
    i = 0
    while i < len(stmts):
        m = _is_inline_mulhi_block(stmts, i)
        if m is not None:
            a_node, b_node, r_name = m
            call = ast.Call(func=ast.Name(id="mulhi", ctx=ast.Load()), args=[a_node, b_node], keywords=[])
            out.append(ast.copy_location(
                ast.Assign(targets=[ast.Name(id=r_name, ctx=ast.Store())], value=call), stmts[i + 7]))
            i += 8
            continue
        st = stmts[i]
        if isinstance(st, (ast.While, ast.For, ast.If)):
            st.body = _rewrite_mulhi_stmts(st.body)
            if getattr(st, "orelse", None):
                st.orelse = _rewrite_mulhi_stmts(st.orelse)
        out.append(st)
        i += 1
    return out


def _find_u32_accum_vars(fn_ast: ast.FunctionDef) -> set[str]:
    """Find integer accumulator vars like codegen_kernel's `j`."""
    assigns: dict[str, list[ast.AST]] = {}
    augassigns: dict[str, list[ast.AST]] = {}
    for node in ast.walk(fn_ast):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    assigns.setdefault(t.id, []).append(node.value)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            augassigns.setdefault(node.target.id, []).append(node)
    candidates = set()
    for nm, vals in assigns.items():
        if len(vals) == 1 and isinstance(vals[0], ast.Constant) and vals[0].value == 0:
            augs = augassigns.get(nm, [])
            if augs and all(
                isinstance(a.op, ast.Add) and isinstance(a.value, ast.Call)
                and isinstance(a.value.func, ast.Name) and a.value.func.id == "int"
                and len(a.value.args) == 1 and isinstance(a.value.args[0], ast.Compare)
                for a in augs
            ):
                candidates.add(nm)
    if not candidates:
        return set()
    bad = set()
    parent_map = {}
    for parent in ast.walk(fn_ast):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent
    for node in ast.walk(fn_ast):
        if isinstance(node, ast.Name) and node.id in candidates and isinstance(node.ctx, ast.Load):
            p = parent_map.get(node)
            if isinstance(p, ast.Compare) and len(p.comparators) == 1 and isinstance(p.comparators[0], ast.Constant):
                continue
            bad.add(node.id)
    return candidates - bad


def agx_rewrite_ast(fn_ast: ast.FunctionDef) -> tuple[ast.FunctionDef, set[str]]:
    """Apply AGX-specific AST rewrites (inline mulhi -> native mulhi, 32-bit reaction-index accum)."""
    fn_ast.body = _rewrite_mulhi_stmts(fn_ast.body)
    u32_vars = _find_u32_accum_vars(fn_ast)
    ast.fix_missing_locations(fn_ast)
    return fn_ast, u32_vars


# -------------------------------------------------------------------------------
# Helper: get source text of a Python function
# ---------------------------------------------------------------------------

def _get_source(fn) -> str:
    """Return dedented source of fn, including functions compiled via exec."""
    src = getattr(fn, "__ezg_src__", None)
    if src:
        return textwrap.dedent(src)
    try:
        src = inspect.getsource(fn)
        return textwrap.dedent(src)
    except (OSError, TypeError):
        pass
    # Dynamically exec'd modules (e.g. thinning.module) store their patched source in _SOURCE
    mod_src = getattr(fn, "__globals__", None)
    if isinstance(mod_src, dict) and isinstance(mod_src.get("_SOURCE"), str):
        module_src = mod_src["_SOURCE"]
        tree = ast.parse(module_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == fn.__name__:
                lines = module_src.splitlines(keepends=True)
                snippet = "".join(lines[node.lineno - 1: node.end_lineno])
                return textwrap.dedent(snippet)
    # Last resort: parse the module file and find the FunctionDef by name
    try:
        filepath = inspect.getfile(fn)
        with open(filepath) as fh:
            module_src = fh.read()
        tree = ast.parse(module_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == fn.__name__:
                # Extract exact source lines
                lines = module_src.splitlines(keepends=True)
                snippet = "".join(lines[node.lineno - 1: node.end_lineno])
                return textwrap.dedent(snippet)
    except Exception:
        pass
    raise ValueError(f"Cannot retrieve source for {fn!r}")


def _returns_value(fn_def) -> bool:
    """Whether a function returns a value anywhere. One that never does is emitted `void`: typed `long` it would fall
    off its end, which is undefined behaviour in C++ (clang made such a HIP kernel unreachable)."""
    return any(isinstance(nd, ast.Return) and nd.value is not None for nd in ast.walk(fn_def))


def function_ast(fn) -> ast.FunctionDef:
    """The ast.FunctionDef of a kernel function (module-level, nested, or exec-compiled)."""
    src = _get_source(fn)
    for node in ast.walk(ast.parse(textwrap.dedent(src))):
        if isinstance(node, ast.FunctionDef) and node.name == fn.__name__:
            return node
    raise ValueError(f"no FunctionDef named {fn.__name__!r} in its source")


# ---------------------------------------------------------------------------
# Transpiler
# ---------------------------------------------------------------------------

class Transpiler:
    """Translates a Python function (in the numba-compatible subset) to MSL.

    Parameters
    ----------
    module_globals : dict
        The ``globals()`` of the module containing the kernel functions.
    closure_vars : dict
        Closure-variable bindings captured by ``build*/make_walker`` at
        transpile time (e.g. HASFN, INVS, K0..Kn, popc/mulhi/mix DevFns).
    """

    def __init__(self, module_globals: dict, closure_vars: dict,
                 native: dict[str, str] | None = None, float_type: str = F64,
                 agx_opts: frozenset[str] | None = None,
                 soft_f64: bool = False,
                 soft_f64_int64: bool = True):
        self._gbl     = module_globals
        self._clo     = closure_vars
        self._devfns:  dict[str, tuple]  = {}   # name -> (ast_fn, param_types, ret_type)
        self._structs: dict[tuple, str]  = {}   # field-type-tuple -> struct_name
        self._struct_by_name: dict[str, tuple] = {}  # struct_name -> field-type-tuple
        self._struct_defs: list[str]     = []
        self._emitted_fns: list[str]     = []
        self._fn_ret:  dict[str, str]    = {}   # fn_name -> return MSL type
        self._soft_f64_dmath: set[str]   = set()
        # Names that map straight onto an MSL builtin: {"mulhi": ("mulhi", U64)}
        self._native: dict[str, tuple] = dict(native or {})
        # Parameters known to be device pointers: name -> element MSL type
        self._arrays: dict[str, str]  = {}
        # Optional subset of `_arrays` that are read-only (`const device T*`)
        self._readonly_arrays: set[str] = set()
        self._cur_readonly_arrays: set[str] = set()
        # Optional subset of 2-D `_arrays` whose single-index subscript `A[r]` yields a 1-D row pointer
        self._2d_sliceable_arrays: set[str] = set()
        # Read-only device pointers (tables): emitted as `constant T*` or `const device T*`
        self._const_ptrs: set[str]    = set()
        self._const_qual: str         = "constant"
        # what an untyped float becomes (MSL has no double precision: "float" there, or F64 when soft_f64=True)
        self._soft_f64: bool  = bool(soft_f64)
        self._soft_f64_int64: bool = bool(soft_f64 and soft_f64_int64)
        self._float_type: str = F64 if self._soft_f64 else float_type
        self._tmp_id: int     = 0
        self._cur_ret_t: str | None = None
        if self._soft_f64 or self._float_type == F64:
            self._struct_by_name["Ret_f64_frexp"] = (F64, I64)
        # module-level 1-D numpy arrays read by the kernels (e.g. the integer clock's tables): emitted once as
        # program-scope `constant` arrays.  name -> (msl element type, values)
        self._const_arrays: dict[str, tuple] = {}
        # Apple AGX arithmetic optimization flags & lazily emitted helper definitions
        self._agx_opts: frozenset[str] = frozenset() if agx_opts is None else agx_opts
        self._agx_helpers: dict[str, str] = {}
        self._u32_vars: set[str] = set()
        # Pointer hoisting & 32-bit indexing
        self._hoisted_by_fn: dict[str, set[str]] = {}
        self._fn_params: dict[str, list[str]] = {}
        self._cur_hoisted: set[str] = set()
        self._small_2d_tables: set[str] = set()
        self._index32: bool = False
        self._infer_defer_devfn: bool = False
        # Compile-time specialized fixed scalars: name -> (msl_t, py_val, lit_str)
        self._fixed_scalars: dict[str, tuple[str, object, str]] = {}
        self._cur_fixed_scalars: dict[str, tuple[str, object, str]] = {}
        self._fn_drop_args: dict[str, set[int]] = {}
        self._cur_const_ptrs: set[str] = set()
        # Optional private-register or threadgroup-SRAM promotion for tiny hoisted arrays (e.g. B[nown])
        self._reg_arrs: dict[str, tuple[str, int]] = {}
        self._tg_arrs: dict[str, str] = {}
        self._cur_reg_arr: tuple[str, int] | None = None
        self._cur_tg_arr: str | None = None

    def _msl_type(self, t: str) -> str:
        t = self._resolve_t(t)
        if self._soft_f64 and t == F64:
            return "f64_t"
        return t

    def _cast_expr(self, expr: str, from_t: str, to_t: str) -> str:
        """Cast `expr` from `from_t` to `to_t`, supporting soft-FP64 conversions when enabled."""
        if not self._soft_f64:
            return _maybe_cast(expr, from_t, to_t)
        if to_t in _WEAK or to_t == UNKNOWN:
            return expr
        if from_t == to_t:
            return expr
        if to_t == F64:
            if from_t == FLOATLIT:
                return expr
            if from_t == F32:
                return f"f64_from_f32({expr})"
            if from_t == U64:
                return f"f64_from_u64({expr})"
            if from_t in (I64, INTLIT, BOOL, I32, I16, I8):
                return f"f64_from_i64((long)({expr}))"
            if from_t in (U32, U16, U8):
                return f"f64_from_u64((ulong)({expr}))"
            return expr
        if from_t == F64:
            if to_t == I64:
                return f"f64_to_i64({expr})"
            if to_t == U64:
                return f"f64_to_u64({expr})"
            if to_t == I32:
                return f"((int)f64_to_i64({expr}))"
            if to_t == U32:
                return f"((uint)f64_to_u64({expr}))"
            if to_t == F32:
                return f"f64_to_f32({expr})"
            return expr
        return _maybe_cast(expr, from_t, to_t)

    def _join_t(self, a: str, b: str) -> str:
        t = _join(a, b)
        if not self._soft_f64 and self._float_type == F32 and t == F64:
            return F32
        return t

    def _resolve_t(self, t: str) -> str:
        if self._soft_f64_int64 and t == INTLIT:
            return I64
        r = _resolve_weak(t)
        if not self._soft_f64 and self._float_type == F32 and r == F64:
            return F32
        return r

    def agx_helper_defs(self) -> list[str]:
        """Program-scope AGX arithmetic helpers requested during transpilation."""
        out = list(self._agx_helpers.values())
        if self._soft_f64_dmath:
            out.append(soft_f64_dmath_msl(self._soft_f64_dmath))
        return out

    def ensure_agx_nlog_helpers(self) -> None:
        """Emit bit-exact AGX-native _nlog_rawE (0 / 2^24 mismatches vs CPU _nlog_int)."""
        if "_nlog_rawE" in self._agx_helpers:
            return
        self._agx_helpers["_nlog_rawE"] = agx_nlog_msl_helpers()
        self._native.setdefault("_nlog_rawE", ("_nlog_rawE", F32))

    def ensure_agx_clock_helpers(self, u64_to_f32: bool = True, fast_ticks: bool = True) -> None:
        """Emit bit-exact AGX-native clock helpers (0 mismatches over 2^31 f32 / 10M u64)."""
        if u64_to_f32 and "_u64_to_f32_lt62" not in self._agx_helpers:
            self._agx_helpers["_u64_to_f32_lt62"] = agx_clock_msl_helpers(u64_to_f32=True, fast_ticks=False)
            self._native.setdefault("_u64_to_f32_lt62", ("_u64_to_f32_lt62", F32))
        if fast_ticks and "_f32_clock_ticks" not in self._agx_helpers:
            self._agx_helpers["_f32_clock_ticks"] = agx_clock_msl_helpers(u64_to_f32=False, fast_ticks=True)
            self._native.setdefault("_f32_clock_ticks", ("_f32_clock_ticks", I64))

    def ensure_soft_f64_clock_helpers(self) -> None:
        """Emit exact IEEE-754 software float64 clock helpers (f64_from_f32/f64_add/f64_gt/...)."""
        if "_soft_f64" in self._agx_helpers or "_soft_f64_clock" in self._agx_helpers:
            return
        from .nf import _f64_msl
        self._agx_helpers["_soft_f64_clock"] = _f64_msl.F64_CLOCK_MSL

    def ensure_soft_f64_helpers(self) -> None:
        """Emit exact IEEE-754 software float64 helpers (f64_add/mul/div/sqrt/...) for OOB functional rates."""
        if "_soft_f64" in self._agx_helpers:
            return
        from .nf import _f64_msl
        self._agx_helpers.pop("_soft_f64_clock", None)
        self._agx_helpers["_soft_f64"] = _f64_msl.F64_CLOCK_MSL + "\n" + _f64_msl.F64_MATH_MSL

    def _const_array(self, name: str, types: dict) -> str | None:
        """Element type of a module/closure 1-D numpy array `name` (registering it for emission), or None."""
        if name in types or name in self._arrays:
            return None
        for d in (self._clo, self._gbl):
            if name in d:
                v = d[name]
                if isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype.type in _NP_TYPE_TO_MSL:
                    t = _NP_TYPE_TO_MSL[v.dtype.type]
                    self._const_arrays.setdefault(name, (t, v.copy()))
                    return t
                return None
        return None

    def const_array_defs(self) -> list[str]:
        """Program-scope declarations of the constant arrays the emitted code reads."""
        return ["constant %s %s[%d] = {%s};\n" % (t, _msl_ident(n), len(v), ", ".join(_literal_suffix(t, x) for x in v))
                for n, (t, v) in self._const_arrays.items()]

    # ------------------------------------------------------------------
    # Public entry
    # ------------------------------------------------------------------


    # ------------------------------------------------------------------
    # Kernel parameter generation
    # ------------------------------------------------------------------

        

    # ------------------------------------------------------------------
    # Type inference
    # ------------------------------------------------------------------

    def _prune_stmts(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for s in stmts:
            if isinstance(s, ast.If):
                folded = self._static_bool(s.test)
                if folded is not None:
                    out.extend(self._prune_stmts(s.body if folded else s.orelse))
                    continue
                s.body = self._prune_stmts(s.body)
                s.orelse = self._prune_stmts(s.orelse)
                out.append(s)
            elif isinstance(s, (ast.For, ast.While)):
                s.body = self._prune_stmts(s.body)
                s.orelse = self._prune_stmts(s.orelse)
                out.append(s)
            else:
                out.append(s)
        return out

    def _prune_ast(self, fn_ast: ast.FunctionDef) -> ast.FunctionDef:
        """Eliminate compile-time-dead branches using _static_bool before inference/emission."""
        import copy
        fn = copy.deepcopy(fn_ast)
        fn.body = self._prune_stmts(fn.body)
        return fn

    def _infer_fn(
        self, fn_ast: ast.FunctionDef, param_types: dict[str, str]
    ) -> dict[str, str]:
        """Forward-dataflow type inference with fixpoint iteration."""
        types: dict[str, str] = dict(param_types)
        saved_defer = self._infer_defer_devfn
        try:
            changed = True
            for _pass in range(20):
                if not changed:
                    break
                self._infer_defer_devfn = (_pass < 2)
                changed = False
                for stmt in ast.walk(fn_ast):
                    c = self._infer_stmt(stmt, types)
                    if c:
                        changed = True
                if self._infer_defer_devfn and not changed:
                    self._infer_defer_devfn = False
                    for stmt in ast.walk(fn_ast):
                        if self._infer_stmt(stmt, types):
                            changed = True
        finally:
            self._infer_defer_devfn = saved_defer
        return types

    def _range_var_type(self, iter_node: ast.AST, types: dict[str, str]) -> str:
        if (isinstance(iter_node, ast.Call) and isinstance(iter_node.func, ast.Name)
                and iter_node.func.id == "range"):
            vt = I32
            for a in iter_node.args:
                _, at = self._infer_expr(a, types)
                if at in (I64, U64):
                    vt = I64
            return vt
        return I32

    def _infer_stmt(self, node: ast.AST, types: dict[str, str]) -> bool:
        """Infer types from a statement; return True if anything changed."""
        if isinstance(node, ast.Assign):
            changed = False
            if isinstance(node.value, ast.Tuple):
                elt_types = [self._infer_expr(e, types)[1] for e in node.value.elts]
                for tgt in node.targets:
                    if isinstance(tgt, ast.Tuple) and len(tgt.elts) == len(elt_types):
                        for elt, et in zip(tgt.elts, elt_types):
                            if isinstance(elt, ast.Name):
                                old = types.get(elt.id, UNKNOWN)
                                new = self._join_t(old, et)
                                if new != old:
                                    types[elt.id] = new
                                    changed = True
                return changed
            rhs_t = self._infer_expr(node.value, types)[1]
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    old = types.get(tgt.id, UNKNOWN)
                    new = self._join_t(old, rhs_t)
                    if new != old:
                        types[tgt.id] = new
                        changed = True
                elif isinstance(tgt, ast.Tuple):
                    ftypes = self._struct_by_name.get(rhs_t)
                    if ftypes is None:
                        fn_name = _get_call_name(node.value)
                        struct_t = self._fn_ret.get(fn_name or "")
                        if struct_t:
                            ftypes = self._struct_by_name.get(struct_t)
                            if ftypes is None:
                                for stypes, sname in self._structs.items():
                                    if sname == struct_t and len(stypes) == len(tgt.elts):
                                        ftypes = stypes
                                        break
                    if ftypes is not None and len(ftypes) == len(tgt.elts):
                        for elt, ft in zip(tgt.elts, ftypes):
                            if isinstance(elt, ast.Name):
                                old = types.get(elt.id, UNKNOWN)
                                new = self._join_t(old, ft)
                                if new != old:
                                    types[elt.id] = new
                                    changed = True
                                elif elt.id not in types:
                                    types[elt.id] = UNKNOWN
                    else:
                        for elt in tgt.elts:
                            if isinstance(elt, ast.Name) and elt.id not in types:
                                types[elt.id] = UNKNOWN
            return changed
        if isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                lhs_t = types.get(node.target.id, UNKNOWN)
                rhs_t = self._infer_expr(node.value, types)[1]
                new   = self._join_t(lhs_t, rhs_t)
                if new != types.get(node.target.id):
                    types[node.target.id] = new
                    return True
        if isinstance(node, ast.For):
            var = node.target
            if isinstance(var, ast.Name):
                vt = I64 if self._soft_f64_int64 else self._range_var_type(node.iter, types)
                old = types.get(var.id, UNKNOWN)
                new = self._join_t(old, vt)
                if new != old:
                    types[var.id] = new
                    return True
        return False

    def _infer_expr(self, node: ast.AST, types: dict[str, str]) -> tuple[str, str]:
        """Return (msl_expr_placeholder, msl_type) — type only, expr not used here."""
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                return ("", BOOL)
            if isinstance(v, int):
                if not (-(1 << 31) <= v < (1 << 31)):
                    return ("", I64)
                return ("", INTLIT)
            if isinstance(v, float):
                if self._soft_f64:
                    return ("", F64)
                return ("", self._float_type if self._float_type != F64 else FLOATLIT)
            return ("", UNKNOWN)
        if isinstance(node, ast.Name):
            n = node.id
            if n in types:
                return ("", types[n])
            t = self._resolve_name_type(n)
            if t:
                types[n] = t
                return ("", t)
            return ("", UNKNOWN)
        if isinstance(node, ast.BinOp):
            _, lt = self._infer_expr(node.left,  types)
            _, rt = self._infer_expr(node.right, types)
            if isinstance(node.op, (ast.LShift, ast.RShift)):
                return ("", lt)
            return ("", self._join_t(lt, rt))
        if isinstance(node, ast.UnaryOp):
            _, ot = self._infer_expr(node.operand, types)
            return ("", ot)
        if isinstance(node, ast.Compare):
            self._infer_expr(node.left, types)
            for c in node.comparators:
                self._infer_expr(c, types)
            return ("", BOOL)
        if isinstance(node, ast.BoolOp):
            for v in node.values:
                self._infer_expr(v, types)
            return ("", BOOL)
        if isinstance(node, ast.Call):
            t = self._infer_call_type(node, types)
            return ("", t)
        if isinstance(node, ast.Subscript):
            return ("", self._infer_subscript_type(node, types))
        if isinstance(node, ast.Attribute):
            if (isinstance(node.value, ast.Name) and node.value.id in ("math", "np")
                    and node.attr in _MATH_CONSTS):
                return ("", F64 if self._soft_f64 else self._float_type)
            return ("", I64 if self._soft_f64_int64 else I32)
        if isinstance(node, ast.IfExp):
            _, bt = self._infer_expr(node.body,   types)
            _, ot = self._infer_expr(node.orelse, types)
            return ("", self._join_t(bt, ot))
        return ("", UNKNOWN)

    def _resolve_name_type(self, name: str) -> str | None:
        """Type of a module-level / closure constant."""
        if name in _WELL_KNOWN:
            return self._resolve_t(_WELL_KNOWN[name][0])
        for d in (self._clo, self._gbl):
            if name in d:
                v = d[name]
                if self._soft_f64_int64 and isinstance(v, int) and not isinstance(v, bool):
                    return I64
                t = _np_to_msl(v)
                if t:
                    return self._resolve_t(t)
                from ezgillespz._metal import MetalDevFn
                if isinstance(v, MetalDevFn):
                    return None
        return None

    def _is_narrow_i64_arg(self, arg: ast.AST, types: dict[str, str]) -> bool:
        """True if `I64(arg)` is provably lossless in signed 32-bit `int` (popc, uchar, ushort, short, bool)."""
        if self._soft_f64_int64:
            return False
        if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name)
                and arg.func.id in ("popc", "clz64")):
            return True
        _, at = self._infer_expr(arg, types)
        return at in (BOOL, U8, I8, U16, I16)

    def _is_narrow_int_arg(self, arg: ast.AST, types: dict[str, str]) -> bool:
        """True if `int(arg)` is provably lossless in signed 32-bit `int`."""
        if self._soft_f64_int64:
            return False
        if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name)
                and arg.func.id in ("popc", "clz64")):
            return True
        _, at = self._infer_expr(arg, types)
        return at in (BOOL, I32, INTLIT, U8, I8, U16, I16)

    def _infer_call_type(self, node: ast.Call, types: dict[str, str]) -> str:
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in _CAST_NAMES:
            if fn.id == "I64" and node.args and self._is_narrow_i64_arg(node.args[0], types):
                return I32
            mtype = _CAST_NAMES[fn.id]
            for d in (self._clo, self._gbl):
                if fn.id in d:
                    t2 = _np_to_msl(d[fn.id])
                    if t2:
                        mtype = t2
                    break
            return self._resolve_t(mtype)
        if isinstance(fn, ast.Name) and fn.id == "int":
            if node.args and self._is_narrow_int_arg(node.args[0], types):
                return I32
            return I64
        if isinstance(fn, ast.Name) and fn.id == "float":
            return F64 if self._soft_f64 else self._float_type
        if isinstance(fn, ast.Name) and fn.id == "bool":
            return BOOL
        if isinstance(fn, ast.Name) and fn.id in ("min", "max") and len(node.args) == 2:
            _, t0 = self._infer_expr(node.args[0], types)
            _, t1 = self._infer_expr(node.args[1], types)
            return self._join_t(t0, t1)
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            if fn.value.id == "math":
                if fn.attr == "frexp":
                    return "Ret_f64_frexp" if (self._soft_f64 or self._float_type == F64) else UNKNOWN
                if fn.attr == "ldexp":
                    return F64 if self._soft_f64 else self._float_type
                if fn.attr in _MATH_BOOL_FNS:
                    return BOOL
                if fn.attr in _MATH_FNS:
                    if self._soft_f64:
                        return F64
                    _, at = self._infer_expr(node.args[0], types)
                    return self._resolve_t(F32 if at == F32 else F64)
            if fn.value.id == "np":
                _np_map = {"int32": I32, "uint32": U32, "int64": I64, "uint64": U64,
                           "int16": I16, "uint16": U16, "int8": I8, "uint8": U8,
                           "float32": F32, "float64": F64}
                if fn.attr in _np_map:
                    return self._resolve_t(_np_map[fn.attr])
        if isinstance(fn, ast.Name):
            nm = fn.id
            if nm == "range":
                return I64 if self._soft_f64_int64 else I32
            if nm in self._native:
                return self._native[nm][1]
            ret = self._fn_ret.get(nm)
            if ret:
                return ret
            for d in (self._clo, self._gbl):
                if nm in d:
                    v = d[nm]
                    from ezgillespz._metal import MetalDevFn
                    if isinstance(v, MetalDevFn):
                        if self._infer_defer_devfn:
                            for a in node.args:
                                if not (isinstance(a, ast.Name) and a.id in self._arrays):
                                    if self._infer_expr(a, types)[1] == UNKNOWN:
                                        return UNKNOWN
                        self._ensure_devfn(nm, v, node, types)
                        ret = self._fn_ret.get(nm, UNKNOWN)
                        if ret != UNKNOWN:
                            return ret
                        for stypes, sname in self._structs.items():
                            if sname == ret:
                                return ret
            if nm == "bool":
                return BOOL
            if nm in types:
                return types[nm]
        return UNKNOWN

    def _infer_subscript_type(self, node: ast.Subscript, types: dict[str, str]) -> str:
        """Type of A[i] or A[i, j]."""
        if isinstance(node.value, ast.Attribute):
            return I32  # A.shape[k]
        if isinstance(node.value, ast.Name):
            name = node.value.id
            t = types.get(name, UNKNOWN)
            if t not in _WEAK and t != UNKNOWN:
                return t
            ct = self._const_array(name, types)
            if ct:
                return ct
            t = self._resolve_name_type(name)
            if t:
                return t
        return UNKNOWN

    # ------------------------------------------------------------------
    # Emit: full device function (called for closure DevFns)
    # ------------------------------------------------------------------


    def _find_devfn(self, name: str):
        """The MetalDevFn bound to `name` in the closure or module globals, if any."""
        from ezgillespz._metal import MetalDevFn
        for d in (self._clo, self._gbl):
            v = d.get(name)
            if isinstance(v, MetalDevFn):
                return v
        return None

    def _ensure_devfn(self, name: str, devfn, call_node, types: dict):
        """Transpile a device function the first time it is called, under the name it is called by.

        call_node is the ast.Call; its argument types (and, for arguments that are known device
        pointers, their element types) become the parameter types."""
        if name in self._devfns:
            return
        # Names in the device function's body resolve against the kernel's closure and globals first (they carry
        # transpile-time overrides such as HASFN), then against the device function's own module globals: a helper
        # defined in another module (the integer clock's tables in species_kernel, say) reads its own constants.
        fn_globals = getattr(getattr(devfn, "fn", None), "__globals__", None)
        if fn_globals is None:
            return self._ensure_devfn_body(name, devfn, call_node, types)
        import collections
        saved, self._gbl = self._gbl, collections.ChainMap(self._gbl, fn_globals)
        try:
            return self._ensure_devfn_body(name, devfn, call_node, types)
        finally:
            self._gbl = saved

    def _ensure_devfn_body(self, name: str, devfn, call_node, types: dict):
        self._devfns[name] = None  # mark in-progress
        # Fast bit-exact AGX implementation of _nlog_int / _nlog_clz (0 / 2^24 mismatches)
        if ("nlog" in self._agx_opts
                and getattr(devfn.fn, "__name__", "") in ("_nlog_int", "_nlog_clz")):
            self.ensure_agx_nlog_helpers()
            self._fn_ret[name] = F32
            self._emitted_fns.append(
                f"static inline float {name}(ulong k) {{\n"
                f"    return _nlog_rawE(k) * 9.313225746154785e-10f;\n"
                f"}}\n"
            )
            self._devfns[name] = (None, {"k": U64}, {"k": U64})
            return
        src = _get_source(devfn.fn)
        fn_def = None
        for node in ast.walk(ast.parse(textwrap.dedent(src))):
            if isinstance(node, ast.FunctionDef):
                fn_def = node
                break
        if fn_def is None:
            raise ValueError(f"no FunctionDef in the source of device function {name!r}")
        fn_def = self._prune_ast(fn_def)

        # Build param types, const status, readonly status, and fixed scalars from the call site
        param_types: dict[str, str] = {}
        array_params: dict[str, str] = {}
        const_params: set[str] = set()
        readonly_params: set[str] = set()
        fixed_for_fn: dict[str, tuple[str, object, str]] = {}
        assigned = self._assigned_names(fn_def)
        for i, param in enumerate(fn_def.args.args):
            pname = param.arg
            if i >= len(call_node.args):
                param_types[pname] = I64
                continue
            arg = call_node.args[i]
            if isinstance(arg, ast.Name) and arg.id in self._arrays:
                elem_t = self._arrays[arg.id]
                param_types[pname] = elem_t
                array_params[pname] = elem_t
                if arg.id in self._cur_const_ptrs or arg.id in self._const_ptrs:
                    const_params.add(pname)
                elif arg.id in self._cur_readonly_arrays or arg.id in self._readonly_arrays:
                    readonly_params.add(pname)
            elif (isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name)
                  and not isinstance(arg.slice, ast.Tuple)
                  and arg.value.id in self._2d_sliceable_arrays
                  and arg.value.id in self._arrays):
                base_id = arg.value.id
                elem_t = self._arrays[base_id]
                param_types[pname] = elem_t
                array_params[pname] = elem_t
                if base_id in self._cur_const_ptrs or base_id in self._const_ptrs:
                    const_params.add(pname)
                elif base_id in self._cur_readonly_arrays or base_id in self._readonly_arrays:
                    readonly_params.add(pname)
            else:
                if isinstance(arg, ast.Name) and pname not in assigned:
                    fs = self._cur_fixed_scalars.get(arg.id, self._fixed_scalars.get(arg.id))
                    if fs is not None:
                        fixed_for_fn[pname] = fs
                        param_types[pname] = fs[0]
                        continue
                at = self._infer_expr(arg, types)[1]
                if at != UNKNOWN:
                    param_types[pname] = self._resolve_t(at)
        saved_const = self._cur_const_ptrs
        saved_readonly = self._cur_readonly_arrays
        saved_fixed = self._cur_fixed_scalars
        saved_arrays = self._arrays
        saved_soft = self._soft_f64
        saved_soft_i64 = self._soft_f64_int64
        saved_ft = self._float_type
        use_soft_f64 = (not self._soft_f64 and getattr(devfn.fn, "__ezg_soft_f64__", False))
        if use_soft_f64:
            self.ensure_soft_f64_helpers()
            self._struct_by_name.setdefault("Ret_f64_frexp", (F64, I64))
            self._soft_f64 = True
            self._soft_f64_int64 = True
            self._float_type = F64
        self._cur_const_ptrs = const_params
        self._cur_readonly_arrays = readonly_params
        self._cur_fixed_scalars = fixed_for_fn
        self._arrays = dict(self._arrays, **array_params)
        try:
            all_types = self._infer_fn(fn_def, param_types)
            for param in fn_def.args.args:
                pname = param.arg
                if param_types.get(pname, UNKNOWN) == UNKNOWN:
                    t = all_types.get(pname, UNKNOWN)
                    pt = self._resolve_t(t) if t != UNKNOWN else I64
                    param_types[pname] = pt
                    all_types[pname] = pt
            for node in ast.walk(fn_def):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    dep = node.func.id
                    if dep != name and dep not in self._devfns and dep not in self._native:
                        depfn = self._find_devfn(dep)
                        if depfn is not None:
                            self._ensure_devfn(dep, depfn, node, all_types)
            all_types = self._infer_fn(fn_def, param_types)

            ret_types = dict(all_types)
            ret_types.update(param_types)
            ret_t = UNKNOWN
            for node in ast.walk(fn_def):
                if isinstance(node, ast.Return) and node.value is not None:
                    if isinstance(node.value, ast.Tuple):
                        ret_t = self._struct_name_for(name, node.value, ret_types)
                    else:
                        rt = self._resolve_t(self._infer_expr(node.value, ret_types)[1])
                        ret_t = rt if ret_t == UNKNOWN else self._join_t(ret_t, rt)
            if ret_t == UNKNOWN:
                ret_t = I64 if _returns_value(fn_def) else "void"   # falling off a non-void function is UB in C++
            self._fn_ret[name] = ret_t
            emitted = self._emit_static_fn(fn_def, param_types, all_types,
                                           array_params=array_params, name=name, ret_t=ret_t,
                                           const_params=const_params, readonly_params=readonly_params,
                                           fixed_scalars=fixed_for_fn)
            if use_soft_f64 and emitted.startswith("static "):
                emitted = "static __attribute__((noinline)) " + emitted[len("static "):]
            self._emitted_fns.append(emitted)
            self._devfns[name] = (fn_def, param_types, all_types)
        finally:
            self._cur_const_ptrs = saved_const
            self._cur_readonly_arrays = saved_readonly
            self._cur_fixed_scalars = saved_fixed
            self._arrays = saved_arrays
            self._soft_f64 = saved_soft
            self._soft_f64_int64 = saved_soft_i64
            self._float_type = saved_ft

    def _emit_static_fn(
        self, fn_def: ast.FunctionDef, param_types: dict[str, str], all_types: dict[str, str],
        array_params: dict[str, str] | None = None, name: str | None = None,
        ret_t: str | None = None, const_params: set[str] | None = None,
        readonly_params: set[str] | None = None,
        fixed_scalars: dict[str, tuple[str, object, str]] | None = None,
    ) -> str:
        """Emit a static device function."""
        array_params = array_params or {}
        const_params = const_params if const_params is not None else self._const_ptrs
        readonly_params = readonly_params if readonly_params is not None else self._readonly_arrays
        name = name or fn_def.name
        assigned = self._assigned_names(fn_def)
        if fixed_scalars is None:
            fixed_scalars = {
                p.arg: self._fixed_scalars[p.arg]
                for p in fn_def.args.args
                if p.arg in self._fixed_scalars and p.arg not in assigned
            }
        else:
            fixed_scalars = {k: v for k, v in fixed_scalars.items() if k not in assigned}
        drop_idxs = {i for i, p in enumerate(fn_def.args.args) if p.arg in fixed_scalars}
        self._fn_drop_args[name] = drop_idxs

        if ret_t is None:
            ret_types = dict(all_types)
            ret_types.update(param_types)
            ret_t = self._fn_ret.get(name, self._fn_ret.get(fn_def.name, I64 if _returns_value(fn_def) else "void"))
            for node in ast.walk(fn_def):
                if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
                    ret_t = self._struct_name_for(name, node.value, ret_types)
                    break
        saved_hoisted = self._cur_hoisted
        saved_const = self._cur_const_ptrs
        saved_readonly = self._cur_readonly_arrays
        saved_fixed = self._cur_fixed_scalars
        saved_reg = self._cur_reg_arr
        saved_tg = self._cur_tg_arr
        saved_ret = self._cur_ret_t
        self._cur_hoisted = self._hoisted_by_fn.get(name, set())
        self._cur_const_ptrs = const_params
        self._cur_readonly_arrays = readonly_params
        self._cur_fixed_scalars = fixed_scalars
        self._cur_reg_arr = self._reg_arrs.get(name)
        self._cur_tg_arr = self._tg_arrs.get(name)
        self._cur_ret_t = ret_t
        try:
            body = self._emit_fn_body(fn_def, param_types, all_types, array_params=array_params)
            sig_parts = []
            for param in fn_def.args.args:
                pname = param.arg
                if pname in fixed_scalars:
                    continue
                pt = self._msl_type(param_types.get(pname, I64))
                if pname in array_params:
                    if pname == self._cur_tg_arr:
                        sig_parts.append(f"threadgroup {pt}* {pname}")
                        sig_parts.append(f"int {pname}_tg_stride")
                    else:
                        if pname in const_params:
                            qual = self._const_qual
                        elif pname in readonly_params:
                            qual = "const device"
                        else:
                            qual = "device"
                        sig_parts.append(f"{qual} {pt}* {pname}")
                        if pname not in self._cur_hoisted:
                            stride_t = "long" if self._soft_f64_int64 else "int"
                            sig_parts.append(f"{stride_t} {pname}_d1")
                else:
                    sig_parts.append(f"{pt} {_msl_ident(pname)}")
            params_str = ", ".join(sig_parts) if sig_parts else "void"
            ret_msl = ret_t if ret_t in self._struct_by_name else self._msl_type(ret_t)
            return f"static {ret_msl} {name}({params_str}) {{\n{body}}}\n"
        finally:
            self._cur_hoisted = saved_hoisted
            self._cur_const_ptrs = saved_const
            self._cur_readonly_arrays = saved_readonly
            self._cur_fixed_scalars = saved_fixed
            self._cur_reg_arr = saved_reg
            self._cur_tg_arr = saved_tg
            self._cur_ret_t = saved_ret

    def _struct_name_for(
        self, fn_name: str, tup_node: ast.Tuple, all_types: dict[str, str]
    ) -> str:
        types_tuple = tuple(
            self._resolve_t(self._infer_expr(elt, all_types)[1]) for elt in tup_node.elts
        )
        if types_tuple not in self._structs:
            sname = f"Ret_{fn_name}"
            self._structs[types_tuple] = sname
            self._struct_by_name[sname] = types_tuple
            fields = "\n".join(f"    {self._msl_type(t)} f{i};" for i, t in enumerate(types_tuple))
            self._struct_defs.append(f"struct {sname} {{\n{fields}\n}};\n")
            self._fn_ret[fn_name] = sname
        return self._structs[types_tuple]

    # ------------------------------------------------------------------
    # Emit: function body lines → indented string
    # ------------------------------------------------------------------

    @staticmethod
    def _assigned_names(fn_def) -> set:
        """Names assigned anywhere in the function, loops included."""
        names = set()

        def collect(tgt):
            if isinstance(tgt, ast.Name):
                names.add(tgt.id)
            elif isinstance(tgt, ast.Tuple):
                for e in tgt.elts:
                    collect(e)

        for node in ast.walk(fn_def):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    collect(t)
            elif isinstance(node, ast.AugAssign):
                collect(node.target)
            elif isinstance(node, ast.For):
                collect(node.target)
        return names

    def _emit_fn_body(
        self, fn_def: ast.FunctionDef, param_types: dict[str, str], all_types: dict[str, str],
        array_params: dict[str, str] | None = None,
    ) -> str:
        types: dict[str, str] = dict(all_types)
        types.update(param_types)
        # Python has function-wide variables where C scopes a loop variable to its loop: hoist every
        # assigned name to the top of the function so the generated code keeps its meaning.  The
        # parameters are already declared by the signature, whoever worked out their types.
        declared: set[str] = {a.arg for a in fn_def.args.args}
        out: list[str] = []
        for nm in sorted(self._assigned_names(fn_def)):
            if nm in declared:
                continue
            t = all_types.get(nm, UNKNOWN)
            if t == UNKNOWN:            # type not known yet: declared where it is first assigned
                continue
            t = U32 if nm in self._u32_vars else self._resolve_t(t)
            types[nm] = t
            declared.add(nm)
            out.append(f"    {self._msl_type(t)} {_msl_ident(nm)};")
        if self._cur_reg_arr is not None:
            aname, width = self._cur_reg_arr
            at = self._msl_type(param_types.get(aname, U64))
            for bi in range(width):
                out.append(f"    {at} _breg_{bi} = {aname}[{bi}];")
        for stmt in fn_def.body:
            self._emit_stmt(stmt, types, out, indent=4, declared=declared)
        return "\n".join(out) + "\n"

    def _emit_stmt(
        self, node: ast.AST, types: dict[str, str], out: list[str], indent: int,
        declared: set[str] | None = None,
    ):
        pad = " " * indent

        if isinstance(node, ast.Pass):
            return

        if isinstance(node, ast.Expr):
            # a docstring is a bare string statement: nothing to emit
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return
            expr, _t = self._emit_expr(node.value, types)
            out.append(f"{pad}{expr};")
            return

        if isinstance(node, ast.Assign):
            # a simultaneous assignment (a swap, say): read the right-hand side into temporaries first
            if isinstance(node.value, ast.Tuple) and isinstance(node.targets[0], ast.Tuple):
                tgt = node.targets[0]
                self._tmp_id += 1
                tid = self._tmp_id
                tmp_types = []
                for i, elt in enumerate(node.value.elts):
                    e, t = self._emit_expr(elt, types)
                    ts = self._resolve_t(t)
                    tmp_types.append(ts)
                    out.append("%s%s _swap%d_%d = %s;" % (pad, self._msl_type(ts), tid, i, e))
                for i, nm in enumerate(tgt.elts):
                    if isinstance(nm, ast.Name):
                        t = self._resolve_t(types.get(nm.id, tmp_types[i]))
                        val = self._cast_expr(f"_swap{tid}_{i}", tmp_types[i], t)
                        if declared is not None and nm.id not in declared:
                            declared.add(nm.id)
                            types.setdefault(nm.id, t)
                            out.append("%s%s %s = %s;" % (pad, self._msl_type(t), _msl_ident(nm.id), val))
                        else:
                            out.append("%s%s = %s;" % (pad, _msl_ident(nm.id), val))
                    else:
                        lhs = self._emit_expr(nm, types)[0]
                        out.append("%s%s = _swap%d_%d;" % (pad, lhs, tid, i))
                return
            rhs, rhs_t = self._emit_expr(node.value, types)
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    vname = tgt.id
                    new_t = self._resolve_t(self._join_t(types.get(vname, UNKNOWN), rhs_t))
                    rhs_c = self._cast_expr(rhs, rhs_t, new_t) if self._soft_f64 else rhs
                    if declared is not None and vname not in declared:
                        # First assignment: emit the declaration
                        declared.add(vname)
                        types.setdefault(vname, new_t)
                        out.append(f"{pad}{self._msl_type(new_t)} {_msl_ident(vname)} = {rhs_c};")
                    else:
                        out.append(f"{pad}{_msl_ident(vname)} = {rhs_c};")
                elif isinstance(tgt, ast.Tuple):
                    # Unpack the MSL struct returned by a device function
                    fn_name = _get_call_name(node.value)
                    struct_t = rhs_t if rhs_t in self._struct_by_name else self._fn_ret.get(fn_name or "", "auto")
                    self._tmp_id += 1
                    tmp = f"_ret_tmp_{self._tmp_id}"
                    out.append(f"{pad}{struct_t} {tmp} = {rhs};")
                    ftypes = self._struct_by_name.get(struct_t)
                    for i, elt in enumerate(tgt.elts):
                        if isinstance(elt, ast.Name):
                            ft = ftypes[i] if (ftypes is not None and i < len(ftypes)) else I64
                            if ftypes is None:
                                for stypes, sname in self._structs.items():
                                    if sname == struct_t and i < len(stypes):
                                        ft = stypes[i]
                            ident = _msl_ident(elt.id)
                            if declared is not None and elt.id not in declared:
                                declared.add(elt.id)
                                types.setdefault(elt.id, ft)
                                out.append(f"{pad}{self._msl_type(ft)} {ident} = {tmp}.f{i};")
                            else:
                                dst_t = self._resolve_t(types.get(elt.id, ft))
                                val = self._cast_expr(f"{tmp}.f{i}", ft, dst_t) if self._soft_f64 else f"{tmp}.f{i}"
                                out.append(f"{pad}{ident} = {val};")
                elif isinstance(tgt, ast.Subscript):
                    if (self._cur_reg_arr is not None
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id == self._cur_reg_arr[0]
                            and isinstance(tgt.slice, ast.Tuple) and len(tgt.slice.elts) == 2):
                        aname, width = self._cur_reg_arr
                        j_s, _ = self._emit_expr(tgt.slice.elts[1], types)
                        if width == 1:
                            out.append(f"{pad}_breg_0 = ({rhs});")
                        else:
                            parts = [f"int _bi = (int)({j_s}); ulong _bv = ({rhs});"]
                            for bi in range(width):
                                kw = "if" if bi == 0 else ("else if" if bi < width - 1 else "else")
                                cond = f" (_bi == {bi})" if bi < width - 1 else ""
                                parts.append(f"{kw}{cond} _breg_{bi} = _bv;")
                            out.append(f"{pad}{{ {' '.join(parts)} }}")
                    else:
                        lhs_expr, lhs_t = self._emit_expr(tgt, types)
                        rhs_c = self._cast_expr(rhs, rhs_t, self._resolve_t(lhs_t)) if self._soft_f64 else rhs
                        out.append(f"{pad}{lhs_expr} = {rhs_c};")
            return

        if isinstance(node, ast.AugAssign):
            rhs_t = UNKNOWN
            if (isinstance(node.target, ast.Name) and node.target.id in self._u32_vars
                    and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "int" and len(node.value.args) == 1):
                arg_s, _ = self._emit_expr(node.value.args[0], types)
                rhs, rhs_t = f"((uint)({arg_s}))", U32
            else:
                rhs, rhs_t = self._emit_expr(node.value, types)
            op = _binop_str(node.op)
            if (self._cur_reg_arr is not None
                    and isinstance(node.target, ast.Subscript)
                    and isinstance(node.target.value, ast.Name)
                    and node.target.value.id == self._cur_reg_arr[0]
                    and isinstance(node.target.slice, ast.Tuple) and len(node.target.slice.elts) == 2):
                aname, width = self._cur_reg_arr
                j_s, _ = self._emit_expr(node.target.slice.elts[1], types)
                if width == 1:
                    out.append(f"{pad}_breg_0 = _breg_0 {op} ({rhs});")
                else:
                    parts = [f"int _bi = (int)({j_s}); ulong _bv = ({rhs});"]
                    for bi in range(width):
                        kw = "if" if bi == 0 else ("else if" if bi < width - 1 else "else")
                        cond = f" (_bi == {bi})" if bi < width - 1 else ""
                        parts.append(f"{kw}{cond} _breg_{bi} = _breg_{bi} {op} _bv;")
                    out.append(f"{pad}{{ {' '.join(parts)} }}")
                return
            lhs, lhs_t = self._emit_expr(node.target, types)
            if self._soft_f64 and self._resolve_t(self._join_t(lhs_t, rhs_t)) == F64:
                f64_ops = {ast.Add: "f64_add", ast.Sub: "f64_sub", ast.Mult: "f64_mul", ast.Div: "f64_div"}
                fn_op = f64_ops[type(node.op)]
                lhs_c = self._cast_expr(lhs, lhs_t, F64)
                rhs_c = self._cast_expr(rhs, rhs_t, F64)
                out.append(f"{pad}{lhs} = {fn_op}({lhs_c}, {rhs_c});")
                return
            out.append(f"{pad}{lhs} = {lhs} {op} {rhs};")
            return

        if isinstance(node, ast.Return):
            if self._cur_reg_arr is not None:
                aname, width = self._cur_reg_arr
                for bi in range(width):
                    out.append(f"{pad}{aname}[{bi}] = _breg_{bi};")
            if node.value is None:
                out.append(f"{pad}return;")
            elif isinstance(node.value, ast.Tuple):
                elts = node.value.elts
                field_types = tuple(
                    self._resolve_t(self._infer_expr(e, types)[1]) for e in elts
                )
                struct_t = None
                for k, v in self._structs.items():
                    if k == field_types:
                        struct_t = v
                        break
                if struct_t is None and self._cur_ret_t in self._struct_by_name:
                    struct_t = self._cur_ret_t
                    field_types = self._struct_by_name[struct_t]
                if struct_t is None:
                    struct_t = "Ret_unnamed"
                exprs = []
                for e, ft in zip(elts, field_types):
                    es, et = self._emit_expr(e, types)
                    exprs.append(self._cast_expr(es, et, ft) if self._soft_f64 else es)
                out.append(f"{pad}return ({struct_t}){{{', '.join(exprs)}}};")
            else:
                expr, et = self._emit_expr(node.value, types)
                if self._soft_f64 and self._cur_ret_t and self._cur_ret_t not in self._struct_by_name:
                    expr = self._cast_expr(expr, et, self._resolve_t(self._cur_ret_t))
                out.append(f"{pad}return {expr};")
            return

        if isinstance(node, ast.If):
            self._emit_if(node, types, out, indent, declared)
            return

        if isinstance(node, ast.For):
            self._emit_for(node, types, out, indent, declared)
            return

        if isinstance(node, ast.While):
            self._emit_while(node, types, out, indent, declared)
            return

        if isinstance(node, ast.Break):
            out.append(f"{pad}break;")
            return

        if isinstance(node, ast.Continue):
            out.append(f"{pad}continue;")
            return

        if isinstance(node, ast.FunctionDef):
            # Nested def: should not appear in the body we emit (they are
            # collected separately before build5 calls jit(fn)); skip.
            return

        # Fallback
        out.append(f"{pad}/* UNSUPPORTED: {type(node).__name__} */")

    def _static_bool(self, node) -> bool | None:
        """True/False if the condition is known at transpile time (HASFN and friends), else None."""
        if isinstance(node, ast.Name):
            if node.id in self._clo and isinstance(self._clo[node.id], bool):
                return self._clo[node.id]
            if node.id == "HASFN":
                return bool(self._gbl.get("HASFN", False))
            return None
        if isinstance(node, ast.Constant):
            return bool(node.value) if isinstance(node.value, bool) else None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner = self._static_bool(node.operand)
            return None if inner is None else (not inner)
        if isinstance(node, ast.BoolOp):
            vals = [self._static_bool(v) for v in node.values]
            if isinstance(node.op, ast.And):
                if any(v is False for v in vals):
                    return False
                return True if all(v is True for v in vals) else None
            if any(v is True for v in vals):
                return True
            return False if all(v is False for v in vals) else None
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Gt, ast.Lt)):
            left, right = node.left, node.comparators[0]
            if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
                return (left.value > right.value) if isinstance(node.ops[0], ast.Gt) else \
                       (left.value < right.value)
        return None

    def _emit_if(self, node: ast.If, types: dict, out: list, indent: int, declared=None):
        pad = " " * indent
        # a condition that is constant at transpile time keeps only the branch that runs
        folded = self._static_bool(node.test)
        if folded is not None:
            for s in (node.body if folded else node.orelse):
                self._emit_stmt(s, types, out, indent, declared)
            return
        cond, _ = self._emit_expr(node.test, types)
        out.append(f"{pad}if ({cond}) {{")
        for s in node.body:
            self._emit_stmt(s, types, out, indent + 4, declared)
        if node.orelse:
            out.append(f"{pad}}} else {{")
            for s in node.orelse:
                self._emit_stmt(s, types, out, indent + 4, declared)
        out.append(f"{pad}}}")

    def _emit_for(self, node: ast.For, types: dict, out: list, indent: int, declared=None):
        pad = " " * indent
        if not isinstance(node.iter, ast.Call):
            out.append(f"{pad}/* for-in not range: unsupported */")
            return
        if not isinstance(node.iter.func, ast.Name) or node.iter.func.id != "range":
            out.append(f"{pad}/* for-in non-range: unsupported */")
            return
        args = node.iter.args
        if len(args) == 1:
            start_s, stop_s, step_s = "0", self._emit_expr(args[0], types)[0], "1"
        elif len(args) == 2:
            start_s = self._emit_expr(args[0], types)[0]
            stop_s  = self._emit_expr(args[1], types)[0]
            step_s  = "1"
        else:
            start_s = self._emit_expr(args[0], types)[0]
            stop_s  = self._emit_expr(args[1], types)[0]
            step_s  = self._emit_expr(args[2], types)[0]
        var = node.target.id if isinstance(node.target, ast.Name) else "_i"
        if var not in types:
            types[var] = self._range_var_type(node.iter, types)
        vt = self._resolve_t(types.get(var, I32))
        decl_var = declared is not None and var not in declared
        if decl_var and declared is not None:
            declared.add(var)
        iv = _msl_ident(var)
        out.append(
            f"{pad}for ({vt} {iv} = {start_s}; {iv} < {stop_s}; {iv} += {step_s}) {{"
        )
        for s in node.body:
            self._emit_stmt(s, types, out, indent + 4, declared)
        out.append(f"{pad}}}")

    def _emit_while(self, node: ast.While, types: dict, out: list, indent: int, declared=None):
        pad = " " * indent
        cond_s = "true"
        if not (isinstance(node.test, ast.Constant) and node.test.value is True):
            cond_s, _ = self._emit_expr(node.test, types)
        out.append(f"{pad}while ({cond_s}) {{")
        for s in node.body:
            self._emit_stmt(s, types, out, indent + 4, declared)
        out.append(f"{pad}}}")

    # ------------------------------------------------------------------
    # Emit: expressions
    # ------------------------------------------------------------------

    def _emit_expr(self, node: ast.AST, types: dict[str, str]) -> tuple[str, str]:
        """Return (msl_code, msl_type)."""
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                return ("true" if v else "false", BOOL)
            if isinstance(v, int):
                if not (-(1 << 31) <= v < (1 << 31)):
                    return (f"{v}L", I64)
                return (str(v), INTLIT)
            if isinstance(v, float):
                if self._soft_f64:
                    return (_literal_suffix(F64, v, soft_f64=True), F64)
                if math.isnan(v):
                    return ("NAN", self._float_type)
                if math.isinf(v):
                    return ("INFINITY" if v > 0 else "(-INFINITY)", self._float_type)
                s = repr(v)
                if "." not in s and "e" not in s:
                    s += ".0"
                if self._float_type == F32:
                    s += "f"
                    return (s, F32)
                return (s, FLOATLIT)
            if isinstance(v, str):
                return (f'"{v}"', UNKNOWN)
            return (str(v), UNKNOWN)

        if isinstance(node, ast.Name):
            return self._emit_name(node, types)

        if isinstance(node, ast.Attribute):
            return self._emit_attr(node, types)

        if isinstance(node, ast.BinOp):
            return self._emit_binop(node, types)

        if isinstance(node, ast.UnaryOp):
            op_s = {ast.USub: "-", ast.UAdd: "+", ast.Invert: "~", ast.Not: "!"}[type(node.op)]
            sub, sub_t = self._emit_expr(node.operand, types)
            if self._soft_f64 and sub_t == F64:
                if isinstance(node.op, ast.USub):
                    return (f"f64_neg({sub})", F64)
                if isinstance(node.op, ast.UAdd):
                    return (sub, F64)
            return (f"{op_s}({sub})", sub_t)

        if isinstance(node, ast.Compare):
            return self._emit_compare(node, types)

        if isinstance(node, ast.BoolOp):
            op_s = "&&" if isinstance(node.op, ast.And) else "||"
            parts = [f"({self._emit_expr(v, types)[0]})" for v in node.values]
            return ("(" + op_s.join(parts) + ")", BOOL)

        if isinstance(node, ast.Call):
            return self._emit_call(node, types)

        if isinstance(node, ast.Subscript):
            return self._emit_subscript(node, types)

        if isinstance(node, ast.IfExp):
            cond, _ = self._emit_expr(node.test, types)
            body, bt = self._emit_expr(node.body, types)
            orelse, ot = self._emit_expr(node.orelse, types)
            rt = self._join_t(bt, ot)
            if self._soft_f64:
                rts = self._resolve_t(rt)
                body = self._cast_expr(body, bt, rts)
                orelse = self._cast_expr(orelse, ot, rts)
                return (f"(({cond}) ? {body} : {orelse})", rts)
            return (f"(({cond}) ? {body} : {orelse})", rt)

        if isinstance(node, ast.Tuple):
            parts = [self._emit_expr(e, types)[0] for e in node.elts]
            return ("{" + ", ".join(parts) + "}", UNKNOWN)

        return (f"/* EXPR:{type(node).__name__} */0", UNKNOWN)

    def _emit_name(self, node: ast.Name, types: dict) -> tuple[str, str]:
        n = node.id
        # Compile-time specialized fixed scalar
        fs = self._cur_fixed_scalars.get(n)
        if fs is not None:
            return (fs[2], fs[0])
        # Well-known constants always emit as literals (highest priority)
        if n in _WELL_KNOWN:
            msl_t, val = _WELL_KNOWN[n]
            for d in (self._clo, self._gbl):
                if n in d:
                    val = d[n]
                    break
            msl_t_resolved = self._resolve_t(msl_t)
            return (_literal_suffix(msl_t_resolved, val, soft_f64=self._soft_f64), msl_t_resolved)
        # Closure / module constant (numeric scalar)
        for d in (self._clo, self._gbl):
            if n in d:
                v = d[n]
                if isinstance(v, type):
                    break
                if self._soft_f64_int64 and isinstance(v, int) and not isinstance(v, bool):
                    return (_literal_suffix(I64, v, soft_f64=True), I64)
                t = _np_to_msl(v)
                if t:
                    t = self._resolve_t(t)
                    return (_literal_suffix(t, v, soft_f64=self._soft_f64), t)
        # Local variable / parameter
        if n in types:
            t = self._resolve_t(types[n])
            return (_msl_ident(n), t)
        return (_msl_ident(n), types.get(n, UNKNOWN))

    def _emit_attr(self, node: ast.Attribute, types: dict) -> tuple[str, str]:
        if isinstance(node.value, ast.Name):
            if node.attr == "shape":
                return ("/* A.shape */0", I64 if self._soft_f64_int64 else I32)
            if node.value.id in ("math", "np") and node.attr in _MATH_CONSTS:
                rt = F64 if self._soft_f64 else self._float_type
                return (_literal_suffix(rt, _MATH_CONSTS[node.attr], soft_f64=self._soft_f64), rt)
        raise NotImplementedError(f"unsupported Metal attribute access: {ast.unparse(node)}")

    def _emit_binop(self, node: ast.BinOp, types: dict) -> tuple[str, str]:
        lhs, lt = self._emit_expr(node.left, types)
        rhs, rt = self._emit_expr(node.right, types)
        res_t   = self._join_t(lt, rt)
        res_t_s = self._resolve_t(res_t)
        if isinstance(node.op, ast.Pow):
            if self._soft_f64:
                lhs = self._cast_expr(lhs, lt, F64)
                rhs = self._cast_expr(rhs, rt, F64)
                self._soft_f64_dmath.add("dpow")
                return (f"dpow({lhs}, {rhs})", F64)
            pt = self._resolve_t(F32 if res_t_s != F64 else F64)
            lhs = self._cast_expr(lhs, lt, pt)
            rhs = self._cast_expr(rhs, rt, pt)
            return (f"pow({lhs}, {rhs})", pt)
        op = _binop_str(node.op)
        if isinstance(node.op, (ast.LShift, ast.RShift)):
            res_t_s = self._resolve_t(lt)
            lhs = self._cast_expr(lhs, lt, res_t_s)
            sh_t = U32 if (not self._soft_f64_int64 and res_t_s in (I32, U32, U16, I16, U8, I8)) else U64
            rhs = self._cast_expr(rhs, rt, sh_t)
            return (f"({lhs} {op} {rhs})", res_t_s)
        if self._soft_f64 and res_t_s == F64:
            lhs = self._cast_expr(lhs, lt, F64)
            rhs = self._cast_expr(rhs, rt, F64)
            f64_ops = {ast.Add: "f64_add", ast.Sub: "f64_sub", ast.Mult: "f64_mul", ast.Div: "f64_div"}
            fn_op = f64_ops.get(type(node.op))
            if fn_op:
                return (f"{fn_op}({lhs}, {rhs})", F64)
        lhs = self._cast_expr(lhs, lt, res_t_s)
        rhs = self._cast_expr(rhs, rt, res_t_s)
        return (f"({lhs} {op} {rhs})", res_t_s)

    def _emit_compare(self, node: ast.Compare, types: dict) -> tuple[str, str]:
        lhs, lt = self._emit_expr(node.left, types)
        terms = []
        f64_cmps = {
            ast.Lt: "f64_lt", ast.LtE: "f64_le", ast.Gt: "f64_gt",
            ast.GtE: "f64_ge", ast.Eq: "f64_eq", ast.NotEq: "f64_ne",
        }
        for op, cmp in zip(node.ops, node.comparators):
            op_s = _cmpop_str(op)
            rhs, rt = self._emit_expr(cmp, types)
            ct = self._join_t(lt, rt)
            cts = self._resolve_t(ct)
            lhs_c = self._cast_expr(lhs, lt, cts)
            rhs_c = self._cast_expr(rhs, rt, cts)
            if self._soft_f64 and cts == F64:
                terms.append(f"{f64_cmps[type(op)]}({lhs_c}, {rhs_c})")
            else:
                terms.append(f"({lhs_c} {op_s} {rhs_c})")
            lhs, lt = rhs, rt
        if len(terms) == 1:
            return (terms[0], BOOL)
        return ("(" + " && ".join(terms) + ")", BOOL)

    def _emit_call(self, node: ast.Call, types: dict) -> tuple[str, str]:
        fn = node.func
        if isinstance(fn, ast.Name):
            nm = fn.id
            if nm in _CAST_NAMES:
                if nm == "I64" and node.args and self._is_narrow_i64_arg(node.args[0], types):
                    arg, _ = self._emit_expr(node.args[0], types)
                    return (f"((int)({arg}))", I32)
                mtype = _CAST_NAMES[nm]
                for d in (self._clo, self._gbl):
                    if nm in d:
                        t2 = _np_to_msl(d[nm])
                        if t2:
                            mtype = t2
                        break
                mtype = self._resolve_t(mtype)
                arg, arg_t = self._emit_expr(node.args[0], types)
                if self._soft_f64 and (mtype == F64 or arg_t == F64):
                    return (self._cast_expr(arg, arg_t, mtype), mtype)
                if mtype == U64 and arg_t == I32 and "u32mul" in self._agx_opts:
                    return (f"((ulong)((uint)({arg})))", U64)
                return (f"({_MSL_CAST[mtype]}({arg}))", mtype)
            if nm == "int":
                arg, arg_t = self._emit_expr(node.args[0], types)
                if self._soft_f64 and arg_t == F64:
                    return (f"f64_to_i64({arg})", I64)
                if node.args and self._is_narrow_int_arg(node.args[0], types):
                    return (f"((int)({arg}))", I32)
                return (f"((long)({arg}))", I64)
            if nm == "float":
                arg, arg_t = self._emit_expr(node.args[0], types)
                if self._soft_f64:
                    return (self._cast_expr(arg, arg_t, F64), F64)
                rt = self._float_type
                return (f"({_MSL_CAST[rt]}({arg}))", rt)
            if nm in ("min", "max") and len(node.args) == 2:
                e0, t0 = self._emit_expr(node.args[0], types)
                e1, t1 = self._emit_expr(node.args[1], types)
                rt = self._resolve_t(self._join_t(t0, t1))
                e0c = self._cast_expr(e0, t0, rt)
                e1c = self._cast_expr(e1, t1, rt)
                if self._soft_f64 and rt == F64:
                    cmp = "f64_lt" if nm == "min" else "f64_gt"
                    return (f"({cmp}({e0c}, {e1c}) ? {e0c} : {e1c})", F64)
                return (f"{nm}({e0c}, {e1c})", rt)
            if nm == "abs" and len(node.args) == 1:
                arg, arg_t = self._emit_expr(node.args[0], types)
                rt = self._resolve_t(arg_t)
                if self._soft_f64 and rt == F64:
                    return (f"f64_fabs({self._cast_expr(arg, arg_t, F64)})", F64)
                if rt in (F32, F64):
                    return (f"fabs({arg})", rt)
                return (f"abs({arg})", rt)
            if nm == "range":
                return ("/* range */0", I64 if self._soft_f64_int64 else I32)
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            if fn.value.id == "math":
                if fn.attr in _MATH_BOOL_FNS:
                    arg, at = self._emit_expr(node.args[0], types)
                    if self._soft_f64:
                        a64 = self._cast_expr(arg, at, F64)
                        if fn.attr == "isnan":
                            return (f"((({a64}) & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL)", BOOL)
                        if fn.attr == "isinf":
                            return (f"((({a64}) & 0x7FFFFFFFFFFFFFFFUL) == 0x7FF0000000000000UL)", BOOL)
                        return (f"((({a64}) & 0x7FF0000000000000UL) != 0x7FF0000000000000UL)", BOOL)
                    af = self._cast_expr(arg, at, self._float_type)
                    return (f"metal::{fn.attr}({af})", BOOL)
                if self._soft_f64:
                    if fn.attr in ("floor", "ceil", "sqrt", "fabs"):
                        arg, at = self._emit_expr(node.args[0], types)
                        return (f"f64_{fn.attr}({self._cast_expr(arg, at, F64)})", F64)
                    if fn.attr == "frexp":
                        arg, at = self._emit_expr(node.args[0], types)
                        return (f"f64_frexp({self._cast_expr(arg, at, F64)})", "Ret_f64_frexp")
                    if fn.attr == "ldexp":
                        a0, t0 = self._emit_expr(node.args[0], types)
                        a1, t1 = self._emit_expr(node.args[1], types)
                        return (f"f64_ldexp({self._cast_expr(a0, t0, F64)}, (int)({a1}))", F64)
                    if fn.attr in _SOFT_F64_DMATH_MAP:
                        dnm = _SOFT_F64_DMATH_MAP[fn.attr]
                        self._soft_f64_dmath.add(dnm)
                        emitted = [self._emit_expr(a, types) for a in node.args]
                        args_f64 = [self._cast_expr(e, at, F64) for e, at in emitted]
                        return (f"{dnm}({', '.join(args_f64)})", F64)
                    if fn.attr in _MATH_FNS:
                        emitted = [self._emit_expr(a, types) for a in node.args]
                        args_f32 = [f"f64_to_f32({self._cast_expr(e, at, F64)})" for e, at in emitted]
                        return (f"f64_from_f32({fn.attr}({', '.join(args_f32)}))", F64)
                if not self._soft_f64 and self._float_type == F64:
                    if fn.attr == "frexp":
                        arg, at = self._emit_expr(node.args[0], types)
                        return (f"f64_frexp({self._cast_expr(arg, at, F64)})", "Ret_f64_frexp")
                    if fn.attr == "ldexp":
                        a0, t0 = self._emit_expr(node.args[0], types)
                        a1, t1 = self._emit_expr(node.args[1], types)
                        return (f"ldexp({self._cast_expr(a0, t0, F64)}, (int)({a1}))", F64)
                if fn.attr in _MATH_FNS:
                    emitted = [self._emit_expr(a, types) for a in node.args]
                    rt = self._resolve_t(F32 if any(at == F32 for _, at in emitted) else F64)
                    args_c = [self._cast_expr(e, at, rt) for e, at in emitted]
                    return (f"{fn.attr}({', '.join(args_c)})", rt)
                raise NotImplementedError(f"unsupported math.{fn.attr}() call in Metal transpiler")
            if fn.value.id == "np":
                _np_map = {"int32": I32, "uint32": U32, "int64": I64, "uint64": U64,
                           "int16": I16, "uint16": U16, "int8": I8, "uint8": U8,
                           "float32": F32, "float64": F64}
                if fn.attr in _np_map:
                    mtype = self._resolve_t(_np_map[fn.attr])
                    arg, at = self._emit_expr(node.args[0], types)
                    if self._soft_f64 and (mtype == F64 or at == F64):
                        return (self._cast_expr(arg, at, mtype), mtype)
                    return (f"({_MSL_CAST[mtype]}({arg}))", mtype)
        if isinstance(fn, ast.Name):
            nm = fn.id
            if nm in self._native:
                builtin, rt = self._native[nm]
                args_exprs = [self._emit_expr(a, types)[0] for a in node.args]
                call = f"{builtin}({', '.join(args_exprs)})"
                return ((call if rt == BOOL else _MSL_CAST.get(rt, "") + "(" + call + ")"), rt)
            # Ensure DevFn is transpiled BEFORE building call args so drop_args is known
            for d in (self._clo, self._gbl):
                if nm in d:
                    v = d[nm]
                    from ezgillespz._metal import MetalDevFn
                    if isinstance(v, MetalDevFn):
                        self._ensure_devfn(nm, v, node, types)
                        break
            drop_idxs = self._fn_drop_args.get(nm, set())
            callee_hoisted = self._hoisted_by_fn.get(nm, set())
            callee_pnames = self._fn_params.get(nm, ())
            expected_pts = None
            if self._soft_f64 and nm in self._devfns and self._devfns[nm] is not None:
                fdef, ptypes, _ = self._devfns[nm]
                if fdef is not None:
                    expected_pts = [ptypes.get(p.arg) for p in fdef.args.args]
            args_exprs = []
            for pos, a in enumerate(node.args):
                if pos in drop_idxs:
                    continue
                is_2d_row_slice = (
                    isinstance(a, ast.Subscript)
                    and isinstance(a.value, ast.Name)
                    and not isinstance(a.slice, ast.Tuple)
                    and a.value.id in self._2d_sliceable_arrays
                    and a.value.id in self._arrays
                )
                if is_2d_row_slice:
                    base_id = a.value.id
                    idx_s, _ = self._emit_expr(a.slice, types)
                    row_ptr = f"({_msl_ident(base_id)} + (ulong)({idx_s}) * (ulong)({_msl_ident(base_id)}_d1))"
                    args_exprs.append(row_ptr)
                    fp = callee_pnames[pos] if pos < len(callee_pnames) else None
                    if not (fp is not None and fp in callee_hoisted):
                        args_exprs.append("1")
                    continue
                e, at = self._emit_expr(a, types)
                is_arr = isinstance(a, ast.Name) and a.id in self._arrays
                if (not is_arr and self._soft_f64 and expected_pts is not None
                        and pos < len(expected_pts) and expected_pts[pos]):
                    e = self._cast_expr(e, at, expected_pts[pos])
                args_exprs.append(e)
                if is_arr:
                    fp = callee_pnames[pos] if pos < len(callee_pnames) else None
                    if not (fp is not None and fp in callee_hoisted):
                        args_exprs.append(f"{a.id}_d1")
            ret = self._fn_ret.get(nm, UNKNOWN)
            return (f"{nm}({', '.join(args_exprs)})", ret)
        raise NotImplementedError(f"unsupported Metal call: {ast.unparse(node)}")

    def _emit_subscript(self, node: ast.Subscript, types: dict) -> tuple[str, str]:
        _SMALL_IDX = (I32, U32, INTLIT, U8, I8, U16, I16)
        if isinstance(node.value, ast.Attribute) and node.value.attr == "shape":
            arr_name = node.value.value.id if isinstance(node.value.value, ast.Name) else "?"
            idx = node.slice
            k = idx.value if isinstance(idx, ast.Constant) else 0
            return (f"{arr_name}_d{k}", I64 if self._soft_f64_int64 else I32)
        if isinstance(node.value, ast.Name) and not isinstance(node.slice, ast.Tuple):
            ct = self._const_array(node.value.id, types)
            if ct:
                idx_s, idx_t = self._emit_expr(node.slice, types)
                if self._index32:
                    return (f"{_msl_ident(node.value.id)}[(uint)({idx_s})]", ct)
                if idx_t in _SMALL_IDX:
                    return (f"{_msl_ident(node.value.id)}[{idx_s}]", ct)
                return (f"{_msl_ident(node.value.id)}[(long)({idx_s})]", ct)
        arr_s, arr_t = self._emit_expr(node.value, types)
        sl = node.slice
        if isinstance(sl, ast.Tuple):
            arr_name = node.value.id if isinstance(node.value, ast.Name) else "?"
            if arr_name in self._cur_hoisted:
                j_s, j_t = self._emit_expr(sl.elts[1], types)
                if self._cur_reg_arr is not None and arr_name == self._cur_reg_arr[0]:
                    width = self._cur_reg_arr[1]
                    if width == 1:
                        return ("_breg_0", arr_t)
                    expr = f"_breg_{width - 1}"
                    for bi in range(width - 2, -1, -1):
                        expr = f"(((int)({j_s}) == {bi}) ? _breg_{bi} : {expr})"
                    return (expr, arr_t)
                if self._cur_tg_arr is not None and arr_name == self._cur_tg_arr:
                    return (f"{arr_s}[(uint)({j_s}) * (uint){arr_name}_tg_stride]", arr_t)
                if j_t in _SMALL_IDX or j_t in (I64, U64):
                    return (f"{arr_s}[{j_s}]", arr_t)
                return (f"{arr_s}[(long)({j_s})]", arr_t)
            i_s, i_t = self._emit_expr(sl.elts[0], types)
            j_s, j_t = self._emit_expr(sl.elts[1], types)
            if self._index32 or (arr_name in self._small_2d_tables
                                 and i_t in _SMALL_IDX and j_t in _SMALL_IDX):
                idx_s = f"(uint)({i_s}) * (uint)({arr_name}_d1) + (uint)({j_s})"
            elif i_t in _SMALL_IDX and j_t in _SMALL_IDX:
                idx_s = f"(ulong)(uint)({i_s}) * (ulong)(uint)({arr_name}_d1) + (ulong)(uint)({j_s})"
            else:
                idx_s = f"(ulong)({i_s}) * (ulong)(uint)({arr_name}_d1) + (ulong)({j_s})"
            return (f"{arr_s}[{idx_s}]", arr_t)
        else:
            idx_s, idx_t = self._emit_expr(sl, types)
            if self._index32:
                return (f"{arr_s}[(uint)({idx_s})]", arr_t)
            if idx_t in _SMALL_IDX or idx_t in (I64, U64):
                return (f"{arr_s}[{idx_s}]", arr_t)
            return (f"{arr_s}[(long)({idx_s})]", arr_t)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# C++/MSL keywords that appear as ordinary variable names in the kernel sources
_RESERVED = {
    "new", "delete", "class", "template", "this", "operator", "case", "default",
    "switch", "namespace", "using", "typedef", "union", "enum", "public", "private",
    "protected", "virtual", "inline", "export", "friend", "mutable", "constexpr",
    "noexcept", "static_assert", "thread_local", "restrict", "register", "goto",
}


def _msl_ident(name: str) -> str:
    """An MSL-safe identifier for a kernel variable name."""
    return ("v_" + name + "_") if name in _RESERVED else name

def _binop_str(op: ast.operator) -> str:
    return {
        ast.Add: "+", ast.Sub: "-", ast.Mult: "*",
        ast.Div: "/", ast.FloorDiv: "/", ast.Mod: "%",
        ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^",
        ast.LShift: "<<", ast.RShift: ">>",
    }[type(op)]


def _cmpop_str(op: ast.cmpop) -> str:
    return {
        ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
        ast.Eq: "==", ast.NotEq: "!=",
    }[type(op)]


def _maybe_cast(expr: str, from_t: str, to_t: str) -> str:
    """Insert an explicit MSL cast if the types differ (non-weak → non-weak)."""
    if from_t in _WEAK or to_t in _WEAK:
        return expr
    if from_t == to_t:
        return expr
    cast = _MSL_CAST.get(to_t)
    if cast:
        return f"{cast}({expr})"
    return expr


def _get_call_name(node: ast.AST) -> str | None:
    """Return the function name if node is a simple name Call."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id
    return None


_SOFT_F64_DMATH_MAP: dict[str, str] = {
    "exp": "dexp", "log": "dlog", "log10": "dlog10", "log2": "dlog2", "pow": "dpow",
    "sin": "dsin", "cos": "dcos", "tan": "dtan",
    "sinh": "dsinh", "cosh": "dcosh", "tanh": "dtanh",
    "asin": "dasin", "acos": "dacos", "atan": "datan",
    "asinh": "dasinh", "acosh": "dacosh", "atanh": "datanh",
}
_SOFT_F64_DMATH_CACHE: dict[frozenset[str], str] = {}


def soft_f64_dmath_msl(names) -> str:
    """Emit transitive pure IEEE-754 Soft-FP64 `dmath` MSL helpers for the requested function names."""
    req = frozenset(names)
    if not req:
        return ""
    cached = _SOFT_F64_DMATH_CACHE.get(req)
    if cached is not None:
        return cached
    from .nf import dmath
    dset = set(dmath.NAMES)
    needed: set[str] = set()
    stack: list[ast.AST] = []
    for nm in req:
        if nm in dset and nm not in needed:
            needed.add(nm)
            stack.append(function_ast(getattr(dmath, nm)))
    while stack:
        cur = stack.pop()
        for nd in ast.walk(cur):
            if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name) and nd.func.id in dset:
                nm = nd.func.id
                if nm not in needed:
                    needed.add(nm)
                    stack.append(function_ast(getattr(dmath, nm)))
    ordered = [nm for nm in dmath.NAMES if nm in needed]
    gbl = dict(vars(dmath))
    gbl["math"] = math
    gbl["np"] = np
    gbl["INF"] = math.inf
    gbl["NAN"] = math.nan
    tp = Transpiler(gbl, {}, native={"_i32": ("int", I32)}, float_type=F64, soft_f64=True)
    for nm in ordered:
        fdef = function_ast(getattr(dmath, nm))
        pt = {a.arg: F64 for a in fdef.args.args}
        at = tp._infer_fn(fdef, pt)
        rt = None
        for nd in ast.walk(fdef):
            if isinstance(nd, ast.Return) and nd.value is not None:
                if isinstance(nd.value, ast.Tuple):
                    rt = tp._struct_name_for(nm, nd.value, at)
                else:
                    t1 = _resolve_weak(tp._infer_expr(nd.value, at)[1])
                    rt = t1 if rt is None else (F64 if F64 in (rt, t1) else t1)
        ret_t = rt or F64
        tp._fn_ret[nm] = ret_t
        tp._devfns[nm] = (fdef, pt, at)
        tp._emitted_fns.append(tp._emit_static_fn(fdef, pt, at, array_params={}, name=nm, ret_t=ret_t))
    msl = "".join(tp._struct_defs) + "".join(tp._emitted_fns)
    _SOFT_F64_DMATH_CACHE[req] = msl
    return msl

