"""Apple Metal backend for the network-free engine (ezgillespz.nf).

Hand-tuned Apple Silicon AGX Metal Shading Language (MSL) generator for both 1-lane
(`rule_kernel.py` semantics) and G-lane cooperative simdgroup (`coop_rule_kernel.py`
semantics, G in {2, 4, 8, 16, 32}) resumable network-free kernels:
  - Metal 3 GPU virtual-address table pointers (`constant NFTablePtrs& T` + bulk
    `useResources`) for all dynamically growing model tables (40 slots, including
    deduplicated affected-rules CSR `dr_ptr`/`dr_rule`).
  - Bit-exact Apple AGX math: 32-bit `metal::clz` ALU `_nlog_rawE`, `_u35_to_f32`,
    `_u64_to_f32_lt62`, exact fused power-of-two `invs_eff`, and 0-ULP branchless
    positive clock adder `f64_add_pos_f32` + 1-instruction `t > ti` compare.
  - Zero-cost `[[function_constant]]` specialization (`do_count`, `has_budget`,
    `has_shift`, `fused_invs`, register block sums `FC_REG_NB`).
  - Hoisted per-walker base pointers, 32-bit `uint` indexing, pointer-stepping
    species scan with 32-bit `M[pat] <= 2^32 - 1` fast path, hardware `ctz` +
    single-pass `_movebit` for bitmaps, and parallel lockstep `dr_rule` updates
    in cooperative G-lane kernels with only 2 device barriers per event.
  - Exact IEEE-754 Soft-FP64 (`_f64_msl.py`) + transpiled `dmath`/`fnrate` when
    the model has actual functional rate laws (`len(fn_laws.laws) > 0`).
"""

from __future__ import annotations

import ast
import math
import struct
import textwrap

import numpy as np

from .. import _metal
from .. import species_kernel as _sk
from .._py2msl import (
    BOOL, F32, F64, I32, I64, U32, U64,
    Transpiler, _resolve_weak, function_ast,
)
from . import _f64_msl, dmath
from . import rule_kernel as rk

# ---------------------------------------------------------------------------
# Table & scalar layouts shared between Python host and MSL structs
# ---------------------------------------------------------------------------

# Packed AoS NumPy dtypes matching MSL `RuleMeta` (32 B) and `HashEntry` (16 B) byte-for-byte.
RULE_META_DTYPE = np.dtype(
    [("p1", "<i4"), ("p2", "<i4"), ("half", "<i4"), ("pad", "<i4"), ("K", "<u8"), ("L", "<u8")],
    align=True,
)
HASH_ENTRY_DTYPE = np.dtype(
    [("key", "<u8"), ("e0", "<i4"), ("tot", "<u4")],
    align=True,
)
assert RULE_META_DTYPE.itemsize == 32 and HASH_ENTRY_DTYPE.itemsize == 16

# 26 read-only table pointer slots in `struct NFTablePtrs` (8 bytes each = 208 bytes).
# Packed AoS tables cut random cache misses & useResources bindings by >2x on large NF dictionaries.
_TABLE_FIELDS = [
    ("r_meta",  "RuleMeta"),
    ("mm",      "MM_T"),      # substituted with uchar or ushort
    ("sig_ptr", "int"),
    ("sig_pat", "int"),
    ("sig_m",   "int"),
    ("dg_ptr",  "int"),
    ("dg_rule", "int"),
    ("dg_w",    "int"),
    ("H",       "HashEntry"),
    ("e_cum",   "uint"),
    ("e_rx",    "int"),
    ("rx_ptr",  "int4"),      # (.x=sp, .y=dm_ptr, .z=dd_ptr, .w=dr_ptr)
    ("sisv",    "int2"),      # (.x=si, .y=sv)
    ("dm_pv",   "int2"),      # (.x=dm_pat, .y=dm_val)
    ("dd_rv",   "int2"),      # (.x=dd_rule, .y=dd_val)
    ("dr_rule", "int"),
    # Dense / indexed core tables (16..22)
    ("pc_ptr",  "long"),
    ("pc_c",    "int"),
    ("pc_m",    "int"),
    ("pk_ptr",  "long"),
    ("cs_ptr",  "long"),
    ("cs_k",    "int"),
    ("cs_m",    "int"),
    # Functional rate-law tables (23..26)
    ("r_fn",    "int"),
    ("r_g",     "f64_t"),
    ("o_ptr",   "int"),
    ("o_rule",  "int"),
]

N_TABLE_SLOTS = len(_TABLE_FIELDS)
SLOT_CORE_BASE = 16
SLOT_FN_BASE   = 23

# Fixed 8-byte-aligned scalar struct `struct NFScalars` (184 bytes).
_SCALAR_FIELDS = [
    ("nwalkers", "long",  "q"),
    ("C",        "long",  "q"),
    ("R",        "long",  "q"),
    ("W",        "long",  "q"),
    ("P",        "long",  "q"),
    ("ns",       "long",  "q"),
    ("use_bm",   "long",  "q"),
    ("hmask",    "long",  "q"),
    ("do_count", "long",  "q"),
    ("CH",       "f64_t", "Q"),   # IEEE-754 float64 bits
    ("mm_d1",    "long",  "q"),
    ("SID_d1",   "long",  "q"),
    ("XC_d1",    "long",  "q"),
    ("SLOT_d1",  "long",  "q"),
    ("SLOT_d0",  "long",  "q"),
    ("M_d1",     "long",  "q"),
    ("D_d1",     "long",  "q"),
    ("CUM_d1",   "long",  "q"),
    ("BM_d1",    "long",  "q"),
    ("CNT_d1",   "long",  "q"),
    ("CS_d1",    "long",  "q"),
    ("w_off",       "long",  "q"),
    ("invs",        "float", "f"),
    ("invs_eff",    "float", "f"),   # float32(2^(scale_bits - 30)) when fused
    # Single-slab AoSoA-32 layout offsets (128B-aligned byte offsets within a 32-walker tile)
    ("tile_stride", "uint",  "I"),
    ("off_SID",     "uint",  "I"),
    ("off_XC",      "uint",  "I"),
    ("off_SLOT",    "uint",  "I"),
    ("off_M",       "uint",  "I"),
    ("off_D",       "uint",  "I"),
    ("off_CUM",     "uint",  "I"),
    ("off_BM",      "uint",  "I"),
]

_SCALAR_FMT = "<" + "".join(f for _, _, f in _SCALAR_FIELDS)
SCALAR_NBYTES = struct.calcsize(_SCALAR_FMT)


def _compute_slab_layout(C: int, hc: int, P: int, R: int, nc: int, bm_cols: int, use_u8_slot: bool = False):
    """Compute 128-byte-aligned single-slab AoSoA-32 offsets for a 32-walker simdgroup tile."""
    off = 0
    offs = {}

    def alloc(name: str, count: int, elem_sz: int):
        nonlocal off
        off = (off + 127) & ~127
        offs[name] = off
        off += max(int(count), 1) * 32 * elem_sz

    alloc("SID", C, 4)
    alloc("XC", C, 4)
    alloc("SLOT", hc, 1 if use_u8_slot else 2)
    alloc("M", P, 8)
    alloc("D", R, 8)
    if nc > 0:
        alloc("CUM", nc, 8)
    else:
        offs["CUM"] = 0
    if bm_cols > 0:
        alloc("BM", bm_cols, 8)
    else:
        offs["BM"] = 0
    tile_stride = max((off + 127) & ~127, 128)
    return tile_stride, offs


compute_slab_layout = _compute_slab_layout


def pack_scalars_into(buf: np.ndarray, **kw) -> None:
    """Pack launch scalars directly into the shared-memory `NFScalars` Metal buffer view."""
    ch_bits = struct.unpack("<Q", struct.pack("<d", float(kw.get("CH", 0.0))))[0]
    vals = (
        int(kw.get("nwalkers", 0)),
        int(kw.get("C", 0)),
        int(kw.get("R", 0)),
        int(kw.get("W", 0)),
        int(kw.get("P", 0)),
        int(kw.get("ns", 0)),
        int(kw.get("use_bm", 0)),
        int(kw.get("hmask", 0)),
        int(kw.get("do_count", 0)),
        ch_bits,
        int(kw.get("mm_d1", 1)),
        int(kw.get("SID_d1", 1)),
        int(kw.get("XC_d1", 1)),
        int(kw.get("SLOT_d1", 1)),
        int(kw.get("SLOT_d0", 1)),
        int(kw.get("M_d1", 1)),
        int(kw.get("D_d1", 1)),
        int(kw.get("CUM_d1", 1)),
        int(kw.get("BM_d1", 1)),
        int(kw.get("CNT_d1", 1)),
        int(kw.get("CS_d1", 1)),
        int(kw.get("w_off", 0)),
        float(kw.get("invs", 1.0)),
        float(kw.get("invs_eff", 1.0)),
        int(kw.get("tile_stride", 0)),
        int(kw.get("off_SID", 0)),
        int(kw.get("off_XC", 0)),
        int(kw.get("off_SLOT", 0)),
        int(kw.get("off_M", 0)),
        int(kw.get("off_D", 0)),
        int(kw.get("off_CUM", 0)),
        int(kw.get("off_BM", 0)),
    )
    struct.pack_into(_SCALAR_FMT, buf, 0, *vals)


def _struct_defs_msl(mm_msl: str) -> str:
    t_lines = [f"    const device {mm_msl if t == 'MM_T' else t}* {n};" for n, t in _TABLE_FIELDS]
    s_lines = [f"    {t} {n};" for n, t, _ in _SCALAR_FIELDS]
    return (
        "struct RuleMeta {\n"
        "    int p1;\n"
        "    int p2;\n"
        "    int hf;\n"
        "    int _pad;\n"
        "    ulong K;\n"
        "    ulong L;\n"
        "};\n\n"
        "struct HashEntry {\n"
        "    ulong key;\n"
        "    int e0;\n"
        "    uint tot;\n"
        "};\n\n"
        "struct NFTablePtrs {\n" + "\n".join(t_lines) + "\n};\n\n"
        "struct NFScalars {\n" + "\n".join(s_lines) + "\n};\n\n"
    )


# ---------------------------------------------------------------------------
# Common AGX bit-exact math & helpers
# ---------------------------------------------------------------------------

_NLOG_C32 = ", ".join(str(int(v)) for v in _sk.NLOG_C)
_NLOG_N32 = ", ".join(str(int(v)) for v in _sk.NLOG_N)
_NLOG_LN2 = int(_sk.NLOG_LN2)
_NLOG_A3  = int(_sk.NLOG_A3)

_AGX_COMMON_MSL = f"""
constant long FC_DO_COUNT      [[function_constant(0)]];
constant long FC_HAS_BUDGET    [[function_constant(1)]];
constant long FC_HAS_SHIFT     [[function_constant(2)]];
constant long FC_FUSED_INVS    [[function_constant(3)]];
constant long FC_REG_NB        [[function_constant(4)]];
constant long FC_SKIP_CUM_INIT [[function_constant(5)]];

constant int _NLOG_C32[64] = {{{_NLOG_C32}}};
constant int _NLOG_N32[64] = {{{_NLOG_N32}}};

constant ulong GAMMA_U  = 0x9E3779B97F4A7C15UL;
constant ulong LIMIT_U  = 0x4000000000000000UL;
constant ulong EMPTY_U  = 0xFFFFFFFFFFFFFFFFUL;
constant ulong BUDGET_U = 0xFFFFFFFFFFFFFFFEUL;
constant long OVERFLOW_F = -1099511627776L;
constant long COUNTFLAG_F = -17592186044416L;   // rule_kernel.COUNTFLAG: m1 m2 >= 2^64 (sweep 1 Dec F6)
constant long BADSEL_F   = -2199023255552L;
constant long OVERCAP_F  = -4398046511104L;
constant uint NONE_SP    = 134217727U;

static inline ulong _mix64(ulong z) {{
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
    return z ^ (z >> 31);
}}

static inline ulong _krate(ulong a, ulong k, uint sh) {{
    if (!FC_HAS_SHIFT || sh == 0U) return a * k;
    ulong lo = a * k;
    ulong hi = mulhi(a, k);
    ulong h = 1UL << (sh - 1U);
    ulong lo2 = lo + h;
    if (lo2 < lo) hi += 1UL;
    ulong out = (hi << (64U - sh)) | (lo2 >> sh);
    if (out == 0UL && a != 0UL) out = 1UL;
    return out;
}}

static inline float _u35_to_f32(ulong x) {{
    uint2 v = as_type<uint2>(x);
    uint shifted = (v.y << 29) | (v.x >> 3) | ((v.x & 7U) != 0U ? 1U : 0U);
    return (v.y == 0U) ? (float)v.x : ((float)shifted * 8.0f);
}}

static inline float _u64_to_f32_lt62(ulong x) {{
    uint2 v = as_type<uint2>(x);
    if (v.y == 0U) return (float)v.x;
    uint lz = clz(v.y);
    uint sh = 32U - lz;
    uint hi32 = (v.y << lz) | (v.x >> sh);
    uint sticky = ((v.x << lz) != 0U) ? 1U : 0U;
    float f = (float)(hi32 | sticky);
    return as_type<float>(as_type<uint>(f) + (sh << 23));
}}

static inline float _nlog_rawE(ulong k) {{
    uint x = ((uint)k << 1) | 1U;
    uint e = 31U - clz(x);
    uint m = x << (30U - e);
    uint j = (m >> 24) & 63U;
    int mp = (int)(((ulong)m * (ulong)(uint)_NLOG_C32[j] + 536870912UL) >> 30);
    int t = mp - 1073741824;
    int q = {_NLOG_A3} + ((2 - t) >> 2);
    q = (-536870912) + (int)(((long)t * (long)q + 536870912L) >> 30);
    q = 1073741824 + (int)(((long)t * (long)q + 536870912L) >> 30);
    int lnm = (int)(((long)t * (long)q + 536870912L) >> 30) + _NLOG_N32[j];
    long E = (((long)(25U - e) * {_NLOG_LN2}L + 512L) >> 10) - (long)lnm;
    if (E < 1L) E = 1L;
    return _u35_to_f32((ulong)E);
}}

static inline float _wait_dt(ulong z1, ulong tot, float invs, float invs_eff) {{
    float rawE = _nlog_rawE(z1 >> 40);
    float ftot = _u64_to_f32_lt62(tot);
    if (FC_FUSED_INVS) {{
        return (rawE / ftot) * invs_eff;
    }}
    return (rawE * 9.313225746154785e-10f) / (ftot * invs);
}}
"""


def _ast_size(node: ast.AST) -> int:
    return sum(1 for _ in ast.walk(node))


def _is_pure_cse_cand(node: ast.AST) -> bool:
    """True if node is a pure, non-trivial arithmetic/math expression safe for bit-exact CSE."""
    if not isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Call)):
        return False
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in ("F", "U", "I64", "T"):
            return False
    return _ast_size(node) >= 3


def _cse_fnval_ast(fnval_ast: ast.FunctionDef) -> ast.FunctionDef:
    """Bit-exact common-subexpression elimination on pure return expressions in `fnval_nofma`.
    Hoists repeated pure IEEE-754 subtrees (e.g. duplicate `math.sqrt(...)` or `(c0 - K - c1)`)
    into local variables `_cseK` in topological order without altering any rounding or order."""
    import copy

    def _cse_expr(expr: ast.expr, counter: list[int]) -> tuple[list[ast.stmt], ast.expr]:
        stmts: list[ast.stmt] = []
        cur = expr
        while True:
            counts: dict[str, list[ast.AST]] = {}
            for nd in ast.walk(cur):
                if _is_pure_cse_cand(nd):
                    k = ast.dump(nd, include_attributes=False)
                    counts.setdefault(k, []).append(nd)
            best_key = None
            best_sz = 0
            best_node = None
            for k, nodes in counts.items():
                if len(nodes) >= 2:
                    sz = _ast_size(nodes[0])
                    if sz > best_sz:
                        best_sz = sz
                        best_key = k
                        best_node = nodes[0]
            if best_key is None:
                break
            var = f"_cse{counter[0]}"
            counter[0] += 1
            sub_copy = copy.deepcopy(best_node)

            class _Repl(ast.NodeTransformer):
                def visit(self, node):
                    if _is_pure_cse_cand(node) and ast.dump(node, include_attributes=False) == best_key:
                        return ast.Name(id=var, ctx=ast.Load())
                    return self.generic_visit(node)

            cur = _Repl().visit(cur)
            sub_stmts, sub_expr = _cse_expr(sub_copy, counter)
            stmts.extend(sub_stmts)
            stmts.append(ast.Assign(targets=[ast.Name(id=var, ctx=ast.Store())], value=sub_expr))
        return stmts, cur

    counter = [0]

    def _proc_body(body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for st in body:
            if isinstance(st, ast.If):
                st.body = _proc_body(st.body)
                st.orelse = _proc_body(st.orelse)
                out.append(st)
            elif isinstance(st, ast.Return) and st.value is not None:
                extra, new_val = _cse_expr(st.value, counter)
                out.extend(extra)
                st.value = new_val
                out.append(st)
            else:
                out.append(st)
        return out

    fnval_ast.body = _proc_body(fnval_ast.body)
    ast.fix_missing_locations(fnval_ast)
    return fnval_ast


def _pow2_const(node: ast.AST):
    """If `node` is a finite nonzero normal IEEE-754 power-of-2 float literal `(±2^k)`, return `(neg, k)`."""
    neg = False
    cur = node
    while isinstance(cur, ast.UnaryOp) and isinstance(cur.op, ast.USub):
        neg = not neg
        cur = cur.operand
    if isinstance(cur, ast.Constant) and isinstance(cur.value, (int, float)) and not isinstance(cur.value, bool):
        val = float(cur.value)
        if not math.isfinite(val) or val == 0.0:
            return None
        bits = struct.unpack("<Q", struct.pack("<d", val))[0]
        if (bits >> 63) != 0:
            neg = not neg
        mant = bits & 0x000FFFFFFFFFFFFF
        exp = (bits >> 52) & 0x7FF
        if mant == 0 and 1 <= exp <= 2046:
            return (neg, exp - 1023)
    return None


def _const_int_lit(node: ast.AST):
    """If `node` is an exact integer float/int constant literal, return `int(val)`, else None."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _const_int_lit(node.operand)
        return (-v) if v is not None else None
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = float(node.value)
        if math.isfinite(val) and val == float(int(val)):
            return int(val)
    return None


def _opt_fnval_ast(fnval_ast: ast.FunctionDef) -> tuple[ast.FunctionDef, set[int]]:
    """Bit-exact IEEE-754 optimizations on `fnval_nofma`:
    1. Common-subexpression elimination (`_cse_fnval_ast`).
    2. Power-of-2 constant multiply/divide (`±2^k`) -> exact `math.ldexp(T(x), _i32(k))` (or `T(x)` for `1.0`).
    3. Compile-time small-integer `dpow(x, N)` (`-8 <= N <= 16`) -> unrolled exact `_dpow_iN(T(x))`.
    """
    fnval_ast = _cse_fnval_ast(fnval_ast)
    used_dpow_n: set[int] = set()

    def _wrap_t(e: ast.expr) -> ast.expr:
        return ast.Call(func=ast.Name(id="T", ctx=ast.Load()), args=[e], keywords=[])

    def _make_ldexp(x: ast.expr, k: int, neg: bool) -> ast.expr:
        tx = _wrap_t(x)
        if k == 0:
            res = tx
        else:
            res = ast.Call(
                func=ast.Attribute(value=ast.Name(id="math", ctx=ast.Load()), attr="ldexp", ctx=ast.Load()),
                args=[tx, ast.Call(func=ast.Name(id="_i32", ctx=ast.Load()), args=[ast.Constant(value=int(k))], keywords=[])],
                keywords=[],
            )
        return ast.UnaryOp(op=ast.USub(), operand=res) if neg else res

    class _Opt(ast.NodeTransformer):
        def visit_BinOp(self, node: ast.BinOp):
            node = self.generic_visit(node)
            if isinstance(node.op, ast.Mult):
                pL = _pow2_const(node.left)
                if pL is not None:
                    return _make_ldexp(node.right, pL[1], pL[0])
                pR = _pow2_const(node.right)
                if pR is not None:
                    return _make_ldexp(node.left, pR[1], pR[0])
            elif isinstance(node.op, ast.Div):
                pR = _pow2_const(node.right)
                if pR is not None and -1022 <= -pR[1] <= 1022:
                    return _make_ldexp(node.left, -pR[1], pR[0])
            return node

        def visit_Call(self, node: ast.Call):
            node = self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "dpow" and len(node.args) == 2:
                iv = _const_int_lit(node.args[1])
                if iv is not None and -8 <= iv <= 16:
                    used_dpow_n.add(iv)
                    nm = f"_dpow_im{-iv}" if iv < 0 else f"_dpow_i{iv}"
                    return ast.Call(func=ast.Name(id=nm, ctx=ast.Load()), args=[_wrap_t(node.args[0])], keywords=[])
            return node

    fnval_ast = _Opt().visit(fnval_ast)
    ast.fix_missing_locations(fnval_ast)
    return fnval_ast, used_dpow_n


def _emit_dpow_int_helper(n: int) -> str:
    """Emit exact IEEE-754 helper matching `dmath.dpow(x, float(n))` bit-for-bit."""
    nm = f"_dpow_im{-n}" if n < 0 else f"_dpow_i{n}"
    if n == 0:
        return f"static inline f64_t {nm}(f64_t x) {{ (void)x; return 0x3FF0000000000000UL; }}\n"
    if n == 1:
        return f"static inline f64_t {nm}(f64_t x) {{ return f64_isnan(x) ? F64_QNAN : x; }}\n"
    m = -n if n < 0 else n
    # Exact binary exponentiation matching dmath.dpow's multiplication order
    lines = [f"static inline f64_t {nm}(f64_t x) {{"]
    lines.append("    if (f64_isnan(x)) return F64_QNAN;")
    lines.append("    f64_t b = x;")
    has_r = False
    k = m
    while k > 0:
        if k & 1:
            if not has_r:
                lines.append("    f64_t r = b;")
                has_r = True
            else:
                lines.append("    r = f64_mul(r, b);")
        k >>= 1
        if k > 0:
            lines.append("    b = f64_mul(b, b);")
    if n < 0:
        lines.append("    return f64_div(0x3FF0000000000000UL, r);")
    else:
        lines.append("    return r;")
    lines.append("}\n")
    return "\n".join(lines)


_FNRATE_MSL = r"""
static inline f64_t fnrate(long q, long tr, ulong a, device long* M, long M_d1, long i, f64_t g, float invs) {
    if (a == 0UL) return 0UL;
    f64_t v = fnval_nofma(q, M, M_d1, i);
    if (!f64_gt(v, 0UL)) return 0UL;
    f64_t invs64 = f64_from_f32(invs);
    uint ei = (uint)(invs64 >> 52);
    bool invs_p2 = ((invs64 & (F64_SIGN | F64_MANT)) == 0UL) && (ei - 1U < 2046U);
    if (tr != 0L) {
        return invs_p2 ? f64_ldexp(v, 1023 - (int)ei) : f64_div(v, invs64);
    }
    f64_t num = (a == 1UL) ? v : f64_mul(f64_from_f32((float)a), v);
    f64_t den = invs_p2 ? f64_ldexp(g, (int)ei - 1023) : f64_mul(g, invs64);
    uint ed = (uint)(den >> 52);
    if (((den & (F64_SIGN | F64_MANT)) == 0UL) && (ed - 1U < 2046U)) {
        return f64_ldexp(num, 1023 - (int)ed);
    }
    return f64_div(num, den);
}
"""


def _needed_dmath_names(fnval_ast: ast.AST) -> list[str]:
    """Transitive closure of `dmath.NAMES` actually referenced by `fnval_ast` (preserves emission order)."""
    dset = set(dmath.NAMES)
    needed: set[str] = set()
    stack: list[ast.AST] = [fnval_ast]
    while stack:
        cur = stack.pop()
        for nd in ast.walk(cur):
            if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name) and nd.func.id in dset:
                nm = nd.func.id
                if nm not in needed:
                    needed.add(nm)
                    stack.append(function_ast(getattr(dmath, nm)))
    return [nm for nm in dmath.NAMES if nm in needed]


def _emit_fn_laws_msl(fn_laws) -> str:
    """Emit needed dmath + optimized model-specific fnval_nofma + fast bit-exact fnrate."""
    if fn_laws is None or not fn_laws.laws:
        return ""
    gbl = {}
    gbl.update(vars(_sk))
    gbl.update(vars(rk))
    gbl.update(vars(dmath))
    gbl["math"] = math
    gbl["np"] = np
    gbl["INF"] = math.inf
    gbl["NAN"] = math.nan
    gbl["FLIM60"] = float(1 << 60)
    gbl["U"] = np.uint64
    gbl["I64"] = np.int64
    gbl["F"] = np.float32
    gbl["T"] = np.float64
    clo = {
        "U": np.uint64, "I64": np.int64, "F": np.float32, "T": np.float64,
        "FLIM60": float(1 << 60), "INF": math.inf, "NAN": math.nan, "UZERO": rk.UZERO,
    }

    mod_ast = ast.parse(fn_laws.source())
    fnval_ast, used_dpow_n = _opt_fnval_ast(mod_ast.body[0])
    native = {"_i32": ("int", I32)}
    dpow_helpers = []
    for nv in sorted(used_dpow_n):
        dpow_helpers.append(_emit_dpow_int_helper(nv))

    tp = Transpiler(gbl, clo, native=native, float_type=F64, soft_f64=True)
    tp._arrays = {"M": I64}
    for nv in sorted(used_dpow_n):
        nm = f"_dpow_im{-nv}" if nv < 0 else f"_dpow_i{nv}"
        tp._fn_ret[nm] = F64

    def emit_fn(name: str, fdef, param_types: dict[str, str], array_params=None, ret_t=None):
        at = tp._infer_fn(fdef, param_types)
        if ret_t is None:
            rt = None
            for nd in ast.walk(fdef):
                if isinstance(nd, ast.Return) and nd.value is not None:
                    if isinstance(nd.value, ast.Tuple):
                        rt = tp._struct_name_for(name, nd.value, at)
                    else:
                        t1 = _resolve_weak(tp._infer_expr(nd.value, at)[1])
                        rt = t1 if rt is None else (F64 if F64 in (rt, t1) else t1)
            ret_t = rt or I64
        tp._fn_ret[name] = ret_t
        tp._devfns[name] = (fdef, param_types, at)
        tp._emitted_fns.append(
            tp._emit_static_fn(fdef, param_types, at, array_params=array_params or {}, name=name, ret_t=ret_t)
        )

    for nm in _needed_dmath_names(fnval_ast):
        fn_obj = getattr(dmath, nm)
        fdef = function_ast(fn_obj)
        pt = {a.arg: F64 for a in fdef.args.args}
        emit_fn(nm, fdef, pt)

    emit_fn("fnval_nofma", fnval_ast, {"q": I64, "M": I64, "i": I64}, array_params={"M": I64}, ret_t=F64)
    return "".join(dpow_helpers) + "".join(tp._struct_defs) + "".join(tp._emitted_fns) + _FNRATE_MSL


# ---------------------------------------------------------------------------
# Buffer signatures for MetalKernel
# ---------------------------------------------------------------------------

def _init_sig(core: int):
    bm_t, bm_f = ("uint", "I") if core else ("ulong", "Q")
    return [
        ("SID", "array", "int", "i"),
        ("XC", "array", "uint", "I"),
        ("SLOT", "array", "ushort", "H"),
        ("M", "array", "long", "q"),
        ("D", "array", "long", "q"),
        ("BM", "array", bm_t, bm_f),
        ("N", "array", "int", "i"),
        ("T", "array", "ulong", "Q"),
        ("SC", "array", "uchar", "B"),
    ]


def _walk_sig(core: int):
    bm_t, bm_f = ("uint", "I") if core else ("ulong", "Q")
    return [
        ("SID", "array", "int", "i"),
        ("XC", "array", "uint", "I"),
        ("SLOT", "array", "ushort", "H"),
        ("M", "array", "long", "q"),
        ("D", "array", "long", "q"),
        ("CUM", "array", "ulong", "Q"),
        ("BM", "array", bm_t, bm_f),
        ("N", "array", "int", "i"),
        ("S", "array", "ulong", "Q"),
        ("EV", "array", "long", "q"),
        ("MX", "array", "ulong", "Q"),
        ("TAU", "array", "ulong", "Q"),
        ("KM", "array", "ulong", "Q"),
        ("MF", "array", "char", "b"),
        ("CNT", "array", "int", "i"),
        ("CS", "array", "ulong", "Q"),
        ("T", "array", "ulong", "Q"),
        ("SC", "array", "uchar", "B"),
    ]


def _slab_init_sig():
    return [
        ("SID", "array", "int", "i"),
        ("XC", "array", "uint", "I"),
        ("SLAB", "array", "uchar", "B"),
        ("N", "array", "int", "i"),
        ("T", "array", "ulong", "Q"),
        ("SC", "array", "uchar", "B"),
    ]


def _slab_walk_sig():
    return [
        ("SLAB", "array", "uchar", "B"),
        ("N", "array", "int", "i"),
        ("S", "array", "ulong", "Q"),
        ("EV", "array", "long", "q"),
        ("MX", "array", "ulong", "Q"),
        ("TAU", "array", "ulong", "Q"),
        ("KM", "array", "ulong", "Q"),
        ("MF", "array", "char", "b"),
        ("CNT", "array", "int", "i"),
        ("T", "array", "ulong", "Q"),
        ("SC", "array", "uchar", "B"),
        ("SID_out", "array", "int", "i"),
        ("XC_out", "array", "uint", "I"),
    ]


def _slab_unpack_sig():
    return [
        ("SLAB", "array", "uchar", "B"),
        ("SID", "array", "int", "i"),
        ("XC", "array", "uint", "I"),
        ("SC", "array", "uchar", "B"),
    ]


def _make_slab_acc(slab_offs: dict[str, int], slot_t: str = "ushort"):
    types = {
        "SID": "int", "XC": "uint", "SLOT": slot_t,
        "M": "long", "D": "long", "CUM": "ulong", "BM": "ulong",
    }
    def ax(nm: str, idx: str) -> str:
        return f"((device {types[nm]}*)(tb + {slab_offs[nm]}U))[((uint)({idx}) << 5) + lane]"
    return ax


def _emit_slab_k_init_msl(tile_stride: int, slab_offs: dict[str, int], slot_t: str = "ushort") -> str:
    ax = _make_slab_acc(slab_offs, slot_t)
    ts_expr = f"{tile_stride}UL"
    sid_off_expr = f"{slab_offs['SID']}U"
    xc_off_expr = f"{slab_offs['XC']}U"
    return f"""
kernel void k_init_slab(
    const device int* SID_in [[buffer(0)]],
    const device uint* XC_in [[buffer(1)]],
    device uchar* SLAB [[buffer(2)]],
    const device int* N [[buffer(3)]],
    constant NFTablePtrs& T [[buffer(4)]],
    constant NFScalars& SC [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{{
    if ((long)gid >= SC.nwalkers) return;
    uint i = gid + (uint)SC.w_off;
    uint C = (uint)SC.C, P = (uint)SC.P, R = (uint)SC.R, W = (uint)SC.W;
    uint hcap = (uint)SC.SLOT_d1;
    uint imask = hcap - 1U;
    uint ishift = 64U - (uint)popcount(imask);
    device uchar* tb = SLAB + (ulong)(i >> 5) * {ts_expr};
    uint lane = i & 31U;
    const device int* sid_in_i = SID_in + (ulong)i * (uint)SC.SID_d1;
    const device uint* xc_in_i = XC_in + (ulong)i * (uint)SC.XC_d1;
    for (uint s = 0U; s < C; ++s) {{
        {ax('SID', 's')} = sid_in_i[s];
        {ax('XC', 's')} = xc_in_i[s];
    }}
    for (uint c = 0U; c < hcap; ++c) {ax('SLOT', 'c')} = 0;
    for (uint p = 0U; p < P; ++p) {ax('M', 'p')} = 0L;
    for (uint r = 0U; r < R; ++r) {ax('D', 'r')} = 0L;
    if (SC.use_bm != 0L) {{
        uint pw = P * W;
        for (uint b = 0U; b < pw; ++b) {ax('BM', 'b')} = 0UL;
    }}
    uint n = (uint)N[i];
    const device int* sig_ptr = T.sig_ptr;
    const device int* sig_pat = T.sig_pat;
    const device int* sig_m   = T.sig_m;
    const device int* dg_ptr  = T.dg_ptr;
    const device int* dg_rule = T.dg_rule;
    const device int* dg_w    = T.dg_w;
    for (uint s = 0U; s < n; ++s) {{
        uint c = (uint)sid_in_i[s];
        uint ih = (uint)(((ulong)c * GAMMA_U) >> ishift);
        while ({ax('SLOT', 'ih')} != 0) ih = (ih + 1U) & imask;
        {ax('SLOT', 'ih')} = ({slot_t})(s + 1U);
        long x = (long)xc_in_i[s];
        int e0 = sig_ptr[c], e1 = sig_ptr[c + 1U];
        for (int e = e0; e < e1; ++e) {{
            uint pt = (uint)sig_pat[e];
            {ax('M', 'pt')} += x * (long)sig_m[e];
            if (SC.use_bm == 1L) {{
                {ax('BM', 'pt * W + (s >> 6)')} |= (1UL << (s & 63U));
            }}
        }}
        int d0 = dg_ptr[c], d1 = dg_ptr[c + 1U];
        for (int e = d0; e < d1; ++e) {{
            {ax('D', 'dg_rule[e]')} += x * (long)dg_w[e];
        }}
    }}
}}

kernel void k_unpack_slab(
    const device uchar* SLAB [[buffer(0)]],
    device int* SID_out [[buffer(1)]],
    device uint* XC_out [[buffer(2)]],
    constant NFScalars& SC [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{{
    if ((long)gid >= SC.nwalkers) return;
    uint i = gid + (uint)SC.w_off;
    uint C = (uint)SC.C;
    const device uchar* tb = SLAB + (ulong)(i >> 5) * {ts_expr};
    uint lane = i & 31U;
    const device int* sid_s = (const device int*)(tb + {sid_off_expr}) + lane;
    const device uint* xc_s = (const device uint*)(tb + {xc_off_expr}) + lane;
    device int* sid_out_i = SID_out + (ulong)i * (uint)SC.SID_d1;
    device uint* xc_out_i = XC_out + (ulong)i * (uint)SC.XC_d1;
    for (uint s = 0U; s < C; ++s) {{
        sid_out_i[s] = sid_s[s << 5];
        xc_out_i[s] = xc_s[s << 5];
    }}
}}
"""


# ---------------------------------------------------------------------------
# Layout-aware hoisted pointer helpers
# ---------------------------------------------------------------------------

def _ptr_decls(tr: tuple[str, ...], names: list[tuple[str, str]]) -> str:
    """Emit hoisted per-walker base pointers & strides (aos: stride 1; soa: stride d1)."""
    lines = []
    for nm, ty in names:
        if nm in tr:
            lines.append(f"    device {ty}* {nm}_i = {nm} + (ulong)i;")
            lines.append(f"    uint {nm}_st = (uint)SC.{nm}_d1;")
        else:
            lines.append(f"    device {ty}* {nm}_i = {nm} + (ulong)i * (uint)SC.{nm}_d1;")
    return "\n".join(lines)


def _acc(tr: tuple[str, ...], nm: str, idx: str) -> str:
    if nm in tr:
        return f"{nm}_i[(uint)({idx}) * {nm}_st]"
    return f"{nm}_i[(uint)({idx})]"


# ---------------------------------------------------------------------------
# Native hand-tuned k_init emitter (all layouts, core=0/1/2)
# ---------------------------------------------------------------------------

def _emit_k_init_msl(layout: str, core: int) -> str:
    tr = rk.LAYOUTS[layout]
    bm_t = "uint" if core else "ulong"
    hcap_expr = "(uint)SC.SLOT_d0" if "SLOT" in tr else "(uint)SC.SLOT_d1"
    ax = lambda nm, idx: _acc(tr, nm, idx)
    ptrs = _ptr_decls(tr, [("SID", "int"), ("XC", "uint"), ("SLOT", "ushort"), ("M", "long"), ("D", "long"), ("BM", bm_t)])
    bm_init = "" if core else f"""
    if (SC.use_bm != 0L) {{
        uint pw = P * W;
        for (uint b = 0U; b < pw; ++b) {ax('BM', 'b')} = 0UL;
    }}"""
    bm_fill = "" if core else f"""
            if (SC.use_bm == 1L) {{
                {ax('BM', 'pt * W + (s >> 6)')} |= (1UL << (s & 63U));
            }}"""
    return f"""
kernel void k_init(
    device int* SID [[buffer(0)]],
    device uint* XC [[buffer(1)]],
    device ushort* SLOT [[buffer(2)]],
    device long* M [[buffer(3)]],
    device long* D [[buffer(4)]],
    device {bm_t}* BM [[buffer(5)]],
    device int* N [[buffer(6)]],
    constant NFTablePtrs& T [[buffer(7)]],
    constant NFScalars& SC [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{{
    uint i = gid;
    if ((long)i >= SC.nwalkers) return;
    uint P = (uint)SC.P, R = (uint)SC.R, W = (uint)SC.W;
    uint hcap = {hcap_expr};
    uint imask = hcap - 1U;
    uint ishift = 64U - (uint)popcount(imask);
{ptrs}
    for (uint c = 0U; c < hcap; ++c) {ax('SLOT', 'c')} = 0;
    for (uint p = 0U; p < P; ++p) {ax('M', 'p')} = 0L;
    for (uint r = 0U; r < R; ++r) {ax('D', 'r')} = 0L;{bm_init}
    uint n = (uint)N[i];
    const device int* sig_ptr = T.sig_ptr;
    const device int* sig_pat = T.sig_pat;
    const device int* sig_m   = T.sig_m;
    const device int* dg_ptr  = T.dg_ptr;
    const device int* dg_rule = T.dg_rule;
    const device int* dg_w    = T.dg_w;
    for (uint s = 0U; s < n; ++s) {{
        uint c = (uint){ax('SID', 's')};
        uint ih = (uint)(((ulong)c * GAMMA_U) >> ishift);
        while ({ax('SLOT', 'ih')} != 0) ih = (ih + 1U) & imask;
        {ax('SLOT', 'ih')} = (ushort)(s + 1U);
        long x = (long){ax('XC', 's')};
        int e0 = sig_ptr[c], e1 = sig_ptr[c + 1U];
        for (int e = e0; e < e1; ++e) {{
            uint pt = (uint)sig_pat[e];
            {ax('M', 'pt')} += x * (long)sig_m[e];{bm_fill}
        }}
        int d0 = dg_ptr[c], d1 = dg_ptr[c + 1U];
        for (int e = d0; e < d1; ++e) {{
            {ax('D', 'dg_rule[e]')} += x * (long)dg_w[e];
        }}
    }}
}}
"""


# ---------------------------------------------------------------------------
# Native hand-tuned 1-lane k_walk emitter
# ---------------------------------------------------------------------------

def _emit_1lane_rate_eval(ax, has_fn_rules: bool, rvar: str, outvar: str = "an") -> str:
    if not has_fn_rules:
        return f"""
        RuleMeta rm = T.r_meta[{rvar}];
        ulong a = (ulong){ax('M', 'rm.p1')};
        if (rm.p2 >= 0) {{
            ulong m2 = (ulong){ax('M', 'rm.p2')};
            ovf |= 2 * (int)(mulhi(a, m2) != 0UL);
            a = a * m2 - (ulong){ax('D', rvar)};
            if ((rm.hf & 1) != 0) a >>= 1;
        }}
        if (a > (rm.L >> 2)) {{
            ovf |= 1;
            a = 0UL;
        }}
        ulong {outvar} = _krate(a, rm.K, (uint)(rm.hf >> 1));"""
    return f"""
        RuleMeta rm = T.r_meta[{rvar}];
        ulong a = (ulong){ax('M', 'rm.p1')};
        ulong {outvar} = 0UL;
        if (a != 0UL) {{
            if (rm.p2 >= 0) {{
                ulong m2 = (ulong){ax('M', 'rm.p2')};
                ovf |= 2 * (int)(mulhi(a, m2) != 0UL);
                a = a * m2 - (ulong){ax('D', rvar)};
                if ((rm.hf & 1) != 0) a >>= 1;
            }}
            if (a > (rm.L >> 2)) {{
                ovf |= 1;
                a = 0UL;
            }}
            int fq = T.r_fn[{rvar}];
            if (fq < 0) {{
                {outvar} = _krate(a, rm.K, (uint)(rm.hf >> 1));
            }} else if (a != 0UL) {{
                f64_t xf = fnrate((long)(fq >> 1), (long)(fq & 1), a, M, (long)SC.M_d1, (long)i, T.r_g[{rvar}], SC.invs);
                if (f64_ge(xf, 0x43B0000000000000UL)) {{
                    ovf |= 1;
                    {outvar} = 0UL;
                }} else {{
                    {outvar} = f64_round_u64_lt60(xf);
                }}
            }}
        }}"""


def _emit_1lane_pick(tr: tuple[str, ...], species: str, core: int, mm_msl: str,
                     sl_var: str, ci_var: str, sp_var: str, x_var: str, pat_var: str,
                     slab_cfg=None) -> str:
    if slab_cfg is not None:
        _ts, slab_offs, slot_t = slab_cfg
        ax = _make_slab_acc(slab_offs, slot_t)
        sid_st = "32U"
        xc_st = "32U"
        xc_off = "SC.off_XC" if slab_offs is None else f"{slab_offs['XC']}U"
        sid_off = "SC.off_SID" if slab_offs is None else f"{slab_offs['SID']}U"
        xc_init = f"(const device uint*)(tb + {xc_off}) + lane"
        sid_init = f"(const device int*)(tb + {sid_off}) + lane"
    else:
        ax = lambda nm, idx: _acc(tr, nm, idx)
        sid_st = "SID_st" if "SID" in tr else "1U"
        xc_st = "XC_st" if "XC" in tr else "1U"
        xc_init = "XC_i"
        sid_init = "SID_i"

    if core == 0 and species == "scan":
        return f"""
            {{
            s += GAMMA_U;
            ulong m_tot = (ulong){ax('M', pat_var)};
            ulong w = mulhi(_mix64(s), m_tot);
            const device {mm_msl}* mm_p = T.mm + (uint){pat_var};
            const device uint* xc_p = {xc_init};
            const device int* sid_p = {sid_init};
            uint _sl = 0U;
            if (m_tot <= 0xFFFFFFFFUL) {{
                uint w32 = (uint)w;
                while (_sl < n) {{
                    uint v = (*xc_p) * (uint)mm_p[(uint)(*sid_p) * mm_d1];
                    if (w32 < v) break;
                    w32 -= v;
                    xc_p += {xc_st};
                    sid_p += {sid_st};
                    _sl += 1U;
                }}
            }} else {{
                while (_sl < n) {{
                    ulong v = (ulong)(*xc_p) * (ulong)mm_p[(uint)(*sid_p) * mm_d1];
                    if (w < v) break;
                    w -= v;
                    xc_p += {xc_st};
                    sid_p += {sid_st};
                    _sl += 1U;
                }}
            }}
            if (_sl >= n) {{ bad = 1; break; }}
            {sl_var} = (int)_sl;
            }}"""

    if core == 0 and species == "bitmap":
        return f"""
            {{
            s += GAMMA_U;
            ulong m_tot = (ulong){ax('M', pat_var)};
            ulong w = mulhi(_mix64(s), m_tot);
            const device {mm_msl}* mm_p = T.mm + (uint){pat_var};
            uint bm_base = (uint){pat_var} * W;
            {sl_var} = -1;
            if (m_tot <= 0xFFFFFFFFUL) {{
                uint w32 = (uint)w;
                for (uint wd = 0U; wd < W && {sl_var} < 0; ++wd) {{
                    ulong bm64 = {ax('BM', 'bm_base + wd')};
                    if (bm64 == 0UL) continue;
                    uint2 bm2 = as_type<uint2>(bm64);
                    uint slb = wd << 6;
                    uint bits = bm2.x;
                    while (bits != 0U) {{
                        uint sl0 = slb + (uint)ctz(bits);
                        uint v = {ax('XC', 'sl0')} * (uint)mm_p[(uint){ax('SID', 'sl0')} * mm_d1];
                        if (w32 < v) {{ {sl_var} = (int)sl0; break; }}
                        w32 -= v;
                        bits &= bits - 1U;
                    }}
                    if ({sl_var} < 0) {{
                        bits = bm2.y;
                        while (bits != 0U) {{
                            uint sl0 = slb + 32U + (uint)ctz(bits);
                            uint v = {ax('XC', 'sl0')} * (uint)mm_p[(uint){ax('SID', 'sl0')} * mm_d1];
                            if (w32 < v) {{ {sl_var} = (int)sl0; break; }}
                            w32 -= v;
                            bits &= bits - 1U;
                        }}
                    }}
                }}
            }} else {{
                for (uint wd = 0U; wd < W && {sl_var} < 0; ++wd) {{
                    ulong bm64 = {ax('BM', 'bm_base + wd')};
                    if (bm64 == 0UL) continue;
                    uint2 bm2 = as_type<uint2>(bm64);
                    uint slb = wd << 6;
                    uint bits = bm2.x;
                    while (bits != 0U) {{
                        uint sl0 = slb + (uint)ctz(bits);
                        ulong v = (ulong){ax('XC', 'sl0')} * (ulong)mm_p[(uint){ax('SID', 'sl0')} * mm_d1];
                        if (w < v) {{ {sl_var} = (int)sl0; break; }}
                        w -= v;
                        bits &= bits - 1U;
                    }}
                    if ({sl_var} < 0) {{
                        bits = bm2.y;
                        while (bits != 0U) {{
                            uint sl0 = slb + 32U + (uint)ctz(bits);
                            ulong v = (ulong){ax('XC', 'sl0')} * (ulong)mm_p[(uint){ax('SID', 'sl0')} * mm_d1];
                            if (w < v) {{ {sl_var} = (int)sl0; break; }}
                            w -= v;
                            bits &= bits - 1U;
                        }}
                    }}
                }}
            }}
            if ({sl_var} < 0) {{ bad = 1; break; }}
            }}"""

    # core == 1 or core == 2
    if core == 1:
        core_scan = f"""
            long e = T.pc_ptr[(uint){pat_var}];
            long e1 = T.pc_ptr[(uint){pat_var} + 1U];
            while (e < e1) {{
                uint cc = (uint)T.pc_c[e];
                ulong v = (ulong){ax('BM', 'cc')} * (ulong)T.pc_m[e];
                if (w < v) {{ {ci_var} = (int)cc; break; }}
                w -= v;
                e += 1L;
            }}"""
    else:
        core_scan = f"""
            long kp = T.pk_ptr[(uint){pat_var}];
            long kq = kp;
            long k1 = T.pk_ptr[(uint){pat_var} + 1U];
            while (kq < k1) {{
                ulong v = {ax('CS', 'kq')};
                if (w < v) break;
                w -= v;
                kq += 1L;
            }}
            if (kq < k1) {{
                long e = T.pc_ptr[(uint){pat_var}] + (kq - kp) * 32L;
                long e1 = T.pc_ptr[(uint){pat_var} + 1U];
                if (e1 > e + 32L) e1 = e + 32L;
                while (e < e1) {{
                    uint cc = (uint)T.pc_c[e];
                    ulong v = (ulong){ax('BM', 'cc')} * (ulong)T.pc_m[e];
                    if (w < v) {{ {ci_var} = (int)cc; break; }}
                    w -= v;
                    e += 1L;
                }}
                if ({ci_var} < 0) {{ bad = 1; break; }}
            }}"""
    return f"""
            {{
            s += GAMMA_U;
            ulong w = mulhi(_mix64(s), (ulong){ax('M', pat_var)});
            {ci_var} = -1;
{core_scan}
            {sl_var} = -1;
            if ({ci_var} < 0) {{
                const device {mm_msl}* mm_p = T.mm + (uint){pat_var};
                const device uint* xc_p = XC_i;
                const device int* sid_p = SID_i;
                uint _sl = 0U;
                while (_sl < n) {{
                    ulong v = (ulong)(*xc_p) * (ulong)mm_p[(uint)(*sid_p) * mm_d1];
                    if (w < v) break;
                    w -= v;
                    xc_p += {xc_st};
                    sid_p += {sid_st};
                    _sl += 1U;
                }}
                if (_sl >= n) {{ bad = 1; break; }}
                {sl_var} = (int)_sl;
                {sp_var} = (uint){ax('SID', '_sl')};
                {x_var} = (ulong){ax('XC', '_sl')};
            }} else {{
                {sp_var} = (uint){ci_var};
                {x_var} = (ulong){ax('BM', ci_var)};
            }}
            }}"""


def _emit_1lane_k_walk_msl(rm, rules: str, species: str, layout: str, core: int,
                           mm_msl: str, has_fn_rules: bool, slab_cfg=None) -> str:
    slab = slab_cfg is not None
    tr = () if slab else rk.LAYOUTS[layout]
    if slab:
        tile_stride, slab_offs, slot_t = slab_cfg
        ax = _make_slab_acc(slab_offs, slot_t)
    else:
        slot_t = "ushort"
        ax = lambda nm, idx: _acc(tr, nm, idx)
    bm_t = "uint" if core else "ulong"
    hcap_expr = "(uint)SC.SLOT_d1" if slab else ("(uint)SC.SLOT_d0" if "SLOT" in tr else "(uint)SC.SLOT_d1")

    if slab:
        ts_expr = "(ulong)SC.tile_stride" if tile_stride is None else f"{tile_stride}UL"
        ptrs = (
            f"    device uchar* tb = SLAB + (ulong)(i >> 5) * {ts_expr};\n"
            "    uint lane = i & 31U;"
        )
    else:
        ptr_list = [("SID", "int"), ("XC", "uint"), ("SLOT", "ushort"), ("M", "long"), ("D", "long")]
        if rules in ("incr", "table"):
            ptr_list.append(("CUM", "ulong"))
        if species == "bitmap" or core > 0:
            ptr_list.append(("BM", bm_t))
        if core == 2:
            ptr_list.append(("CS", "ulong"))
        ptrs = _ptr_decls(tr, ptr_list)

    # ---- Rate initialization & total/selection blocks
    bs_save = ""
    if rules == "incr":
        rate_init = f"""
    int ovf = 0;
    uint NB = (R + 15U) >> 4;
    ulong bs0 = 0UL, bs1 = 0UL, bs2 = 0UL, bs3 = 0UL;
    ulong bs4 = 0UL, bs5 = 0UL, bs6 = 0UL, bs7 = 0UL;
    if (FC_SKIP_CUM_INIT) {{
        if (FC_REG_NB > 0L) {{
            bs0 = {ax('CUM', 'R + 0U')};
            if (FC_REG_NB > 1L) bs1 = {ax('CUM', 'R + 1U')};
            if (FC_REG_NB > 2L) bs2 = {ax('CUM', 'R + 2U')};
            if (FC_REG_NB > 3L) bs3 = {ax('CUM', 'R + 3U')};
            if (FC_REG_NB > 4L) bs4 = {ax('CUM', 'R + 4U')};
            if (FC_REG_NB > 5L) bs5 = {ax('CUM', 'R + 5U')};
            if (FC_REG_NB > 6L) bs6 = {ax('CUM', 'R + 6U')};
            if (FC_REG_NB > 7L) bs7 = {ax('CUM', 'R + 7U')};
        }}
    }} else {{
        if (FC_REG_NB == 0L) {{
            for (uint b = 0U; b < NB; ++b) {ax('CUM', 'R + b')} = 0UL;
        }}
        for (uint rq = 0U; rq < R; ++rq) {{
{_emit_1lane_rate_eval(ax, has_fn_rules, 'rq', 'an')}
            {ax('CUM', 'rq')} = an;
            uint bq = rq >> 4;
            if (FC_REG_NB > 0L) {{
                if (FC_REG_NB == 1L) {{ bs0 += an; }}
                else if (FC_REG_NB == 2L) {{ if (bq == 0U) bs0 += an; else bs1 += an; }}
                else {{
                    switch (bq) {{
                        case 0U: bs0 += an; break;
                        case 1U: bs1 += an; break;
                        case 2U: bs2 += an; break;
                        case 3U: bs3 += an; break;
                        case 4U: bs4 += an; break;
                        case 5U: bs5 += an; break;
                        case 6U: bs6 += an; break;
                        default: bs7 += an; break;
                    }}
                }}
            }} else {{
                {ax('CUM', 'R + bq')} += an;
            }}
        }}
    }}"""
        bs_save = f"""
        if (FC_REG_NB > 0L && !f64_le(tau_new, 0UL)) {{
            {ax('CUM', 'R + 0U')} = bs0;
            if (FC_REG_NB > 1L) {ax('CUM', 'R + 1U')} = bs1;
            if (FC_REG_NB > 2L) {ax('CUM', 'R + 2U')} = bs2;
            if (FC_REG_NB > 3L) {ax('CUM', 'R + 3U')} = bs3;
            if (FC_REG_NB > 4L) {ax('CUM', 'R + 4U')} = bs4;
            if (FC_REG_NB > 5L) {ax('CUM', 'R + 5U')} = bs5;
            if (FC_REG_NB > 6L) {ax('CUM', 'R + 6U')} = bs6;
            if (FC_REG_NB > 7L) {ax('CUM', 'R + 7U')} = bs7;
        }}"""
        tot_code = f"""
        ulong tot = 0UL;
        if (FC_REG_NB > 0L) {{
            tot = bs0;
            if (FC_REG_NB > 1L) {{ ulong c = tot + bs1; ovf |= (int)(c < tot); tot = c; }}
            if (FC_REG_NB > 2L) {{ ulong c = tot + bs2; ovf |= (int)(c < tot); tot = c; }}
            if (FC_REG_NB > 3L) {{ ulong c = tot + bs3; ovf |= (int)(c < tot); tot = c; }}
            if (FC_REG_NB > 4L) {{ ulong c = tot + bs4; ovf |= (int)(c < tot); tot = c; }}
            if (FC_REG_NB > 5L) {{ ulong c = tot + bs5; ovf |= (int)(c < tot); tot = c; }}
            if (FC_REG_NB > 6L) {{ ulong c = tot + bs6; ovf |= (int)(c < tot); tot = c; }}
            if (FC_REG_NB > 7L) {{ ulong c = tot + bs7; ovf |= (int)(c < tot); tot = c; }}
        }} else {{
            for (uint b = 0U; b < NB; ++b) {{
                ulong c = tot + {ax('CUM', 'R + b')};
                ovf |= (int)(c < tot);
                tot = c;
            }}
        }}"""
        rule_pick = f"""
        uint b = 0U;
        if (FC_REG_NB > 0L) {{
            if (FC_REG_NB == 1L) {{
                b = 0U;
            }} else if (FC_REG_NB == 2L) {{
                if (rr < bs0) {{ b = 0U; }} else {{ rr -= bs0; b = 1U; }}
            }} else {{
                b = (uint)FC_REG_NB - 1U;
                do {{
                    if (rr < bs0) {{ b = 0U; break; }} rr -= bs0;
                    if (FC_REG_NB <= 2L) {{ b = 1U; break; }}
                    if (rr < bs1) {{ b = 1U; break; }} rr -= bs1;
                    if (FC_REG_NB <= 3L) {{ b = 2U; break; }}
                    if (rr < bs2) {{ b = 2U; break; }} rr -= bs2;
                    if (FC_REG_NB <= 4L) {{ b = 3U; break; }}
                    if (rr < bs3) {{ b = 3U; break; }} rr -= bs3;
                    if (FC_REG_NB <= 5L) {{ b = 4U; break; }}
                    if (rr < bs4) {{ b = 4U; break; }} rr -= bs4;
                    if (FC_REG_NB <= 6L) {{ b = 5U; break; }}
                    if (rr < bs5) {{ b = 5U; break; }} rr -= bs5;
                    if (FC_REG_NB <= 7L) {{ b = 6U; break; }}
                    if (rr < bs6) {{ b = 6U; break; }} rr -= bs6;
                }} while (false);
            }}
        }} else {{
            while (b < NB - 1U) {{
                ulong v = {ax('CUM', 'R + b')};
                if (rr < v) break;
                rr -= v;
                b += 1U;
            }}
        }}
        uint r = b << 4;
        uint rl = r + 15U;
        if (rl > R - 1U) rl = R - 1U;
        while (r < rl) {{
            ulong v = {ax('CUM', 'r')};
            if (rr < v) break;
            rr -= v;
            r += 1U;
        }}"""
        incr_update = f"""
        for (int e2 = rp0.w; e2 < rp1.w; ++e2) {{
            uint rq = (uint)T.dr_rule[e2];
{_emit_1lane_rate_eval(ax, has_fn_rules, 'rq', 'an')}
            ulong ao = {ax('CUM', 'rq')};
            if (an != ao) {{
                {ax('CUM', 'rq')} = an;
                ulong delta = an - ao;
                uint bq = rq >> 4;
                if (FC_REG_NB > 0L) {{
                    if (FC_REG_NB == 1L) {{ bs0 += delta; }}
                    else if (FC_REG_NB == 2L) {{ if (bq == 0U) bs0 += delta; else bs1 += delta; }}
                    else {{
                        switch (bq) {{
                            case 0U: bs0 += delta; break;
                            case 1U: bs1 += delta; break;
                            case 2U: bs2 += delta; break;
                            case 3U: bs3 += delta; break;
                            case 4U: bs4 += delta; break;
                            case 5U: bs5 += delta; break;
                            case 6U: bs6 += delta; break;
                            default: bs7 += delta; break;
                        }}
                    }}
                }} else {{
                    {ax('CUM', 'R + bq')} += delta;
                }}
            }}
        }}"""
    elif rules == "generated":
        rate_init = "    int ovf = 0;"
        # Track 9 opt_gen: on-demand M reads (no P-register spilling!) + constant K/L
        g_lines = ["        ovf = 0;"]
        for r_idx in range(rm.R):
            p1r = int(rm.p1[r_idx])
            p2r = int(rm.p2[r_idx])
            hr = int(rm.half[r_idx])
            sh = int(getattr(rm, "shift", np.zeros(rm.R, np.int32))[r_idx])
            kr = int(rm.K[r_idx])
            lr = int(rm.L[r_idx])
            if p2r < 0:
                g_lines.append(f"        {{ ulong a = (ulong){ax('M', str(p1r))};")
            else:
                g_lines.append(f"        {{ ulong m1 = (ulong){ax('M', str(p1r))}, m2 = (ulong){ax('M', str(p2r))};")
                g_lines.append("          ovf |= 2 * (int)(mulhi(m1, m2) != 0UL);")   # sweep 1 Dec F6: flag "count"
                g_lines.append(f"          ulong a = m1 * m2 - (ulong){ax('D', str(r_idx))};")
                if hr:
                    g_lines.append("          a >>= 1;")
            prod = f"(a * {kr}UL)" if sh == 0 else f"_krate(a, {kr}UL, {sh}U)"
            if r_idx == 0:
                g_lines.append(f"          c0 = {prod};")
                g_lines.append(f"          ovf |= (int)(a > {lr}UL); }}")
            else:
                g_lines.append(f"          c{r_idx} = c{r_idx - 1} + {prod};")
                g_lines.append(f"          ovf |= (int)(a > {lr}UL) | (int)(c{r_idx} < c{r_idx - 1}); }}")
        c_decls = "        ulong " + ", ".join(f"c{q}" for q in range(rm.R)) + ";"
        g_lines.insert(0, c_decls)
        g_lines.append(f"        ulong tot = c{rm.R - 1};")
        tot_code = "\n".join(g_lines)
        rp_lines = ["        uint r = 0U;"]
        for q in range(rm.R - 1):
            rp_lines.append(f"        r += (uint)(rr >= c{q});")
        rule_pick = "\n".join(rp_lines)
        incr_update = ""
    else:  # "table"
        rate_init = "    int ovf = 0;"
        tot_code = f"""
        ulong tot = 0UL;
        ovf = 0;
        for (uint rq = 0U; rq < R; ++rq) {{
            RuleMeta rm = T.r_meta[rq];
            ulong a = (ulong){ax('M', 'rm.p1')};
            if (rm.p2 >= 0) {{
                ulong m2 = (ulong){ax('M', 'rm.p2')};
                ovf |= 2 * (int)(mulhi(a, m2) != 0UL);
                a = a * m2 - (ulong){ax('D', 'rq')};
                if ((rm.hf & 1) != 0) a >>= 1;
            }}
            ulong c = tot + _krate(a, rm.K, (uint)(rm.hf >> 1));
            ovf |= (int)(a > rm.L) | (int)(c < tot);
            tot = c;
            {ax('CUM', 'rq')} = tot;
        }}"""
        rule_pick = f"""
        uint r = 0U;
        while (r < R - 1U && rr >= {ax('CUM', 'r')}) r += 1U;"""
        incr_update = ""

    # ---- Species pick
    if core:
        sp_pick = f"""
        int a_sl = -1, b_sl = -1, a_ci = -1, b_ci = -1;
        uint a_sp = 0U, b_sp = 0U;
        ulong a_x = 0UL, b_x = 0UL;
        int bad = 0;
        while (true) {{
{_emit_1lane_pick(tr, species, core, mm_msl, 'a_sl', 'a_ci', 'a_sp', 'a_x', 'p1')}
            if (p2 < 0) break;
{_emit_1lane_pick(tr, species, core, mm_msl, 'b_sl', 'b_ci', 'b_sp', 'b_x', 'p2')}
            if (a_sp != b_sp) break;
            s += GAMMA_U;
            if (mulhi(_mix64(s), a_x) != 0UL) break;
        }}
        if (bad != 0) {{ ev = BADSEL_F; break; }}
        uint sa = a_sp;
        uint sb = NONE_SP;
        if (p2 >= 0) {{
            sb = b_sp;
            if (sb < sa) {{ uint tmp = sa; sa = sb; sb = tmp; }}
        }}"""
    else:
        sp_pick = f"""
        int a_sl = -1, b_sl = -1;
        int bad = 0;
        while (true) {{
{_emit_1lane_pick(tr, species, 0, mm_msl, 'a_sl', '', '', '', 'p1', slab_cfg=slab_cfg)}
            if (p2 < 0) break;
{_emit_1lane_pick(tr, species, 0, mm_msl, 'b_sl', '', '', '', 'p2', slab_cfg=slab_cfg)}
            if (a_sl != b_sl) break;
            s += GAMMA_U;
            if (mulhi(_mix64(s), (ulong){ax('XC', 'a_sl')}) != 0UL) break;
        }}
        if (bad != 0) {{ ev = BADSEL_F; break; }}
        uint sa = (uint){ax('SID', 'a_sl')};
        uint sb = NONE_SP;
        if (p2 >= 0) {{
            sb = (uint){ax('SID', 'b_sl')};
            if (sb < sa) {{ uint tmp = sa; sa = sb; sb = tmp; }}
        }}"""

    # ---- Bitmap helpers for slot update
    if species == "bitmap":
        bm_set_n = f"""
                for (int e2 = T.sig_ptr[c]; e2 < T.sig_ptr[c + 1U]; ++e2)
                    {ax('BM', '(uint)T.sig_pat[e2] * W + (n >> 6)')} |= (1UL << (n & 63U));"""
        bm_clr_sl = f"""
                    for (int e2 = T.sig_ptr[c]; e2 < T.sig_ptr[c + 1U]; ++e2)
                        {ax('BM', '(uint)T.sig_pat[e2] * W + ((uint)sl >> 6)')} &= ~(1UL << ((uint)sl & 63U));"""
        bm_move = f"""
                        uint bw0 = last >> 6, bw1 = (uint)sl >> 6;
                        ulong bm0 = ~(1UL << (last & 63U)), bm1 = 1UL << ((uint)sl & 63U);
                        if (bw0 == bw1) {{
                            for (int e2 = T.sig_ptr[cl]; e2 < T.sig_ptr[cl + 1U]; ++e2) {{
                                uint bi = (uint)T.sig_pat[e2] * W + bw0;
                                {ax('BM', 'bi')} = ({ax('BM', 'bi')} & bm0) | bm1;
                            }}
                        }} else {{
                            for (int e2 = T.sig_ptr[cl]; e2 < T.sig_ptr[cl + 1U]; ++e2) {{
                                uint bb = (uint)T.sig_pat[e2] * W;
                                {ax('BM', 'bb + bw0')} &= bm0;
                                {ax('BM', 'bb + bw1')} |= bm1;
                            }}
                        }}"""
    else:
        bm_set_n = bm_clr_sl = bm_move = ""

    core_upd = ""
    if core:
        cs_upd = ""
        if core == 2:
            cs_upd = f"""
                for (long e2 = T.cs_ptr[c]; e2 < T.cs_ptr[c + 1U]; ++e2)
                    {ax('CS', 'T.cs_k[e2]')} += (ulong)((long)dv * (long)T.cs_m[e2]);"""
        core_upd = f"""
            if (c < W) {{
                {ax('BM', 'c')} = (uint)((int){ax('BM', 'c')} + dv);{cs_upd}
                continue;
            }}"""

    if slab:
        k_header = """
kernel void k_walk_slab(
    device uchar* SLAB [[buffer(0)]],
    device int* N [[buffer(1)]],
    device ulong* S [[buffer(2)]],
    device long* EV [[buffer(3)]],
    device ulong* MX [[buffer(4)]],
    device f64_t* TAU [[buffer(5)]],
    device ulong* KM [[buffer(6)]],
    device char* MF [[buffer(7)]],
    device int* CNT [[buffer(8)]],
    constant NFTablePtrs& T [[buffer(9)]],
    constant NFScalars& SC [[buffer(10)]],
    device int* SID_out [[buffer(11)]],
    device uint* XC_out [[buffer(12)]],
    uint gid [[thread_position_in_grid]])"""
        slab_wb_err = f"""
        device int* sid_out_i = SID_out + (ulong)i * (uint)SC.SID_d1;
        device uint* xc_out_i = XC_out + (ulong)i * (uint)SC.XC_d1;
        for (uint s0 = 0U; s0 < C; ++s0) {{
            sid_out_i[s0] = {ax('SID', 's0')};
            xc_out_i[s0] = {ax('XC', 's0')};
        }}"""
        slab_wb_done = f"""
        if (f64_le(tau_new, 0UL)) {{
            device int* sid_out_i = SID_out + (ulong)i * (uint)SC.SID_d1;
            device uint* xc_out_i = XC_out + (ulong)i * (uint)SC.XC_d1;
            for (uint s0 = 0U; s0 < C; ++s0) {{
                sid_out_i[s0] = {ax('SID', 's0')};
                xc_out_i[s0] = {ax('XC', 's0')};
            }}
        }}"""
    else:
        slab_wb_err = ""
        slab_wb_done = ""
        k_header = f"""
kernel void k_walk(
    device int* SID [[buffer(0)]],
    device uint* XC [[buffer(1)]],
    device ushort* SLOT [[buffer(2)]],
    device long* M [[buffer(3)]],
    device long* D [[buffer(4)]],
    device ulong* CUM [[buffer(5)]],
    device {bm_t}* BM [[buffer(6)]],
    device int* N [[buffer(7)]],
    device ulong* S [[buffer(8)]],
    device long* EV [[buffer(9)]],
    device ulong* MX [[buffer(10)]],
    device f64_t* TAU [[buffer(11)]],
    device ulong* KM [[buffer(12)]],
    device char* MF [[buffer(13)]],
    device int* CNT [[buffer(14)]],
    device ulong* CS [[buffer(15)]],
    constant NFTablePtrs& T [[buffer(16)]],
    constant NFScalars& SC [[buffer(17)]],
    uint gid [[thread_position_in_grid]])"""

    return f"""{k_header}
{{
    if ((long)gid >= SC.nwalkers) return;
    uint i = gid + (uint)SC.w_off;
    if (EV[i] < 0L || f64_le(TAU[i], 0UL)) return;
    f64_t ti = (TAU[i] < SC.CH) ? TAU[i] : SC.CH;

    uint C = (uint)SC.C, R = (uint)SC.R, W = (uint)SC.W;
    uint hmask = (uint)SC.hmask, mm_d1 = (uint)SC.mm_d1;
    uint hcap = {hcap_expr};
    uint imask = hcap - 1U;
    uint ishift = 64U - (uint)popcount(imask);
    long eb = FC_HAS_BUDGET ? (SC.do_count >> 1) : 0L;
{ptrs}

    ulong s = S[i];
    uint n = (uint)N[i];
    f64_t t = 0UL;
    long ev = 0L;
    ulong mx = 0UL;
    ulong kmiss = 0UL;
    f64_t tmiss = 0xBFF0000000000000UL; // -1.0
{rate_init}

    while (true) {{
        ulong s0 = s;
        f64_t t0 = t;
{tot_code}
        if (ovf >= 2) {{ ev = COUNTFLAG_F; break; }}
        if (ovf != 0 || tot >= LIMIT_U) {{ ev = OVERFLOW_F; break; }}
        if (tot == 0UL) break;
        if (tot > mx) mx = tot;
        s += GAMMA_U;
        ulong z1 = _mix64(s);
        float dt = _wait_dt(z1, tot, SC.invs, SC.invs_eff);
        t = f64_add_pos_f32(t, dt);
        if (t > ti) break;

        s += GAMMA_U;
        ulong rr = mulhi(_mix64(s), tot);
{rule_pick}
        RuleMeta rm_sel = T.r_meta[r];
        int p1 = rm_sel.p1;
        int p2 = rm_sel.p2;
{sp_pick}
        ulong key = ((ulong)r << 54) | ((ulong)sa << 27) | (ulong)sb;
        uint h = (uint)(_mix64(key) & (ulong)hmask);
        HashEntry he;
        while (true) {{
            he = T.H[h];
            if (he.key == key || he.key == EMPTY_U) break;
            h = (h + 1U) & hmask;
        }}
        if (he.key != key) {{
            kmiss = key;
            tmiss = t0;
            s = s0;
            break;
        }}
        int j;
        if (he.tot == 1U) {{
            j = he.e0;
        }} else {{
            int e = he.e0;
            s += GAMMA_U;
            ulong ww = mulhi(_mix64(s), (ulong)he.tot);
            while (ww >= (ulong)T.e_cum[e]) e += 1;
            j = T.e_rx[e];
        }}

        int4 rp0 = T.rx_ptr[j];
        int4 rp1 = T.rx_ptr[j + 1];
        int full = 0;
        for (int p = rp0.x; p < rp1.x; ++p) {{
            int2 cv = T.sisv[p];
            uint c = (uint)cv.x;
            int dv = cv.y;{core_upd}
            uint ih = (uint)(((ulong)c * GAMMA_U) >> ishift);
            int sl = -1;
            while (true) {{
                uint hv = (uint){ax('SLOT', 'ih')};
                if (hv == 0U) break;
                if ((uint){ax('SID', 'hv - 1U')} == c) {{ sl = (int)(hv - 1U); break; }}
                ih = (ih + 1U) & imask;
            }}
            if (sl < 0) {{
                if (n >= C) {{ full = 1; break; }}
                {ax('SID', 'n')} = (int)c;
                {ax('XC', 'n')} = (uint)dv;{bm_set_n}
                {ax('SLOT', 'ih')} = ({slot_t})(n + 1U);
                n += 1U;
            }} else {{
                long x = (long){ax('XC', 'sl')} + (long)dv;
                if (x > 4294967295L) {{ full = 2; break; }}   // uint32 copy number past 2^32 - 1: flag "count" (sweep 1 Dec L3)
                {ax('XC', 'sl')} = (uint)x;
                if (x == 0) {{
                    uint last = n - 1U;{bm_clr_sl}
                    if ((uint)sl != last) {{
                        uint cl = (uint){ax('SID', 'last')};
                        {ax('SID', 'sl')} = (int)cl;
                        {ax('XC', 'sl')} = {ax('XC', 'last')};
                        uint ih2 = (uint)(((ulong)cl * GAMMA_U) >> ishift);
                        while ((uint){ax('SLOT', 'ih2')} != last + 1U) ih2 = (ih2 + 1U) & imask;
                        {ax('SLOT', 'ih2')} = ({slot_t})(sl + 1);{bm_move}
                    }}
                    uint ig = ih;
                    while (true) {{
                        ig = (ig + 1U) & imask;
                        uint hv = (uint){ax('SLOT', 'ig')};
                        if (hv == 0U) break;
                        uint kk = (uint)(((ulong)(uint){ax('SID', 'hv - 1U')} * GAMMA_U) >> ishift);
                        if (((ig - kk) & imask) >= ((ig - ih) & imask)) {{
                            {ax('SLOT', 'ih')} = ({slot_t})hv;
                            ih = ig;
                        }}
                    }}
                    {ax('SLOT', 'ih')} = 0;
                    n = last;
                }}
            }}
        }}
        if (full == 2) {{ ev = COUNTFLAG_F; break; }}
        if (full != 0) {{ ev = OVERCAP_F; break; }}

        for (int e2 = rp0.y; e2 < rp1.y; ++e2) {{
            int2 mv = T.dm_pv[e2];
            {ax('M', 'mv.x')} += (long)mv.y;
        }}
        for (int e2 = rp0.z; e2 < rp1.z; ++e2) {{
            int2 dv = T.dd_rv[e2];
            {ax('D', 'dv.x')} += (long)dv.y;
        }}
        if (FC_DO_COUNT && ((SC.do_count & 1L) != 0L)) {{
            CNT[(ulong)i * (uint)SC.CNT_d1 + (uint)j] += 1;
        }}
{incr_update}
        ev += 1L;
        if (FC_HAS_BUDGET && ev >= eb) {{
            kmiss = BUDGET_U;
            tmiss = t;
            break;
        }}
    }}

    S[i] = s;
    N[i] = (int)n;
    if (mx > MX[i]) MX[i] = mx;
    MF[i] = 0;
    if (ev < 0L) {{
        EV[i] = ev;{slab_wb_err}
    }} else {{
        EV[i] += ev;
        f64_t tau_new;
        if ((tmiss & F64_SIGN) == 0UL) {{
            if (kmiss != BUDGET_U) {{
                KM[i] = kmiss;
                MF[i] = 1;
            }}
            tau_new = f64_sub(TAU[i], tmiss);
        }} else {{
            tau_new = f64_sub(TAU[i], ti);
        }}
        TAU[i] = tau_new;{bs_save}{slab_wb_done}
    }}
}}
"""


# ---------------------------------------------------------------------------
# Native hand-tuned G-lane cooperative k_walk emitter
# ---------------------------------------------------------------------------

def _coop_simd_helpers_msl(G: int) -> str:
    gmask = (1 << G) - 1
    return f"""
static inline ulong _shfl_u64(ulong v, ushort lane) {{
    uint2 u = as_type<uint2>(v);
    u.x = simd_shuffle(u.x, lane);
    u.y = simd_shuffle(u.y, lane);
    return as_type<ulong>(u);
}}

static inline ulong _shfl_up_u64(ulong v, ushort delta) {{
    uint2 u = as_type<uint2>(v);
    u.x = simd_shuffle_up(u.x, delta);
    u.y = simd_shuffle_up(u.y, delta);
    return as_type<ulong>(u);
}}

static inline ulong _gscan_u64(ulong v, uint g) {{
    for (ushort off = 1; off < {G}; off <<= 1) {{
        ulong y = _shfl_up_u64(v, off);
        if (g >= (uint)off) v += y;
    }}
    return v;
}}

static inline uint _gscan_u32(uint v, uint g) {{
    for (ushort off = 1; off < {G}; off <<= 1) {{
        uint y = simd_shuffle_up(v, off);
        if (g >= (uint)off) v += y;
    }}
    return v;
}}

static inline uint _gbits(bool pred, uint base) {{
    ulong b = (ulong)(simd_vote::vote_t)simd_ballot(pred);
    return (uint)((b >> base) & 0x{gmask:X}UL);
}}
"""


def _emit_coop_scan_tail(G: int, u: int, scan: str, mm_msl: str, sl_var: str, pat_var: str, has_draw: bool) -> str:
    """Emit cooperative scan over walker slots (with 32-bit fast path when M[pat] <= 2^32 - 1)."""
    draw_lines = ""
    if has_draw:
        draw_lines = f"""
            s += GAMMA_U;
            ulong m_tot = (ulong)M_i[(uint){pat_var}];
            ulong w = mulhi(_mix64(s), m_tot);"""
    # Build both 32-bit and 64-bit variants for `scan == "lane"` (default) or `groups`
    def _body(is32: bool) -> str:
        T = "uint" if is32 else "ulong"
        wvar = "w32" if is32 else "w"
        zero = "0U" if is32 else "0UL"
        gsc = "_gscan_u32" if is32 else "_gscan_u64"
        shfl = (lambda e, ln: f"simd_shuffle({e}, (ushort)({ln}))") if is32 else (lambda e, ln: f"_shfl_u64({e}, (ushort)({ln}))")
        if scan == "lane" and u > 1:
            if u == 4:
                load_blk = (
                    "uint c_0, c_1, c_2, c_3, x_0, x_1, x_2, x_3; "
                    "if (kb + 4U <= n && ((SC.SID_d1 & 3L) == 0L) && ((SC.XC_d1 & 3L) == 0L)) { "
                    "int4 c4 = *(const device int4*)(SID_i + kb); "
                    "uint4 x4 = *(const device uint4*)(XC_i + kb); "
                    "c_0 = (uint)c4.x; c_1 = (uint)c4.y; c_2 = (uint)c4.z; c_3 = (uint)c4.w; "
                    "x_0 = x4.x; x_1 = x4.y; x_2 = x4.z; x_3 = x4.w; "
                    "} else { "
                    "uint q_0 = (kb + 0U < n) ? (kb + 0U) : (n - 1U); "
                    "uint q_1 = (kb + 1U < n) ? (kb + 1U) : (n - 1U); "
                    "uint q_2 = (kb + 2U < n) ? (kb + 2U) : (n - 1U); "
                    "uint q_3 = (kb + 3U < n) ? (kb + 3U) : (n - 1U); "
                    "c_0 = (uint)SID_i[q_0]; c_1 = (uint)SID_i[q_1]; c_2 = (uint)SID_i[q_2]; c_3 = (uint)SID_i[q_3]; "
                    "x_0 = XC_i[q_0]; x_1 = XC_i[q_1]; x_2 = XC_i[q_2]; x_3 = XC_i[q_3]; "
                    "} "
                    + " ".join(f"{T} v_{q} = (kb + {q}U < n) ? (({T})x_{q} * ({T})mm_p[c_{q} * mm_d1]) : {zero};" for q in range(4))
                )
            else:
                loads = []
                for q in range(u):
                    loads.append(f"uint k_{q} = kb + {q}U; uint q_{q} = (k_{q} < n) ? k_{q} : (n - 1U);")
                for q in range(u):
                    loads.append(f"uint c_{q} = (uint)SID_i[q_{q}]; uint x_{q} = XC_i[q_{q}];")
                for q in range(u):
                    loads.append(f"{T} v_{q} = (k_{q} < n) ? (({T})x_{q} * ({T})mm_p[c_{q} * mm_d1]) : {zero};")
                load_blk = " ".join(loads)
            tl_expr = " + ".join(f"v_{q}" for q in range(u))
            sub_sel = [f"uint qs = {u - 1}U; {T} cq = {zero};"]
            for q in range(u - 1):
                sub_sel.append(f"cq += v_{q}; if (qs == {u - 1}U && {wvar} < cq) qs = {q}U;")
            return f"""
                uint k0 = 0U;
                while (k0 < n) {{
                    uint kb = k0 + g * {u}U;
                    {load_blk}
                    {T} tl = {tl_expr};
                    {T} incl = {gsc}(tl, g);
                    uint hit = _gbits((kb < n) && ({wvar} < incl), base);
                    if (hit != 0U) {{
                        uint f = ctz(hit);
                        {wvar} -= {shfl('incl - tl', 'base + f')};
                        {" ".join(sub_sel)}
                        {sl_var} = (int)(k0 + f * {u}U + simd_shuffle(qs, (ushort)(base + f)));
                        break;
                    }}
                    {wvar} -= {shfl('incl', f'base + {G - 1}U')};
                    k0 += {u * G}U;
                }}"""
        # Plain or groups scan
        return f"""
                uint k0 = 0U;
                while (k0 < n) {{
                    uint k = k0 + g;
                    {T} v = (k < n) ? (({T})XC_i[k] * ({T})mm_p[(uint)SID_i[k] * mm_d1]) : {zero};
                    {T} incl = {gsc}(v, g);
                    uint hit = _gbits((k < n) && ({wvar} < incl), base);
                    if (hit != 0U) {{
                        {sl_var} = (int)(k0 + ctz(hit));
                        break;
                    }}
                    {wvar} -= {shfl('incl', f'base + {G - 1}U')};
                    k0 += {G}U;
                }}"""

    if has_draw:
        return f"""
            {{{draw_lines}
            {sl_var} = -1;
            const device {mm_msl}* mm_p = T.mm + (uint){pat_var};
            if (m_tot <= 0xFFFFFFFFUL) {{
                uint w32 = (uint)w;
{_body(True)}
            }} else {{
{_body(False)}
            }}
            }}"""
    return f"""
            {{
            {sl_var} = -1;
            const device {mm_msl}* mm_p = T.mm + (uint){pat_var};
{_body(False)}
            }}"""


def _emit_coop_bitmap_pick(G: int, mm_msl: str, sl_var: str, pat_var: str) -> str:
    def _bm_body(is32: bool) -> str:
        T = "uint" if is32 else "ulong"
        wvar = "w32" if is32 else "w"
        zero = "0U" if is32 else "0UL"
        gsc = "_gscan_u32" if is32 else "_gscan_u64"
        shfl = (lambda e, ln: f"simd_shuffle({e}, (ushort)({ln}))") if is32 else (lambda e, ln: f"_shfl_u64({e}, (ushort)({ln}))")
        return f"""
            for (uint wd = 0U; wd < W && {sl_var} < 0; ++wd) {{
                ulong bits = BM_i[bm_base + wd];
                while (bits != 0UL) {{
                    ulong b2 = bits;
                    for (uint q = 0U; q < g && b2 != 0UL; ++q) b2 &= b2 - 1UL;
                    int k = -1;
                    {T} v = {zero};
                    if (b2 != 0UL) {{
                        k = (int)((wd << 6) + (uint)ctz(b2));
                        v = ({T})XC_i[k] * ({T})mm_p[(uint)SID_i[k] * mm_d1];
                    }}
                    {T} incl = {gsc}(v, g);
                    uint hit = _gbits((k >= 0) && ({wvar} < incl), base);
                    if (hit != 0U) {{
                        {sl_var} = simd_shuffle(k, (ushort)(base + ctz(hit)));
                        break;
                    }}
                    {wvar} -= {shfl('incl', f'base + {G - 1}U')};
                    for (uint q = 0U; q < {G}U && bits != 0UL; ++q) bits &= bits - 1UL;
                }}
            }}"""
    return f"""
            {{
            s += GAMMA_U;
            ulong m_tot = (ulong)M_i[(uint){pat_var}];
            ulong w = mulhi(_mix64(s), m_tot);
            {sl_var} = -1;
            const device {mm_msl}* mm_p = T.mm + (uint){pat_var};
            uint bm_base = (uint){pat_var} * W;
            if (m_tot <= 0xFFFFFFFFUL) {{
                uint w32 = (uint)w;
{_bm_body(True)}
            }} else {{
{_bm_body(False)}
            }}
            }}"""


def _emit_coop_core_pick(G: int, u: int, scan: str, core: int, mm_msl: str,
                         sl_var: str, ci_var: str, pat_var: str) -> str:
    tail_code = _emit_coop_scan_tail(G, u, scan, mm_msl, sl_var, pat_var, has_draw=False)
    if core == 1:
        loads = []
        for q in range(u):
            loads.append(f"long k_{q} = kb + {q}L; long q_{q} = (k_{q} < e1) ? k_{q} : (e1 - 1L);")
        for q in range(u):
            loads.append(f"int c_{q} = T.pc_c[q_{q}]; ulong v_{q} = (k_{q} < e1) ? ((ulong)BM_i[(uint)c_{q}] * (ulong)T.pc_m[q_{q}]) : 0UL;")
        tl_expr = " + ".join(f"v_{q}" for q in range(u))
        sub_sel = [f"int cs = c_{u - 1}; ulong cq = 0UL; int found = 0;"]
        for q in range(u - 1):
            sub_sel.append(f"cq += v_{q}; if (found == 0 && w < cq) {{ cs = c_{q}; found = 1; }}")
        return f"""
            {{
            s += GAMMA_U;
            ulong w = mulhi(_mix64(s), (ulong)M_i[(uint){pat_var}]);
            {ci_var} = -1;
            long e0 = T.pc_ptr[(uint){pat_var}];
            long e1 = T.pc_ptr[(uint){pat_var} + 1U];
            long k0 = e0;
            while (k0 < e1) {{
                long kb = k0 + (long)(g * {u}U);
                {" ".join(loads)}
                ulong tl = {tl_expr};
                ulong incl = _gscan_u64(tl, g);
                uint hit = _gbits((kb < e1) && (w < incl), base);
                if (hit != 0U) {{
                    uint f = ctz(hit);
                    w -= _shfl_u64(incl - tl, (ushort)(base + f));
                    {" ".join(sub_sel)}
                    {ci_var} = simd_shuffle(cs, (ushort)(base + f));
                    break;
                }}
                w -= _shfl_u64(incl, (ushort)(base + {G - 1}U));
                k0 += {u * G}L;
            }}
            {sl_var} = -1;
            if ({ci_var} < 0) {{
{tail_code}
            }}
            }}"""
    # core == 2 (indexed core)
    def _range(lo, hi, load_fn, res_fn, out_var, sub_w):
        ls = []
        for q in range(u):
            ls.append(f"long k_{q} = kb + {q}L; long q_{q} = (k_{q} < {hi}) ? k_{q} : ({hi} - 1L);")
        for q in range(u):
            ls.append(load_fn(q))
        tl_e = " + ".join(f"v_{q}" for q in range(u))
        ss = [f"long cs = {res_fn(u - 1)}; ulong cq = 0UL, cb = 0UL; int found = 0;"]
        for q in range(u - 1):
            ss.append(f"if (found == 0) cb = cq; cq += v_{q}; if (found == 0 && w < cq) {{ cs = {res_fn(q)}; found = 1; }}")
        if u > 1:
            ss.append("if (found == 0) cb = cq;")
        sub_line = "w -= _shfl_u64(cb, (ushort)(base + f));" if sub_w else ""
        return f"""
            {out_var} = -1;
            {{
                long k0 = {lo};
                while (k0 < {hi}) {{
                    long kb = k0 + (long)(g * {u}U);
                    {" ".join(ls)}
                    ulong tl = {tl_e};
                    ulong incl = _gscan_u64(tl, g);
                    uint hit = _gbits((kb < {hi}) && (w < incl), base);
                    if (hit != 0U) {{
                        uint f = ctz(hit);
                        w -= _shfl_u64(incl - tl, (ushort)(base + f));
                        {" ".join(ss)}
                        {out_var} = (int)_shfl_u64((ulong)cs, (ushort)(base + f));
                        {sub_line}
                        break;
                    }}
                    w -= _shfl_u64(incl, (ushort)(base + {G - 1}U));
                    k0 += {u * G}L;
                }}
            }}"""
    r1 = _range("kp", "k1e", lambda q: f"ulong v_{q} = (k_{q} < k1e) ? CS_i[(uint)q_{q}] : 0UL;", lambda q: f"k_{q}", "kh", True)
    r2 = _range("e0c", "e1c", lambda q: f"int c_{q} = T.pc_c[q_{q}]; ulong v_{q} = (k_{q} < e1c) ? ((ulong)BM_i[(uint)c_{q}] * (ulong)T.pc_m[q_{q}]) : 0UL;", lambda q: f"(long)c_{q}", ci_var, False)
    return f"""
            {{
            s += GAMMA_U;
            ulong w = mulhi(_mix64(s), (ulong)M_i[(uint){pat_var}]);
            {ci_var} = -1;
            int kh = -1;
            long kp = T.pk_ptr[(uint){pat_var}];
            long k1e = T.pk_ptr[(uint){pat_var} + 1U];
{r1}
            if (kh >= 0) {{
                long e0c = T.pc_ptr[(uint){pat_var}] + ((long)kh - kp) * 32L;
                long e1c = T.pc_ptr[(uint){pat_var} + 1U];
                if (e1c > e0c + 32L) e1c = e0c + 32L;
{r2}
            }}
            {sl_var} = -1;
            if ({ci_var} < 0 && kh < 0) {{
{tail_code}
            }}
            }}"""


def _emit_coop_k_walk_msl(G: int, species: str, update: str, unroll: int, scan: str,
                          core: int, mm_msl: str, has_fn_rules: bool) -> str:
    bm_t = "uint" if core else "ulong"
    ax = lambda nm, idx: f"{nm}_i[(uint)({idx})]"

    ptr_decls = f"""
    device int* SID_i    = SID  + (ulong)i * (uint)SC.SID_d1;
    device uint* XC_i    = XC   + (ulong)i * (uint)SC.XC_d1;
    device ushort* SLOT_i = SLOT + (ulong)i * (uint)SC.SLOT_d1;
    device long* M_i     = M    + (ulong)i * (uint)SC.M_d1;
    device long* D_i     = D    + (ulong)i * (uint)SC.D_d1;
    device ulong* CUM_i  = CUM  + (ulong)i * (uint)SC.CUM_d1;
    device {bm_t}* BM_i  = BM   + (ulong)i * (uint)SC.BM_d1;
    device ulong* CS_i   = CS   + (ulong)i * (uint)SC.CS_d1;"""

    if core:
        pick_a = _emit_coop_core_pick(G, unroll, scan, core, mm_msl, "a_sl", "a_ci", "p1")
        pick_b = _emit_coop_core_pick(G, unroll, scan, core, mm_msl, "b_sl", "b_ci", "p2")
        sp_pick = f"""
        int a_sl = -1, b_sl = -1, a_ci = -1, b_ci = -1;
        uint a_sp = 0U, b_sp = 0U;
        ulong a_x = 0UL, b_x = 0UL;
        int bad = 0;
        while (true) {{
{pick_a}
            if (a_ci >= 0) {{ a_sp = (uint)a_ci; a_x = (ulong)BM_i[a_ci]; }}
            else if (a_sl >= 0) {{ a_sp = (uint)SID_i[a_sl]; a_x = (ulong)XC_i[a_sl]; }}
            else {{ bad = 1; break; }}
            if (p2 < 0) break;
{pick_b}
            if (b_ci >= 0) {{ b_sp = (uint)b_ci; b_x = (ulong)BM_i[b_ci]; }}
            else if (b_sl >= 0) {{ b_sp = (uint)SID_i[b_sl]; b_x = (ulong)XC_i[b_sl]; }}
            else {{ bad = 1; break; }}
            if (a_sp != b_sp) break;
            s += GAMMA_U;
            if (mulhi(_mix64(s), a_x) != 0UL) break;
        }}
        if (bad != 0) {{ ev = BADSEL_F; break; }}
        uint sa = a_sp;
        uint sb = NONE_SP;
        if (p2 >= 0) {{
            sb = b_sp;
            if (sb < sa) {{ uint tmp = sa; sa = sb; sb = tmp; }}
        }}"""
    else:
        if species == "bitmap":
            pick_a = _emit_coop_bitmap_pick(G, mm_msl, "a_sl", "p1")
            pick_b = _emit_coop_bitmap_pick(G, mm_msl, "b_sl", "p2")
        else:
            pick_a = _emit_coop_scan_tail(G, unroll, scan, mm_msl, "a_sl", "p1", has_draw=True)
            pick_b = _emit_coop_scan_tail(G, unroll, scan, mm_msl, "b_sl", "p2", has_draw=True)
        sp_pick = f"""
        int a_sl = -1, b_sl = -1;
        int bad = 0;
        while (true) {{
{pick_a}
            if (a_sl < 0) {{ bad = 1; break; }}
            if (p2 < 0) break;
{pick_b}
            if (b_sl < 0) {{ bad = 1; break; }}
            if (a_sl != b_sl) break;
            s += GAMMA_U;
            if (mulhi(_mix64(s), (ulong)XC_i[a_sl]) != 0UL) break;
        }}
        if (bad != 0) {{ ev = BADSEL_F; break; }}
        uint sa = (uint)SID_i[a_sl];
        uint sb = NONE_SP;
        if (p2 >= 0) {{
            sb = (uint)SID_i[b_sl];
            if (sb < sa) {{ uint tmp = sa; sa = sb; sb = tmp; }}
        }}"""

    if species == "bitmap":
        bm_set_n = """
                    for (int e2 = T.sig_ptr[c]; e2 < T.sig_ptr[c + 1U]; ++e2)
                        BM_i[(uint)T.sig_pat[e2] * W + (n >> 6)] |= (1UL << (n & 63U));"""
        bm_clr_sl = """
                        for (int e2 = T.sig_ptr[c]; e2 < T.sig_ptr[c + 1U]; ++e2)
                            BM_i[(uint)T.sig_pat[e2] * W + ((uint)sl >> 6)] &= ~(1UL << ((uint)sl & 63U));"""
        bm_move = """
                            uint bw0 = last >> 6, bw1 = (uint)sl >> 6;
                            ulong bm0 = ~(1UL << (last & 63U)), bm1 = 1UL << ((uint)sl & 63U);
                            if (bw0 == bw1) {
                                for (int e2 = T.sig_ptr[cl]; e2 < T.sig_ptr[cl + 1U]; ++e2) {
                                    uint bi = (uint)T.sig_pat[e2] * W + bw0;
                                    BM_i[bi] = (BM_i[bi] & bm0) | bm1;
                                }
                            } else {
                                for (int e2 = T.sig_ptr[cl]; e2 < T.sig_ptr[cl + 1U]; ++e2) {
                                    uint bb = (uint)T.sig_pat[e2] * W;
                                    BM_i[bb + bw0] &= bm0;
                                    BM_i[bb + bw1] |= bm1;
                                }
                            }"""
    else:
        bm_set_n = bm_clr_sl = bm_move = ""

    core_slot_upd = ""
    if core:
        core_slot_upd = """
                if (c < W) {
                    BM_i[c] = (uint)((int)BM_i[c] + dv);
                    continue;
                }"""

    icore_cs_upd = ""
    if core == 2:
        icore_cs_upd = f"""
        for (int pz = rp0.x; pz < rp1.x; ++pz) {{
            int2 cv = T.sisv[pz];
            uint cz = (uint)cv.x;
            if (cz < W) {{
                long dz = (long)cv.y;
                for (long x = T.cs_ptr[cz] + (long)g; x < T.cs_ptr[cz + 1U]; x += {G}L) {{
                    CS_i[(uint)T.cs_k[x]] += (ulong)(dz * (long)T.cs_m[x]);
                }}
            }}
        }}"""

    if update == "lane0":
        upd_tail = f"""
            if (full == 0) {{
                for (int e2 = rp0.y; e2 < rp1.y; ++e2) {{
                    int2 mv = T.dm_pv[e2];
                    M_i[(uint)mv.x] += (long)mv.y;
                }}
                for (int e2 = rp0.z; e2 < rp1.z; ++e2) {{
                    int2 dv = T.dd_rv[e2];
                    D_i[(uint)dv.x] += (long)dv.y;
                }}
                if (FC_DO_COUNT && ((SC.do_count & 1L) != 0L))
                    CNT[(ulong)i * (uint)SC.CNT_d1 + (uint)j] += 1;
                for (int e2 = rp0.w; e2 < rp1.w; ++e2) {{
                    uint rq = (uint)T.dr_rule[e2];
{_emit_1lane_rate_eval(ax, has_fn_rules, 'rq', 'an')}
                    ulong ao = CUM_i[rq];
                    if (an != ao) {{
                        CUM_i[rq] = an;
                        CUM_i[R + (rq >> 4)] += (an - ao);
                    }}
                }}
            }}
        }}
        simdgroup_barrier(mem_flags::mem_device);
        n = simd_shuffle(n, (ushort)base);
        full = simd_shuffle(full, (ushort)base);
        ovf = simd_shuffle(ovf, (ushort)base);
        if (full == 2) {{ ev = COUNTFLAG_F; break; }}
        if (full != 0) {{ ev = OVERCAP_F; break; }}"""
    else:
        upd_tail = f"""
        }}
        n = simd_shuffle(n, (ushort)base);
        full = simd_shuffle(full, (ushort)base);
        if (full == 2) {{ ev = COUNTFLAG_F; break; }}
        if (full != 0) {{ ev = OVERCAP_F; break; }}

        int m0 = rp0.y;
        uint nm = (uint)(rp1.y - m0);
        int d0 = rp0.z;
        uint nt = nm + (uint)(rp1.z - d0);
        for (uint x = g; x < nt; x += {G}U) {{
            if (x < nm) {{
                int2 mv = T.dm_pv[m0 + (int)x];
                M_i[(uint)mv.x] += (long)mv.y;
            }} else {{
                int2 dv = T.dd_rv[d0 + (int)(x - nm)];
                D_i[(uint)dv.x] += (long)dv.y;
            }}
        }}
        if (FC_DO_COUNT && g == 0U && ((SC.do_count & 1L) != 0L)) {{
            CNT[(ulong)i * (uint)SC.CNT_d1 + (uint)j] += 1;
        }}{icore_cs_upd}
        simdgroup_barrier(mem_flags::mem_device);

        int dr0 = rp0.w;
        uint ndr = (uint)(rp1.w - dr0);
        for (uint x0 = 0U; x0 < ndr; x0 += {G}U) {{
            uint x = x0 + g;
            bool chg = false;
            uint bq = 0U;
            ulong delta = 0UL;
            if (x < ndr) {{
                uint rq = (uint)T.dr_rule[dr0 + (int)x];
{_emit_1lane_rate_eval(ax, has_fn_rules, 'rq', 'an')}
                ulong ao = CUM_i[rq];
                if (an != ao) {{
                    CUM_i[rq] = an;
                    delta = an - ao;
                    bq = rq >> 4;
                    chg = true;
                }}
            }}
            if (FC_REG_NB > 0L && FC_REG_NB <= {G}L) {{
                if (FC_REG_NB == 1L) {{
                    ulong d_acc = chg ? delta : 0UL;
                    for (uint off = 1U; off < {G}U; off <<= 1) {{
                        d_acc += _shfl_u64(d_acc, (ushort)(base + (g ^ off)));
                    }}
                    if (g == 0U) bs_g += d_acc;
                }} else {{
                    uint dirty = _gbits(chg, base);
                    while (dirty != 0U) {{
                        uint fl = ctz(dirty);
                        uint bq_f = simd_shuffle(bq, (ushort)(base + fl));
                        ulong df = _shfl_u64(delta, (ushort)(base + fl));
                        if (g == bq_f) bs_g += df;
                        dirty &= dirty - 1U;
                    }}
                }}
            }} else {{
                uint dirty = _gbits(chg, base);
                while (dirty != 0U) {{
                    uint fl = ctz(dirty);
                    uint bq_f = simd_shuffle(bq, (ushort)(base + fl));
                    ulong df = _shfl_u64(delta, (ushort)(base + fl));
                    if (g == 0U) CUM_i[R + bq_f] += df;
                    dirty &= dirty - 1U;
                }}
            }}
        }}
        simdgroup_barrier(mem_flags::mem_device);
        {{ uint _oc = _gbits(ovf >= 2, base); if (_gbits(ovf != 0, base) != 0U) ovf = 1; if (_oc != 0U) ovf = 3; }}"""

    return f"""
kernel void k_walk(
    device int* SID [[buffer(0)]],
    device uint* XC [[buffer(1)]],
    device ushort* SLOT [[buffer(2)]],
    device long* M [[buffer(3)]],
    device long* D [[buffer(4)]],
    device ulong* CUM [[buffer(5)]],
    device {bm_t}* BM [[buffer(6)]],
    device int* N [[buffer(7)]],
    device ulong* S [[buffer(8)]],
    device long* EV [[buffer(9)]],
    device ulong* MX [[buffer(10)]],
    device f64_t* TAU [[buffer(11)]],
    device ulong* KM [[buffer(12)]],
    device char* MF [[buffer(13)]],
    device int* CNT [[buffer(14)]],
    device ulong* CS [[buffer(15)]],
    constant NFTablePtrs& T [[buffer(16)]],
    constant NFScalars& SC [[buffer(17)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{{
    uint i_loc = gid / {G}U;
    uint g = gid - i_loc * {G}U;
    uint base = lane - g;
    if ((long)i_loc >= SC.nwalkers) return;
    uint i = i_loc + (uint)SC.w_off;
    if (EV[i] < 0L || f64_le(TAU[i], 0UL)) return;
    f64_t ti = (TAU[i] < SC.CH) ? TAU[i] : SC.CH;

    uint C = (uint)SC.C, R = (uint)SC.R, W = (uint)SC.W;
    uint hmask = (uint)SC.hmask, mm_d1 = (uint)SC.mm_d1;
    uint hcap = (uint)SC.SLOT_d1;
    uint imask = hcap - 1U;
    uint ishift = 64U - (uint)popcount(imask);
    long eb = FC_HAS_BUDGET ? (SC.do_count >> 1) : 0L;
    uint NB = (R + 15U) >> 4;
{ptr_decls}

    ulong s = S[i];
    uint n = (uint)N[i];
    f64_t t = 0UL;
    long ev = 0L;
    ulong mx = 0UL;
    ulong kmiss = 0UL;
    f64_t tmiss = 0xBFF0000000000000UL;
    int ovf = 0;
    ulong bs_g = 0UL;

    if (!FC_SKIP_CUM_INIT) {{
        for (uint rq = g; rq < R; rq += {G}U) {{
{_emit_1lane_rate_eval(ax, has_fn_rules, 'rq', 'an')}
            CUM_i[rq] = an;
        }}
        simdgroup_barrier(mem_flags::mem_device);
        if (FC_REG_NB > 0L && FC_REG_NB <= {G}L) {{
            if (g < (uint)FC_REG_NB) {{
                uint q = g << 4;
                uint qe = (q + 16U < R) ? (q + 16U) : R;
                for (; q < qe; ++q) bs_g += CUM_i[q];
            }}
            {{ uint _oc = _gbits(ovf >= 2, base); if (_gbits(ovf != 0, base) != 0U) ovf = 1; if (_oc != 0U) ovf = 3; }}
        }} else {{
            for (uint b = g; b < NB; b += {G}U) {{
                ulong acc = 0UL;
                uint q = b << 4;
                uint qe = (q + 16U < R) ? (q + 16U) : R;
                for (; q < qe; ++q) acc += CUM_i[q];
                CUM_i[R + b] = acc;
            }}
            {{ uint _oc = _gbits(ovf >= 2, base); if (_gbits(ovf != 0, base) != 0U) ovf = 1; if (_oc != 0U) ovf = 3; }}
            simdgroup_barrier(mem_flags::mem_device);
        }}
    }} else if (FC_REG_NB > 0L && FC_REG_NB <= {G}L) {{
        if (g < (uint)FC_REG_NB) bs_g = CUM_i[R + g];
    }}

    while (true) {{
        ulong s0 = s;
        f64_t t0 = t;
        ulong tot;
        ulong incl_b = 0UL;
        uint wr = 0U;
        if (FC_REG_NB > 0L && FC_REG_NB <= {G}L) {{
            if (FC_REG_NB == 1L) {{
                tot = _shfl_u64(bs_g, (ushort)base);
            }} else {{
                incl_b = bs_g;
                for (uint off = 1U; off < {G}U; off <<= 1) {{
                    ulong o = _shfl_up_u64(incl_b, (ushort)off);
                    uint ow = simd_shuffle_up(wr, (ushort)off);
                    if (g >= off) {{
                        ulong c = incl_b + o;
                        if (c < incl_b) wr = 1U;
                        wr |= ow;
                        incl_b = c;
                    }}
                }}
                tot = _shfl_u64(incl_b, (ushort)(base + {G - 1}U));
                wr = simd_shuffle(wr, (ushort)(base + {G - 1}U));
            }}
        }} else {{
            ulong acc = 0UL;
            for (uint b = g; b < NB; b += {G}U) {{
                ulong c = acc + CUM_i[R + b];
                if (c < acc) wr = 1U;
                acc = c;
            }}
            for (uint off = 1U; off < {G}U; off <<= 1) {{
                ushort peer = (ushort)(base + (g ^ off));
                ulong o = _shfl_u64(acc, peer);
                uint ow = simd_shuffle(wr, peer);
                ulong c = acc + o;
                if (c < acc) wr = 1U;
                wr |= ow;
                acc = c;
            }}
            tot = acc;
        }}
        if (wr != 0U) ovf |= 1;
        if (ovf >= 2) {{ ev = COUNTFLAG_F; break; }}
        if (ovf != 0 || tot >= LIMIT_U) {{ ev = OVERFLOW_F; break; }}
        if (tot == 0UL) break;
        if (tot > mx) mx = tot;

        s += GAMMA_U;
        ulong z1 = _mix64(s);
        float dt = _wait_dt(z1, tot, SC.invs, SC.invs_eff);
        t = f64_add_pos_f32(t, dt);
        if (t > ti) break;

        s += GAMMA_U;
        ulong rr = mulhi(_mix64(s), tot);
        uint bsel;
        if (FC_REG_NB > 0L && FC_REG_NB <= {G}L) {{
            bsel = (uint)FC_REG_NB - 1U;
            if (FC_REG_NB > 1L) {{
                uint hit_b = _gbits((g < (uint)FC_REG_NB - 1U) && (rr < incl_b), base);
                if (hit_b != 0U) {{
                    uint f = ctz(hit_b);
                    rr -= _shfl_u64(incl_b - bs_g, (ushort)(base + f));
                    bsel = f;
                }} else {{
                    rr -= _shfl_u64(incl_b, (ushort)(base + (uint)FC_REG_NB - 2U));
                }}
            }}
        }} else {{
            bsel = NB - 1U;
            for (uint k0 = 0U; k0 < NB - 1U; k0 += {G}U) {{
                uint k = k0 + g;
                ulong v = (k < NB - 1U) ? CUM_i[R + k] : 0UL;
                ulong incl = _gscan_u64(v, g);
                uint hit = _gbits((k < NB - 1U) && (rr < incl), base);
                if (hit != 0U) {{
                    uint f = ctz(hit);
                    rr -= _shfl_u64(incl - v, (ushort)(base + f));
                    bsel = k0 + f;
                    break;
                }}
                rr -= _shfl_u64(incl, (ushort)(base + {G - 1}U));
            }}
        }}
        uint r0 = bsel << 4;
        uint rl = (r0 + 15U < R - 1U) ? (r0 + 15U) : (R - 1U);
        uint r = rl;
        if ({G} == 4) {{
            if (r0 < rl) {{
                uint kb = r0 + (g << 2);
                ulong v0 = 0UL, v1 = 0UL, v2 = 0UL, v3 = 0UL;
                if (kb + 4U <= rl) {{
                    v0 = CUM_i[kb + 0U]; v1 = CUM_i[kb + 1U]; v2 = CUM_i[kb + 2U]; v3 = CUM_i[kb + 3U];
                }} else {{
                    if (kb + 0U < rl) v0 = CUM_i[kb + 0U];
                    if (kb + 1U < rl) v1 = CUM_i[kb + 1U];
                    if (kb + 2U < rl) v2 = CUM_i[kb + 2U];
                    if (kb + 3U < rl) v3 = CUM_i[kb + 3U];
                }}
                ulong tl = (v0 + v1) + (v2 + v3);
                ulong incl = _gscan_u64(tl, g);
                uint hit = _gbits((kb < rl) && (rr < incl), base);
                if (hit != 0U) {{
                    uint f = ctz(hit);
                    rr -= _shfl_u64(incl - tl, (ushort)(base + f));
                    uint qs = 3U;
                    ulong cq = v0;
                    if (rr < cq) qs = 0U;
                    else {{ cq += v1; if (rr < cq) qs = 1U; else {{ cq += v2; if (rr < cq) qs = 2U; }} }}
                    r = r0 + (f << 2) + simd_shuffle(qs, (ushort)(base + f));
                }}
            }}
        }} else if ({G} < 4) {{
            for (uint k0 = r0; k0 < rl; k0 += {4 * G}U) {{
                uint kb = k0 + g * 4U;
                ulong v0 = (kb + 0U < rl) ? CUM_i[kb + 0U] : 0UL;
                ulong v1 = (kb + 1U < rl) ? CUM_i[kb + 1U] : 0UL;
                ulong v2 = (kb + 2U < rl) ? CUM_i[kb + 2U] : 0UL;
                ulong v3 = (kb + 3U < rl) ? CUM_i[kb + 3U] : 0UL;
                ulong tl = (v0 + v1) + (v2 + v3);
                ulong incl = _gscan_u64(tl, g);
                uint hit = _gbits((kb < rl) && (rr < incl), base);
                if (hit != 0U) {{
                    uint f = ctz(hit);
                    rr -= _shfl_u64(incl - tl, (ushort)(base + f));
                    uint qs = 3U;
                    ulong cq = v0;
                    if (rr < cq) qs = 0U;
                    else {{ cq += v1; if (rr < cq) qs = 1U; else {{ cq += v2; if (rr < cq) qs = 2U; }} }}
                    r = k0 + f * 4U + simd_shuffle(qs, (ushort)(base + f));
                    break;
                }}
                rr -= _shfl_u64(incl, (ushort)(base + {G - 1}U));
            }}
        }} else if ({G} == 8) {{
            if (r0 < rl) {{
                uint kb = r0 + (g << 1);
                ulong v0 = (kb + 0U < rl) ? CUM_i[kb + 0U] : 0UL;
                ulong v1 = (kb + 1U < rl) ? CUM_i[kb + 1U] : 0UL;
                ulong tl = v0 + v1;
                ulong incl = _gscan_u64(tl, g);
                uint hit = _gbits((kb < rl) && (rr < incl), base);
                if (hit != 0U) {{
                    uint f = ctz(hit);
                    rr -= _shfl_u64(incl - tl, (ushort)(base + f));
                    uint qs = (rr < v0) ? 0U : 1U;
                    r = r0 + (f << 1) + simd_shuffle(qs, (ushort)(base + f));
                }}
            }}
        }} else {{
            for (uint k0 = r0; k0 < rl; k0 += {G}U) {{
                uint k = k0 + g;
                ulong v = (k < rl) ? CUM_i[k] : 0UL;
                ulong incl = _gscan_u64(v, g);
                uint hit = _gbits((k < rl) && (rr < incl), base);
                if (hit != 0U) {{
                    uint f = ctz(hit);
                    rr -= _shfl_u64(incl - v, (ushort)(base + f));
                    r = k0 + f;
                    break;
                }}
                rr -= _shfl_u64(incl, (ushort)(base + {G - 1}U));
            }}
        }}
        RuleMeta rm_sel = T.r_meta[r];
        int p1 = rm_sel.p1;
        int p2 = rm_sel.p2;
{sp_pick}
        ulong key = ((ulong)r << 54) | ((ulong)sa << 27) | (ulong)sb;
        uint h = (uint)(_mix64(key) & (ulong)hmask);
        HashEntry he;
        while (true) {{
            he = T.H[h];
            if (he.key == key || he.key == EMPTY_U) break;
            h = (h + 1U) & hmask;
        }}
        if (he.key != key) {{
            kmiss = key;
            tmiss = t0;
            s = s0;
            break;
        }}
        int j;
        if (he.tot == 1U) {{
            j = he.e0;
        }} else {{
            int e = he.e0;
            s += GAMMA_U;
            ulong ww = mulhi(_mix64(s), (ulong)he.tot);
            while (ww >= (ulong)T.e_cum[e]) e += 1;
            j = T.e_rx[e];
        }}

        int4 rp0 = T.rx_ptr[j];
        int4 rp1 = T.rx_ptr[j + 1];
        int full = 0;
        simdgroup_barrier(mem_flags::mem_none);
        if (g == 0U) {{
            for (int p = rp0.x; p < rp1.x; ++p) {{
                int2 cv = T.sisv[p];
                uint c = (uint)cv.x;
                int dv = cv.y;{core_slot_upd}
                uint ih = (uint)(((ulong)c * GAMMA_U) >> ishift);
                int sl = -1;
                while (true) {{
                    uint hv = (uint)SLOT_i[ih];
                    if (hv == 0U) break;
                    if ((uint)SID_i[hv - 1U] == c) {{ sl = (int)(hv - 1U); break; }}
                    ih = (ih + 1U) & imask;
                }}
                if (sl < 0) {{
                    if (n >= C) {{ full = 1; break; }}
                    SID_i[n] = (int)c;
                    XC_i[n] = (uint)dv;{bm_set_n}
                    SLOT_i[ih] = (ushort)(n + 1U);
                    n += 1U;
                }} else {{
                    long x = (long)XC_i[sl] + (long)dv;
                    if (x > 4294967295L) {{ full = 2; break; }}   // flag "count" (sweep 1 Dec L3)
                    XC_i[sl] = (uint)x;
                    if (x == 0) {{
                        uint last = n - 1U;{bm_clr_sl}
                        if ((uint)sl != last) {{
                            uint cl = (uint)SID_i[last];
                            SID_i[sl] = (int)cl;
                            XC_i[sl] = XC_i[last];
                            uint ih2 = (uint)(((ulong)cl * GAMMA_U) >> ishift);
                            while ((uint)SLOT_i[ih2] != last + 1U) ih2 = (ih2 + 1U) & imask;
                            SLOT_i[ih2] = (ushort)(sl + 1);{bm_move}
                        }}
                        uint ig = ih;
                        while (true) {{
                            ig = (ig + 1U) & imask;
                            uint hv = (uint)SLOT_i[ig];
                            if (hv == 0U) break;
                            uint kk = (uint)(((ulong)(uint)SID_i[hv - 1U] * GAMMA_U) >> ishift);
                            if (((ig - kk) & imask) >= ((ig - ih) & imask)) {{
                                SLOT_i[ih] = (ushort)hv;
                                ih = ig;
                            }}
                        }}
                        SLOT_i[ih] = 0;
                        n = last;
                    }}
                }}
            }}
{upd_tail}
        ev += 1L;
        if (FC_HAS_BUDGET && ev >= eb) {{
            kmiss = BUDGET_U;
            tmiss = t;
            break;
        }}
    }}

    uint need_bs_save = 0U;
    if (g == 0U) {{
        S[i] = s;
        N[i] = (int)n;
        if (mx > MX[i]) MX[i] = mx;
        MF[i] = 0;
        if (ev < 0L) {{
            EV[i] = ev;
        }} else {{
            EV[i] += ev;
            f64_t tau_new;
            if ((tmiss & F64_SIGN) == 0UL) {{
                if (kmiss != BUDGET_U) {{
                    KM[i] = kmiss;
                    MF[i] = 1;
                }}
                tau_new = f64_sub(TAU[i], tmiss);
            }} else {{
                tau_new = f64_sub(TAU[i], ti);
            }}
            TAU[i] = tau_new;
            need_bs_save = !f64_le(tau_new, 0UL) ? 1U : 0U;
        }}
    }}
    if (FC_REG_NB > 0L && FC_REG_NB <= {G}L) {{
        need_bs_save = simd_shuffle(need_bs_save, (ushort)base);
        if (need_bs_save != 0U && g < (uint)FC_REG_NB) {{
            CUM_i[R + g] = bs_g;
        }}
    }}
}}
"""


# ---------------------------------------------------------------------------
# Compiled MetalKernel caches (1-lane & cooperative)
# ---------------------------------------------------------------------------

_METAL_CACHE: dict = {}


def metal_kernels_1lane(rm, rules="generated", species="scan", update="net", state="lean",
                        hc=0, layout="aos", core=0, mm_dtype=np.uint8):
    """Compile (or return cached) `(k_init, k_walk_base)` MetalKernels for 1-lane resumable NF."""
    fn_laws = rk._fn_of(rm, rules, layout)
    has_fn_rules = bool(fn_laws is not None and fn_laws.laws)
    mm_msl = "uchar" if np.dtype(mm_dtype) == np.uint8 else "ushort"
    fn_src_key = fn_laws.source() if has_fn_rules else ""
    gen_key = (rm.R, rm.P, rm.p1.tobytes(), rm.p2.tobytes(), rm.half.tobytes(), rm.shift.tobytes(),
               rm.K.tobytes(), rm.L.tobytes()) if rules == "generated" else ()
    cache_key = ("1lane_v2", rules, species, layout, int(core), mm_msl, fn_src_key, gen_key)
    if cache_key in _METAL_CACHE:
        return _METAL_CACHE[cache_key]

    fn_msl = _emit_fn_laws_msl(fn_laws) if has_fn_rules else ""
    msl = (
        "#include <metal_stdlib>\n#pragma clang fp contract(off)\nusing namespace metal;\n\n"
        + _f64_msl.F64_CLOCK_MSL
        + (_f64_msl.F64_MATH_MSL if has_fn_rules else "")
        + _struct_defs_msl(mm_msl)
        + _AGX_COMMON_MSL
        + fn_msl
        + _emit_k_init_msl(layout, core)
        + _emit_1lane_k_walk_msl(rm, rules, species, layout, core, mm_msl, has_fn_rules)
    )

    k_init = _metal.MetalKernel(msl, "k_init", _init_sig(core))
    k_walk = _metal.MetalKernel(msl, "k_walk", _walk_sig(core))
    _METAL_CACHE[cache_key] = (k_init, k_walk)
    return k_init, k_walk


def metal_kernels_1lane_slab(rm, C: int, hc: int, rules="generated", species="scan", mm_dtype=np.uint8):
    """Compile (or return cached) `(k_init_slab, k_walk_slab, k_unpack_slab, tile_stride, slab_offs)`
    for compile-time-constant-offset single-slab AoSoA-32 (+ u8 SLOT when C <= 254)."""
    mm_msl = "uchar" if np.dtype(mm_dtype) == np.uint8 else "ushort"
    use_u8_slot = int(C) <= 254
    slot_t = "uchar" if use_u8_slot else "ushort"
    nc = rk.cum_columns(rules, rm.R) if rules in ("incr", "table") else 0
    W = ((int(C) + 63) >> 6) if species == "bitmap" else 0
    bm_cols = int(rm.P) * W if species == "bitmap" else 0
    tile_stride, slab_offs = _compute_slab_layout(C, hc, rm.P, rm.R, nc, bm_cols, use_u8_slot=use_u8_slot)
    gen_key = (rm.R, rm.P, rm.p1.tobytes(), rm.p2.tobytes(), rm.half.tobytes(), rm.shift.tobytes(),
               rm.K.tobytes(), rm.L.tobytes()) if rules == "generated" else ()
    cache_key = ("1lane_slab_v3", rules, species, mm_msl, slot_t, tile_stride,
                 tuple(sorted(slab_offs.items())), gen_key)
    if cache_key in _METAL_CACHE:
        return _METAL_CACHE[cache_key]

    slab_cfg = (tile_stride, slab_offs, slot_t)
    msl = (
        "#include <metal_stdlib>\n#pragma clang fp contract(off)\nusing namespace metal;\n\n"
        + _f64_msl.F64_CLOCK_MSL
        + _struct_defs_msl(mm_msl)
        + _AGX_COMMON_MSL
        + _emit_slab_k_init_msl(tile_stride, slab_offs, slot_t=slot_t)
        + _emit_1lane_k_walk_msl(rm, rules, species, "aos", 0, mm_msl, False, slab_cfg=slab_cfg)
    )
    k_init = _metal.MetalKernel(msl, "k_init_slab", _slab_init_sig())
    k_walk = _metal.MetalKernel(msl, "k_walk_slab", _slab_walk_sig())
    k_unpack = _metal.MetalKernel(msl, "k_unpack_slab", _slab_unpack_sig())
    val = (k_init, k_walk, k_unpack, tile_stride, slab_offs)
    _METAL_CACHE[cache_key] = val
    return val


def metal_kernels_coop(lm, G: int, hc: int, species="scan", update="split",
                       unroll=4, scan="lane", core=0, mm_dtype=np.uint8):
    """Compile (or return cached) `(k_init, k_walk_base)` MetalKernels for G-lane cooperative NF."""
    if G not in (2, 4, 8, 16, 32):
        raise ValueError("lanes per walker: 2, 4, 8, 16 or 32")
    fn_laws = getattr(lm, "fn", None)
    has_fn_rules = bool(fn_laws is not None and fn_laws.laws)
    mm_msl = "uchar" if np.dtype(mm_dtype) == np.uint8 else "ushort"
    unroll_eff = unroll if species == "scan" else 1
    fn_src_key = fn_laws.source() if has_fn_rules else ""
    cache_key = ("coop_v2", int(G), species, update, int(unroll_eff), scan, int(core), mm_msl, fn_src_key)
    if cache_key in _METAL_CACHE:
        return _METAL_CACHE[cache_key]

    k_init, _ = metal_kernels_1lane(lm, "incr", "scan", "net", "lean", hc, "aos", core=core, mm_dtype=mm_dtype)
    fn_msl = _emit_fn_laws_msl(fn_laws) if has_fn_rules else ""
    msl = (
        "#include <metal_stdlib>\n#pragma clang fp contract(off)\nusing namespace metal;\n\n"
        + _f64_msl.F64_CLOCK_MSL
        + (_f64_msl.F64_MATH_MSL if has_fn_rules else "")
        + _struct_defs_msl(mm_msl)
        + _AGX_COMMON_MSL
        + _coop_simd_helpers_msl(G)
        + fn_msl
        + _emit_coop_k_walk_msl(G, species, update, unroll_eff, scan, core, mm_msl, has_fn_rules)
    )

    k_walk = _metal.MetalKernel(msl, "k_walk", _walk_sig(core))
    _METAL_CACHE[cache_key] = (k_init, k_walk)
    return k_init, k_walk


# ---------------------------------------------------------------------------
# Dense core & indexed core initialization kernels on Metal (using NFTablePtrs)
# ---------------------------------------------------------------------------

_AUX_CACHE: dict = {}


def metal_core_add_kernel() -> _metal.MetalKernel:
    """Metal dense-core initializer (reads sig_ptr..dg_w from NFTablePtrs, scalars from NFScalars)."""
    if "core_add_v2" not in _AUX_CACHE:
        src = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "typedef ulong f64_t;\n"
            + _struct_defs_msl("uchar")
            + """
kernel void core_add(
    device uint* CC [[buffer(0)]],
    device long* M [[buffer(1)]],
    device long* D [[buffer(2)]],
    constant NFTablePtrs& T [[buffer(3)]],
    constant NFScalars& SC [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint i = gid;
    if ((long)i >= SC.nwalkers) return;
    uint DC = (uint)SC.W;
    device long* M_i = M + (ulong)i * (uint)SC.M_d1;
    device long* D_i = D + (ulong)i * (uint)SC.D_d1;
    device uint* CC_i = CC + (ulong)i * DC;
    for (uint c = 0U; c < DC; ++c) {
        long x = (long)CC_i[c];
        if (x != 0L) {
            for (int e = T.sig_ptr[c]; e < T.sig_ptr[c + 1U]; ++e) {
                M_i[(uint)T.sig_pat[e]] += x * (long)T.sig_m[e];
            }
            for (int e = T.dg_ptr[c]; e < T.dg_ptr[c + 1U]; ++e) {
                D_i[(uint)T.dg_rule[e]] += x * (long)T.dg_w[e];
            }
        }
    }
}
"""
        )
        sig = [
            ("CC", "array", "uint", "I"),
            ("M", "array", "long", "q"),
            ("D", "array", "long", "q"),
            ("T", "array", "ulong", "Q"),
            ("SC", "array", "uchar", "B"),
        ]
        _AUX_CACHE["core_add_v2"] = _metal.MetalKernel(src, "core_add", sig)
    return _AUX_CACHE["core_add_v2"]


def metal_icore_sums_kernel() -> _metal.MetalKernel:
    """Metal indexed-core chunk sums initializer (reads pc/pk from NFTablePtrs, scalars from NFScalars)."""
    if "icore_sums_v2" not in _AUX_CACHE:
        src = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "typedef ulong f64_t;\n"
            + _struct_defs_msl("uchar")
            + """
kernel void icore_sums(
    device uint* CC [[buffer(0)]],
    device ulong* CS [[buffer(1)]],
    constant NFTablePtrs& T [[buffer(2)]],
    constant NFScalars& SC [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint i = gid;
    if ((long)i >= SC.nwalkers) return;
    uint DC = (uint)SC.W, P = (uint)SC.P;
    device uint* CC_i = CC + (ulong)i * DC;
    device ulong* CS_i = CS + (ulong)i * (uint)SC.CS_d1;
    for (uint p = 0U; p < P; ++p) {
        long e0 = T.pc_ptr[p];
        long e_end = T.pc_ptr[p + 1U];
        long k0 = T.pk_ptr[p];
        long k1 = T.pk_ptr[p + 1U];
        for (long k = k0; k < k1; ++k) {
            long a = e0 + (k - k0) * 32L;
            long b = a + 32L;
            if (b > e_end) b = e_end;
            ulong acc = 0UL;
            for (long e = a; e < b; ++e) {
                acc += (ulong)CC_i[(uint)T.pc_c[e]] * (ulong)T.pc_m[e];
            }
            CS_i[(uint)k] = acc;
        }
    }
}
"""
        )
        sig = [
            ("CC", "array", "uint", "I"),
            ("CS", "array", "ulong", "Q"),
            ("T", "array", "ulong", "Q"),
            ("SC", "array", "uchar", "B"),
        ]
        _AUX_CACHE["icore_sums_v2"] = _metal.MetalKernel(src, "icore_sums", sig)
    return _AUX_CACHE["icore_sums_v2"]
