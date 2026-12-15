"""Apple Silicon Metal specialized MSL emitter and kernel pair for GpuEngine5 (compact).

Produces 100.00% walker-for-walker CPU-identical trajectories (0 mismatches vs CpuEngine5)
while combining Apple Silicon Metal-intrinsic optimizations:
  1. Apple AGX bit-exact arithmetic:
     - Packed `constant int2 _NLOG_CN[64]` + 32-bit `_nlog_rawE` + `_u35_to_f32`
       + `_u64_to_f32_lt62` + `_f32_clock_ticks` (0 mismatches vs CPU)
     - Combined `clkscale_eff = float32(clkscale * 2^-30 / invs)` with exact fallback
     - Zero-extending `(ulong)(uint)` counts/magnitudes for native 64x32 AGX multiplies
  2. Compact read-only tables & Phase-2 dispatch:
     - Pruned, narrowed (`ushort`/`short`), and packed `_Stoich { ushort s; short v; }` tables
     - Eliminates `ru_owner` and `ru_ob` bloat via `bo[ob]` lookup + `ru_mask` bit-scan
     - For large-owner networks (`nown > 64` or `nru > 262144`, e.g. fceri_gamma), uses the
       species-indexed 2-level bitmap `ps_b/pw_m/tK` (~250 KB instead of 15+ MB `ru_*`),
       shrinking `tbl` ~9.5x and touching only present owners
  3. Vectorized selection & register-cached firing:
     - 128-byte-aligned `ulong4` vector loads for `G` (16-slot block = 4 vector loads) and `S1`
     - Zero `S1` traffic when `nb == 1` (`C <= 1 << blk`)
     - Binary search on `suC` with single-reaction fast path (`lo == hi`) and single-reaction
       pair fast path (`e_s + 1 == e_e`)
     - Register-cached Phase 1 -> Phase 3 (`chg_c`, `chg_sl`, `chg_after`, `chg_app`) eliminating
       redundant `si`/`sv`/`SLOT`/`X` loads, plus `if (any_zero)` guard skipping Phase 4 on ~95%+ events
     - `psum` in register (`nsw == 1`), `opmask` in register (`nown <= 64`), `B` in registers (`nown <= 8`)
     - Hardware `ctz` bit-scanning and `uint4` vectorized `SLOT` zeroing in `k_init`
  4. Single-CB fusion (`launch_init_and_walk`, `launch_tiled_segment`) & `[[function_constant(0)]]` for `do_count`.
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
import struct
import threading
import numpy as np

from . import _metal
from ._backend import GpuKernelPair, MetalSortWorkspace, build_metal_sort_ops
from ._py2msl import F64, I64, Transpiler, clock_scale, clock_threshold, soft_f64_dmath_msl
from .nf import _f64_msl


_COMPACT_CACHE: dict = {}
_COMPACT_CACHE_LOCK = threading.Lock()


def _narrow_array(arr: np.ndarray, allow_unsigned: bool = True) -> tuple[np.ndarray, str]:
    a = np.ascontiguousarray(arr)
    if a.size == 0 or a.dtype not in (np.int32, np.int64, np.uint16, np.uint32):
        return a, _metal.msl_type_of(a.dtype)
    mn = int(a.min())
    mx = int(a.max())
    if allow_unsigned and mn >= 0 and mx <= 65535:
        return np.ascontiguousarray(a, dtype=np.uint16), "ushort"
    if mn >= -32768 and mx <= 32767:
        return np.ascontiguousarray(a, dtype=np.int16), "short"
    if allow_unsigned and mn >= 0 and mx <= 0xFFFFFFFF:
        return np.ascontiguousarray(a, dtype=np.uint32), "uint"
    if mn >= -(1 << 31) and mx <= (1 << 31) - 1:
        return np.ascontiguousarray(a, dtype=np.int32), "int"
    return a, _metal.msl_type_of(a.dtype)


def _compute_clkscale_eff(clkscale: float, invs: float) -> float:
    with np.errstate(over="ignore", under="ignore"):
        val64 = float(clkscale) * (2.0 ** -30) / float(invs)
        val32 = float(np.float32(val64))
    tiny32 = float(np.finfo(np.float32).tiny)
    if np.isfinite(val32) and val32 >= tiny32 and val32 == val64:
        return val32
    return 0.0


def _build_compact_tables(L, static_dict: dict[str, np.ndarray], extra_dict: dict[str, np.ndarray],
                          p2_mode: str, has_homo: bool, has_pair: bool, has_one: bool,
                          has_z: bool, has_gen: bool, has_grp: bool,
                          has_fn: bool = False, has_obs: bool = False,
                          use_fast_binit: bool = False) -> tuple[bytes, dict[str, int], dict[str, str], bool]:
    """Pack pruned and narrowed read-only tables for compact Metal kernel."""
    raw = {k: np.ascontiguousarray(v) for k, v in static_dict.items()}
    raw.update({k: np.ascontiguousarray(v) for k, v in extra_dict.items()})
    if has_fn:
        raw["FT"] = np.ascontiguousarray(raw["FT"], np.uint64)
    if has_z:
        raw["zC"] = np.ascontiguousarray(L.zC)
    # Include species-indexed reverse-bitmap tables from L when needed for own_bitmap mode
    if has_pair and p2_mode == "own_bitmap":
        raw["ps_b"] = np.ascontiguousarray(L.ps_b)
        raw["ps_r"] = np.ascontiguousarray(L.ps_r)
        raw["pw_m"] = np.ascontiguousarray(L.pw_m)
        raw["pw_r"] = np.ascontiguousarray(L.pw_r)
    if has_pair and len(L.bo) > 0:
        raw["bo"] = np.ascontiguousarray(L.bo, np.int32)
    else:
        raw["bo"] = np.zeros(1, np.int32)

    if has_pair and p2_mode == "own_obmap":
        nown = max(1, len(L.bo))
        n_omw = (nown + 63) >> 6
        ns = int(L.ns)
        b = np.ascontiguousarray(L.PRTB, dtype="<u8")
        bits = np.unpackbits(b.view(np.uint8).reshape(b.shape[0], -1), axis=1, bitorder="little")[:, :ns]
        rr, cc_own = np.nonzero(bits)
        tp = np.asarray(L.tp, np.int64)
        bs_a = np.asarray(L.bs, np.int32)
        ob_all = bs_a[cc_own].astype(np.int64)
        po_m = np.zeros((ns, n_omw), np.uint64)
        if len(rr):
            np.bitwise_or.at(po_m, (rr, ob_all >> 6), np.uint64(1) << (ob_all & 63).astype(np.uint64))
        po_r = np.zeros((ns, n_omw), np.int32)
        po_r[:, 0] = tp[:-1]
        if n_omw > 1:
            cnt = np.zeros((ns, n_omw), np.int32)
            for ow in range(n_omw - 1):
                v = po_m[:, ow].copy()
                c_ = np.zeros(ns, np.int32)
                while v.any():
                    c_ += (v & np.uint64(1)).astype(np.int32)
                    v >>= np.uint64(1)
                cnt[:, ow] = c_
            po_r[:, 1:] = tp[:-1, None] + np.cumsum(cnt[:, :-1], axis=1)
        raw["po_m"] = np.ascontiguousarray(po_m.ravel(), np.uint64)
        raw["po_r"] = np.ascontiguousarray(po_r.ravel(), np.int32)

    if has_pair and p2_mode == "own_mask_mw":
        nown = max(1, len(L.bo))
        n_omw = (nown + 63) >> 6
        nr = int(L.m.nr)
        ru_ptr = np.asarray(raw["ru_ptr"], np.int64)
        ru_ob = np.asarray(raw["ru_ob"], np.int64)
        ru_mask_mw = np.zeros((max(nr, 1), n_omw), np.uint64)
        nru = int(ru_ptr[-1]) if len(ru_ptr) > 1 else 0
        if nru > 0:
            gq_all = np.repeat(np.arange(nr, dtype=np.int64), np.diff(ru_ptr))
            uob_all = ru_ob[:nru]
            np.bitwise_or.at(ru_mask_mw, (gq_all, uob_all >> 6), np.uint64(1) << (uob_all & 63).astype(np.uint64))
        raw["ru_mask_mw"] = np.ascontiguousarray(ru_mask_mw.ravel(), np.uint64)

    si = raw["si"]
    sv = raw["sv"]
    pack_siv = bool(
        L.ns <= 65535 and si.size == sv.size
        and (sv.size == 0 or (int(sv.min()) >= -32768 and int(sv.max()) <= 32767))
    )

    needed: list[str] = ["Uc", "su_ptr", "su_q", "suC", "sp"]
    if not pack_siv:
        needed += ["si", "sv"]
    if has_one:
        needed.append("gc_one")
    if has_homo:
        needed += ["Hc", "sh_ptr", "sh_q", "sh_K"]
    if has_pair:
        needed += ["op", "pK", "prs", "rq", "rK", "op_partner", "os_b", "os_r", "ow_m", "ow_r"]
        if p2_mode in ("own_always", "own_mask", "own_mask_mw", "own_present", "own_bitmap", "own_obmap"):
            needed += ["bs", "tK", "bo"]
            if not use_fast_binit:
                needed += ["tp", "tp_ob"]
        if p2_mode == "own_always":
            needed += ["ru_ptr", "ru_ob", "ru_delta", "rc_ptr", "rc_ob", "rc_delta"]
        elif p2_mode == "own_mask":
            # ru_owner and ru_ob are dropped: bit position IS ob, bo[ob] IS owner!
            needed += ["ru_ptr", "ru_mask", "ru_delta", "rc_ptr", "rc_ob", "rc_delta", "rc_odv"]
        elif p2_mode == "own_mask_mw":
            needed += ["ru_ptr", "ru_mask_mw", "ru_delta", "rc_ptr", "rc_ob", "rc_delta", "rc_odv"]
        elif p2_mode == "own_present":
            needed += ["ru_ptr", "ru_ob", "ru_delta", "rc_ptr", "rc_ob", "rc_delta", "rc_odv"]
        elif p2_mode == "own_bitmap":
            needed += ["ps_b", "ps_r", "pw_m", "pw_r"]
        elif p2_mode == "own_obmap":
            needed += ["po_m", "po_r"]
        else:  # slot
            needed += ["ru_ptr", "ru_owner", "ru_delta", "rc_ptr", "rc_owner", "rc_delta", "rc_odv"]
    if has_z:
        needed += ["zq", "zC"]
    if has_gen:
        needed += ["gq", "sg_ptr", "sg_idx", "rp", "ri", "ggrp"]
    if has_grp:
        needed += ["gp_ptr", "gp_idx", "grp_K"]
    if has_fn:
        needed += ["grp_fn"]
        if has_obs:
            needed += ["FT", "ft_off", "ft_len", "ft_obs", "ft_len2", "ft_obs2"]
            needed += ["so_ptr", "so_idx", "so_w", "sf_ptr", "sf_idx", "rnet"]

    # Deduplicate while preserving order
    seen: set[str] = set()
    uniq_needed: list[str] = []
    for nm in needed:
        if nm not in seen:
            seen.add(nm)
            uniq_needed.append(nm)

    narrow_unsigned = {
        "su_ptr", "su_q", "sh_ptr", "sh_q", "op", "prs", "rq", "os_r", "ow_r",
        "ps_r", "pw_r", "po_r", "tp", "tp_ob", "op_partner", "bo", "zq", "gq",
        "sg_ptr", "sg_idx", "rp", "ri", "ggrp", "gp_ptr", "gp_idx",
        "ru_ptr", "ru_owner", "ru_ob", "rc_ptr", "rc_owner", "rc_ob",
        "ft_off", "ft_len", "ft_len2", "so_ptr", "so_idx", "sf_ptr", "sf_idx", "rnet",
    }
    narrow_signed = {"bs", "gc_one", "si", "sv", "rc_odv", "grp_fn", "ft_obs", "ft_obs2", "so_w"}

    blob = bytearray()
    t_off: dict[str, int] = {}
    tbl_types: dict[str, str] = {}

    if pack_siv:
        siv_dt = np.dtype([("s", "<u2"), ("v", "<i2")])
        siv = np.empty(si.size, dtype=siv_dt)
        siv["s"] = si.astype(np.uint16)
        siv["v"] = sv.astype(np.int16)
        t_off["siv"] = 0
        tbl_types["siv"] = "_Stoich"
        blob += siv.tobytes()

    for nm in uniq_needed:
        a = raw[nm]
        if nm in narrow_unsigned:
            a, mtype = _narrow_array(a, allow_unsigned=True)
        elif nm in narrow_signed:
            a, mtype = _narrow_array(a, allow_unsigned=False)
        else:
            mtype = _metal.msl_type_of(a.dtype)
        while len(blob) % 8:
            blob.append(0)
        t_off[nm] = len(blob)
        tbl_types[nm] = mtype
        blob += a.tobytes()

    if not blob:
        blob.extend(b"\x00" * 8)
    return bytes(blob), t_off, tbl_types, pack_siv


def _emit_compact_fn_helpers(
    m, nobs: int, has_obs: bool, use_scalar_obs: bool, use_reg_obs: bool, obs_tr: bool,
    fscale: float, tbl_qual: str, tbl_types: dict[str, str],
) -> tuple[str, str, str, str]:
    """Emit exact IEEE-754 Soft-FP64 `fval_u64_fn` and `factor_fn` for functional rate laws.

    Returns (msl_code, obs_call_args, factor_tbl_args, flim_bits_lit).
    """
    fscale_bits = _f64_msl.f64_bits(float(fscale))
    flim_bits = _f64_msl.f64_bits(4.0e18)
    half_bits = _f64_msl.f64_bits(0.5)

    def _scalar_obs_read(o_expr: str) -> str:
        if nobs == 1:
            return "obs_0"
        expr = f"obs_{nobs - 1}"
        for oi in range(nobs - 2, -1, -1):
            expr = f"(((int)({o_expr}) == {oi}) ? obs_{oi} : {expr})"
        return expr

    if has_obs:
        if use_scalar_obs:
            obs_params = "".join(f", long obs_{oi}" for oi in range(nobs))
            obs_args = "".join(f", obs_{oi}" for oi in range(nobs))
            obs_read = lambda o: f"obs_{o}" if isinstance(o, int) else _scalar_obs_read(o)
        elif use_reg_obs:
            obs_params = ", thread const long* obs_r"
            obs_args = ", obs_r"
            obs_read = lambda o: f"obs_r[{o}]"
        elif obs_tr:
            obs_params = ", const device long* OBS, uint nw, uint wid"
            obs_args = ", OBS, nw, wid"
            obs_read = lambda o: f"OBS[(ulong)(uint)({o}) * (ulong)nw + (ulong)wid]"
        else:
            obs_params = ", const device long* OBS_row"
            obs_args = ", OBS_row"
            obs_read = lambda o: f"OBS_row[{o}]"
    else:
        obs_params = ""
        obs_args = ""
        obs_read = lambda o: "0L"

    used_dmath: set[str] = set()

    def _py_lines_to_msl(py_lines: list[str], need_o: list[int]) -> list[str]:
        tree = ast.parse("\n".join(py_lines))
        tp = Transpiler(
            {"math": math, "F": np.float32, "T": np.float64, "NAN": math.nan, "INF": math.inf},
            {}, float_type=F64, soft_f64=True,
        )
        types = {f"_obs_{o}": I64 for o in need_o}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id not in types and node.id not in ("math", "float", "min", "max", "abs", "NAN", "INF"):
                    types[node.id] = F64
        out_l: list[str] = []
        for stmt in tree.body:
            tp._emit_stmt(stmt, types, out_l, indent=0, declared=set(types.keys()))
        used_dmath.update(tp._soft_f64_dmath)
        return out_l

    nfn = int(getattr(m, "nfn", 0))
    cases: list[str] = []
    for k in range(nfn):
        need_o = sorted(m.fn_obs[k]) if has_obs else []
        py_lines = m.rate_code([k], lambda o: f"float(_obs_{o})")
        msl_lines = _py_lines_to_msl(py_lines, need_o)
        vars_needed = sorted({
            ln.split("=")[0].strip()
            for ln in msl_lines
            if "=" in ln and ln.split("=")[0].strip().isidentifier()
        })
        c_lines = [f"    case {k}: {{"]
        for o in need_o:
            c_lines.append(f"        long _obs_{o} = {obs_read(o)};")
        if vars_needed:
            c_lines.append("        f64_t " + ", ".join(vars_needed) + ";")
        for ln in msl_lines:
            c_lines.append("        " + ln)
        c_lines.append(f"        val = g{k};")
        c_lines.append("        break;")
        c_lines.append("    }")
        cases.append("\n".join(c_lines))

    fval_u64_msl = f"""
static __attribute__((noinline)) ulong fval_u64_fn(int f{obs_params}) {{
    f64_t val = 0UL;
    switch (f) {{
{chr(10).join(cases)}
    default:
        return 0UL;
    }}
    f64_t v = f64_mul(val, {fscale_bits});
    if (!f64_gt(v, 0UL)) return 0UL;
    if (f64_ge(v, {flim_bits})) return 0x4000000000000000UL;
    return f64_to_u64(f64_add(v, {half_bits}));
}}
"""

    grp_fn_t = tbl_types["grp_fn"]
    if has_obs:
        ft_off_t = tbl_types["ft_off"]
        ft_len_t = tbl_types["ft_len"]
        ft_obs_t = tbl_types["ft_obs"]
        ft_len2_t = tbl_types["ft_len2"]
        ft_obs2_t = tbl_types["ft_obs2"]
        factor_tbl_params = (
            f"{tbl_qual} {grp_fn_t}* grp_fn, {tbl_qual} ulong* grp_K, "
            f"{tbl_qual} ulong* FT, {tbl_qual} {ft_off_t}* ft_off, {tbl_qual} {ft_len_t}* ft_len, "
            f"{tbl_qual} {ft_obs_t}* ft_obs, {tbl_qual} {ft_len2_t}* ft_len2, {tbl_qual} {ft_obs2_t}* ft_obs2"
        )
        factor_tbl_args = "grp_fn, grp_K, FT, ft_off, ft_len, ft_obs, ft_len2, ft_obs2"
        factor_msl = f"""
static inline ulong factor_fn(int k{obs_params}, {factor_tbl_params}) {{
    int f = (int)grp_fn[k];
    if (f < 0) return grp_K[k];
    int o = (int)ft_obs[f];
    if (o >= 0) {{
        long q = {obs_read("o")};
        if (q >= 0L && q < (long)ft_len[f]) {{
            int o2 = (int)ft_obs2[f];
            if (o2 < 0) {{
                return FT[(ulong)ft_off[f] + (ulong)q];
            }}
            long q2 = {obs_read("o2")};
            if (q2 >= 0L && q2 < (long)ft_len2[f]) {{
                return FT[(ulong)ft_off[f] + (ulong)q * (ulong)(uint)ft_len2[f] + (ulong)q2];
            }}
        }}
    }}
    return fval_u64_fn(f{obs_args});
}}
"""
    else:
        factor_tbl_params = f"{tbl_qual} {grp_fn_t}* grp_fn, {tbl_qual} ulong* grp_K"
        factor_tbl_args = "grp_fn, grp_K"
        factor_msl = f"""
static inline ulong factor_fn(int k, {factor_tbl_params}) {{
    int f = (int)grp_fn[k];
    if (f < 0) return grp_K[k];
    return fval_u64_fn(f);
}}
"""

    dmath_code = soft_f64_dmath_msl(used_dmath)
    code = _f64_msl.F64_CLOCK_MSL + "\n" + _f64_msl.F64_MATH_MSL + "\n" + dmath_code + "\n" + fval_u64_msl + "\n" + factor_msl
    return code, obs_args, factor_tbl_args, flim_bits


def _emit_compact_msl(
    L, C: int, blk: int, nown: int, p2_mode: str, tr: set[str],
    w_G: int, w_B: int, w_S1: int, w_SLOT: int, w_P: int,
    slot_msl_t: str, sid_msl_t: str,
    t_off: dict[str, int], tbl_types: dict[str, str], pack_siv: bool,
    has_homo: bool, has_pair: bool, has_one: bool, has_z: bool, has_gen: bool, has_grp: bool,
    clock_mode: str, nlog_c: np.ndarray, nlog_n: np.ndarray,
    invs_f32: float, zc_val: int, tbl_qual: str = "const device",
    has_fn: bool = False, has_obs: bool = False, fscale: float = 1.0,
) -> tuple[str, list[str], list[str]]:
    m = L.m
    ns = int(L.ns)
    nr = int(m.nr)
    nwords = int(L.nwords)
    nsw = int(L.nsw)
    nz = int(L.nz)
    ngen = int(L.ngen)
    ngrp = int(L.ngrp)
    nobs = int(L.nobs)
    bsize = 1 << blk
    nb = C >> blk

    b_own = p2_mode in ("own_always", "own_mask", "own_mask_mw", "own_present", "own_bitmap", "own_obmap")
    use_psum_reg = has_pair and (nsw == 1)
    use_opmask_reg = has_pair and (p2_mode == "own_mask")
    use_opmask_mw = has_pair and (p2_mode == "own_mask_mw")
    use_obmap = has_pair and (p2_mode == "own_obmap")
    n_omw = (nown + 63) >> 6 if (use_opmask_mw or use_obmap) else 1
    use_reg_b = has_pair and b_own and ("B" not in tr) and (nown <= 8) and (p2_mode not in ("own_bitmap", "own_obmap"))
    use_scalar_obs = has_obs and (nobs <= 4)
    use_reg_obs = has_obs and (not use_scalar_obs) and (nobs <= 8)
    use_reg_fks = has_grp and (ngrp <= 8)
    use_reg_gen = has_gen and (ngen <= 8)
    has_own_group = bool(L.Uc.any() or has_homo or has_pair)
    use_fast_binit = (
        has_pair and b_own and (p2_mode != "own_always")
        and (os.environ.get("EZG_COMPACT_FAST_BINIT", "1") != "0")
    )
    use_vec4_g = ("G" not in tr) and (w_G % 4 == 0) and (bsize % 4 == 0)
    use_vec4_s1 = ("S1" not in tr) and (nb > 1) and (w_S1 % 4 == 0) and (w_S1 >= ((nb + 3) // 4) * 4)
    use_skip_s1 = (nb == 1)

    max_chg = int(np.diff(m.sp).max()) if nr > 0 else 0
    uniq_chg = True
    for q in range(nr):
        s_slice = m.si[m.sp[q]:m.sp[q + 1]]
        if len(s_slice) != len(set(int(x) for x in s_slice)):
            uniq_chg = False
            break
    use_chg_cache = uniq_chg and (0 < max_chg <= 8)

    # Element access helpers (handles both row-major and SoA transposed layouts seamlessly!)
    def A_at(nm: str, idx: str, width: int) -> str:
        if nm in tr:
            return f"{nm}[(ulong)(uint)({idx}) * (ulong)nw + (ulong)wid]"
        return f"{nm}_row[{idx}]"

    G_at = lambda x: A_at("G", x, w_G)
    B_at = lambda x: A_at("B", x, w_B)
    X_at = lambda x: A_at("X", x, C)
    SID_at = lambda x: A_at("SID", x, C)
    S1_at = lambda x: A_at("S1", x, w_S1)
    SLOT_at = lambda x: A_at("SLOT", x, w_SLOT)
    P_at = lambda x: A_at("P", x, w_P)
    GEN_at = lambda x: A_at("GEN", x, max(ngen, 1))
    OBS_at = lambda x: A_at("OBS", x, max(nobs, 1))
    FKS_at = lambda x: A_at("FKS", x, 2 * max(ngrp, 1))

    # In k_walk, GEN/OBS/FKS can live in local register arrays when small!
    GEN_w = (lambda x: f"gen_r[{x}]") if use_reg_gen else GEN_at
    OBS_w = (lambda x: f"obs_r[{x}]") if use_reg_obs else OBS_at
    FKS_w = (lambda x: f"fks_r[{x}]") if use_reg_fks else FKS_at

    def read_b(ob_expr: str) -> str:
        if use_reg_b:
            if nown == 1:
                return "b_reg_0"
            expr = f"b_reg_{nown - 1}"
            for bi in range(nown - 2, -1, -1):
                expr = f"(((int)({ob_expr}) == {bi}) ? b_reg_{bi} : {expr})"
            return expr
        return B_at(ob_expr)

    def add_b(ob_expr: str, dB_expr: str, indent: str = "                    ") -> str:
        if use_reg_b:
            if nown == 1:
                return f"{indent}b_reg_0 += {dB_expr};"
            parts = [f"int _bi = (int)({ob_expr}); ulong _bv = ({dB_expr});"]
            for bi in range(nown):
                kw = "if" if bi == 0 else ("else if" if bi < nown - 1 else "else")
                cond = f" (_bi == {bi})" if bi < nown - 1 else ""
                parts.append(f"{kw}{cond} b_reg_{bi} += _bv;")
            return f"{indent}{{ {' '.join(parts)} }}"
        return f"{indent}{B_at(ob_expr)} += {dB_expr};"

    def set_b(ob_expr: str, val_expr: str, indent: str = "                    ") -> str:
        if use_reg_b:
            if nown == 1:
                return f"{indent}b_reg_0 = ({val_expr});"
            parts = [f"int _bi = (int)({ob_expr}); ulong _bv = ({val_expr});"]
            for bi in range(nown):
                kw = "if" if bi == 0 else ("else if" if bi < nown - 1 else "else")
                cond = f" (_bi == {bi})" if bi < nown - 1 else ""
                parts.append(f"{kw}{cond} b_reg_{bi} = _bv;")
            return f"{indent}{{ {' '.join(parts)} }}"
        return f"{indent}{B_at(ob_expr)} = {val_expr};"

    def bit_pop(var: str, bit_var: str, mask_var: str) -> str:
        return (
            f"uint {bit_var} = (uint)ctz({var});\n"
            f"ulong _t_{bit_var} = {var} - 1UL;\n"
            f"ulong {mask_var} = _t_{bit_var} & ~{var};\n"
            f"{var} &= _t_{bit_var};"
        )

    out: list[str] = []
    if has_fn:
        out.append("#include <metal_stdlib>\n#pragma clang fp contract(off)\nusing namespace metal;\n")
    else:
        out.append("#include <metal_stdlib>\nusing namespace metal;\n")
    if pack_siv:
        out.append("struct _Stoich { ushort s; short v; };\n")

    out.append("""
struct _CompactScalars {
    long  tauticks;
    float clkscale;
    float clkscale_eff;
    uint  nwalkers;
    uint  do_count;
};
constant long FC_DO_COUNT [[function_constant(0)]];
""")

    if has_fn:
        fn_code, fn_obs_args, factor_tbl_args, flim_bits_lit = _emit_compact_fn_helpers(
            m, nobs, has_obs, use_scalar_obs, use_reg_obs, "OBS" in tr, fscale, tbl_qual, tbl_types
        )
        out.append(fn_code)
    else:
        fn_obs_args = ""
        factor_tbl_args = ""
        flim_bits_lit = ""

    if clock_mode != "libm":
        cn = ", ".join(f"int2({int(c)}, {int(n)})" for c, n in zip(nlog_c, nlog_n))
        out.append(f"constant int2 _NLOG_CN[64] = {{{cn}}};\n")

    out.append("""
static inline ulong mix64(ulong s) {
    ulong z = s;
    z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
    return z ^ (z >> 31UL);
}
""")

    if clock_mode == "libm":
        out.append("""
static inline float nlog_fn(ulong k) {
    float u = ((float)k + 0.5f) * 5.960464477539063e-8f;
    return -log(u);
}
""")
    else:
        out.append("""
static inline float _u35_to_f32(ulong x) {
    uint2 v = as_type<uint2>(x);
    uint shifted = (v.y << 29) | (v.x >> 3) | ((v.x & 7u) != 0u ? 1u : 0u);
    return (v.y == 0u) ? (float)v.x : ((float)shifted * 8.0f);
}
static inline float _nlog_rawE(uint k) {
    uint x = (k << 1) | 1u;
    uint e = 31u - clz(x);
    uint m = x << (30u - e);
    uint j = (m >> 24) & 63u;
    int2 cn = _NLOG_CN[j];
    int mp = (int)(((ulong)m * (ulong)(uint)cn.x + 536870912UL) >> 30);
    int t = mp - 1073741824;
    int q = 357913941 + ((2 - t) >> 2);
    q = (-536870912) + (int)(((long)t * (long)q + 536870912L) >> 30);
    q = 1073741824 + (int)(((long)t * (long)q + 536870912L) >> 30);
    int lnm = (int)(((long)t * (long)q + 536870912L) >> 30) + cn.y;
    ulong E = (ulong)((((long)(25u - e) * 762123384786L + 512L) >> 10) - (long)lnm);
    return _u35_to_f32(E);
}
static inline float _u64_to_f32_lt62(ulong x) {
    uint2 v = as_type<uint2>(x);
    if (v.y == 0u) return (float)v.x;
    uint lz = clz(v.y);
    uint sh = 32u - lz;
    uint hi32 = (v.y << lz) | (v.x >> sh);
    uint sticky = ((v.x << lz) != 0u) ? 1u : 0u;
    float f = (float)(hi32 | sticky);
    return as_type<float>(as_type<uint>(f) + (sh << 23));
}
static inline long _f32_clock_ticks(float _clkt) {
    float f = ((_clkt < 4611686018427387904.0f) ? _clkt : 4611686018427387904.0f) + 0.5f;
    uint bits = as_type<uint>(f);
    int sh = (int)(bits >> 23) - 150;
    uint mant = (bits & 0x7FFFFFu) | 0x800000u;
    if (sh >= 0) {
        return (long)((ulong)mant << (uint)sh);
    }
    return (long)((sh > -24) ? (mant >> (uint)(-sh)) : 0u);
}
""")

    # Device helper: mprod (only if has_gen)
    def x_slot_params() -> str:
        p = []
        p.append("device int* X" if "X" in tr else "device int* X_row")
        p.append(f"device {slot_msl_t}* SLOT" if "SLOT" in tr else f"device {slot_msl_t}* SLOT_row")
        if "X" in tr or "SLOT" in tr:
            p.append("uint nw, uint wid")
        return ", ".join(p)

    def x_slot_args() -> str:
        a = []
        a.append("X" if "X" in tr else "X_row")
        a.append("SLOT" if "SLOT" in tr else "SLOT_row")
        if "X" in tr or "SLOT" in tr:
            a.append("nw, wid")
        return ", ".join(a)

    if has_gen:
        rp_t = tbl_types["rp"]
        ri_t = tbl_types["ri"]
        out.append(f"""
static inline ulong mprod_fn(int q, {x_slot_params()}, {tbl_qual} {rp_t}* rp, {tbl_qual} {ri_t}* ri) {{
    ulong a = 1UL;
    int prev = -1;
    int mm = 0;
    for (int e = (int)rp[q]; e < (int)rp[q + 1]; e++) {{
        int s = (int)ri[e];
        if (s == prev) mm++;
        else {{ mm = 0; prev = s; }}
        int sl = (int){SLOT_at("s")};
        if (sl == 0) return 0UL;
        int x = {X_at("sl - 1")} - mm;
        if (x <= 0) return 0UL;
        a *= (ulong)(uint)x;
    }}
    return a;
}}
""")

    # Device helper: scratch (only if has_pair and not own_always)
    need_scratch = has_pair and (p2_mode != "own_always")
    if need_scratch:
        op_t = tbl_types["op"]
        opp_t = tbl_types["op_partner"]
        os_r_t = tbl_types["os_r"]
        ow_r_t = tbl_types["ow_r"]
        p_param = "device ulong* P" if "P" in tr else "device ulong* P_row"
        p_arg = "P" if "P" in tr else "P_row"
        nw_wid_p = "" if ("X" in tr or "SLOT" in tr) else (", uint nw, uint wid" if "P" in tr else "")
        nw_wid_a = "" if ("X" in tr or "SLOT" in tr) else (", nw, wid" if "P" in tr else "")
        if use_psum_reg:
            out.append(f"""
static inline ulong scratch_fn(int c, {x_slot_params()}, {p_param}{nw_wid_p}, ulong psum,
                               {tbl_qual} {op_t}* op, {tbl_qual} ulong* pK, {tbl_qual} {opp_t}* op_partner,
                               {tbl_qual} ulong* os_b, {tbl_qual} {os_r_t}* os_r,
                               {tbl_qual} ulong* ow_m, {tbl_qual} {ow_r_t}* ow_r) {{
    ulong acc = 0UL;
    int op0 = (int)op[c];
    int op1 = (int)op[c + 1];
    if (op1 - op0 <= 8) {{
        for (int k = op0; k < op1; k++) {{
            int pt = (int)op_partner[k];
            int sl1 = (int){SLOT_at("pt")};
            if (sl1 != 0) acc += pK[k] * (ulong)(uint){X_at("sl1 - 1")};
        }}
        return acc;
    }}
    ulong sb = os_b[c];
    ulong hs = sb & psum;
    if (hs != 0UL) {{
        int os_base = (int)os_r[c];
        while (hs != 0UL) {{
            {bit_pop("hs", "w", "bel")}
            int e = os_base + (int)popcount(sb & bel);
            ulong mk = ow_m[e];
            ulong m = mk & {P_at("w")};
            if (m != 0UL) {{
                int ow_base = (int)ow_r[e];
                while (m != 0UL) {{
                    {bit_pop("m", "bit", "below")}
                    int pt = (int)((w << 6) + bit);
                    int k = ow_base + (int)popcount(mk & below);
                    int sl = (int){SLOT_at("pt")} - 1;
                    acc += pK[k] * (ulong)(uint){X_at("sl")};
                }}
            }}
        }}
    }}
    return acc;
}}
""")
        else:
            out.append(f"""
static inline ulong scratch_fn(int c, {x_slot_params()}, {p_param}{nw_wid_p},
                               {tbl_qual} {op_t}* op, {tbl_qual} ulong* pK, {tbl_qual} {opp_t}* op_partner,
                               {tbl_qual} ulong* os_b, {tbl_qual} {os_r_t}* os_r,
                               {tbl_qual} ulong* ow_m, {tbl_qual} {ow_r_t}* ow_r) {{
    ulong acc = 0UL;
    int op0 = (int)op[c];
    int op1 = (int)op[c + 1];
    if (op1 - op0 <= 8) {{
        for (int k = op0; k < op1; k++) {{
            int pt = (int)op_partner[k];
            int sl1 = (int){SLOT_at("pt")};
            if (sl1 != 0) acc += pK[k] * (ulong)(uint){X_at("sl1 - 1")};
        }}
        return acc;
    }}
    for (int sw = 0; sw < {nsw}; sw++) {{
        ulong sb = os_b[c * {nsw} + sw];
        ulong hs = sb & {P_at(f"{nwords} + sw")};
        if (hs != 0UL) {{
            int os_base = (int)os_r[c * {nsw} + sw];
            while (hs != 0UL) {{
                {bit_pop("hs", "wb", "bel")}
                int w = (sw << 6) + (int)wb;
                int e = os_base + (int)popcount(sb & bel);
                ulong mk = ow_m[e];
                ulong m = mk & {P_at("w")};
                if (m != 0UL) {{
                    int ow_base = (int)ow_r[e];
                    while (m != 0UL) {{
                        {bit_pop("m", "bit", "below")}
                        int pt = (w << 6) + (int)bit;
                        int k = ow_base + (int)popcount(mk & below);
                        int sl = (int){SLOT_at("pt")} - 1;
                        acc += pK[k] * (ulong)(uint){X_at("sl")};
                    }}
                }}
            }}
        }}
    }}
    return acc;
}}
""")

    def table_decls() -> str:
        return "\n".join(
            f"    {tbl_qual} {tbl_types[nm]}* {nm} = ({tbl_qual} {tbl_types[nm]}*)(tbl + {off_b}UL);"
            for nm, off_b in t_off.items()
        )

    # Row-pointer declarations for non-transposed per-walker arrays
    def row_decls(include_walk: bool) -> str:
        lines = []
        if "G" not in tr:
            lines.append(f"    device ulong* G_row = G + (ulong)wid * {w_G}UL;")
        if has_pair and ("B" not in tr):
            lines.append(f"    device ulong* B_row = B + (ulong)wid * {w_B}UL;")
        if "X" not in tr:
            lines.append(f"    device int* X_row = X + (ulong)wid * {C}UL;")
        if "SID" not in tr:
            lines.append(f"    device {sid_msl_t}* SID_row = SID + (ulong)wid * {C}UL;")
        if not use_skip_s1 and ("S1" not in tr):
            lines.append(f"    device ulong* S1_row = S1 + (ulong)wid * {w_S1}UL;")
        if "SLOT" not in tr:
            lines.append(f"    device {slot_msl_t}* SLOT_row = SLOT + (ulong)wid * {w_SLOT}UL;")
        if has_pair and ("P" not in tr):
            lines.append(f"    device ulong* P_row = P + (ulong)wid * {w_P}UL;")
        if has_gen and ("GEN" not in tr):
            lines.append(f"    device ulong* GEN_row = GEN + (ulong)wid * {max(ngen, 1)}UL;")
        if has_obs and ("OBS" not in tr):
            lines.append(f"    device long* OBS_row = OBS + (ulong)wid * {max(nobs, 1)}UL;")
        if has_grp and ("FKS" not in tr):
            lines.append(f"    device ulong* FKS_row = FKS + (ulong)wid * {2 * max(ngrp, 1)}UL;")
        return "\n".join(lines)

    # Shared buffer list (fixed order matching GpuEngine5!)
    # init buffers: G, B, X, SID, S1, SLOT, P, GEN, OBS, FKS, TOT, N, tbl, scl (pruned if unused!)
    init_bufs = ["G"]
    if has_pair:
        init_bufs.append("B")
    init_bufs += ["X", "SID"]
    if not use_skip_s1:
        init_bufs.append("S1")
    init_bufs.append("SLOT")
    if has_pair:
        init_bufs.append("P")
    if has_gen:
        init_bufs.append("GEN")
    if has_obs:
        init_bufs.append("OBS")
    if has_grp:
        init_bufs.append("FKS")
    init_bufs += ["TOT", "N"]

    walk_bufs = list(init_bufs) + ["S", "EV", "MX", "CNT"]

    buf_msl_t = {
        "G": "ulong", "B": "ulong", "X": "int", "SID": sid_msl_t, "S1": "ulong",
        "SLOT": slot_msl_t, "P": "ulong", "GEN": "ulong", "OBS": "long", "FKS": "ulong",
        "TOT": "ulong", "N": "int", "S": "ulong", "EV": "long", "MX": "ulong", "CNT": "int",
    }

    def params_decl(bufs: list[str], ordered: bool = False) -> str:
        lines = []
        for idx, nm in enumerate(bufs):
            lines.append(f"    device {buf_msl_t[nm]}* {nm} [[buffer({idx})]]")
        bi = len(bufs)
        lines.append(f"    {tbl_qual} uchar* tbl [[buffer({bi})]]")
        lines.append(f"    constant _CompactScalars& _scl [[buffer({bi + 1})]]")
        if ordered:
            lines.append(f"    const device uint* _ezg_ord [[buffer({bi + 2})]]")
        lines.append("    uint gid [[thread_position_in_grid]]")
        return ",\n".join(lines)

    # --- k_init ---
    # Fast SLOT zeroing: uint4 when row-major and aligned (w_SLOT * elem_bytes % 16 == 0)
    slot_eb = 1 if slot_msl_t == "uchar" else 2
    if ("SLOT" not in tr) and ((w_SLOT * slot_eb) % 16 == 0):
        n_u4 = (w_SLOT * slot_eb) // 16
        zero_slot = f"    for (int z_ = 0; z_ < {n_u4}; z_++) ((device uint4*)SLOT_row)[z_] = uint4(0u);"
    else:
        zero_slot = f"    for (int c = 0; c < {ns}; c++) {SLOT_at('c')} = 0;"

    if has_pair:
        if use_psum_reg:
            init_slot_p = f"""    for (int w = 0; w < {nwords}; w++) {P_at('w')} = 0UL;
    ulong psum = 0UL;
    for (int s = 0; s < n; s++) {{
        int c = (int){SID_at('s')};
        {SLOT_at('c')} = ({slot_msl_t})(s + 1);
        uint w_ = (uint)(c >> 6);
        {P_at('w_')} |= (1UL << (uint)(c & 63));
        psum |= (1UL << w_);
    }}
    {P_at(str(nwords))} = psum;"""
        else:
            init_slot_p = f"""    for (int w = 0; w < {nwords + nsw}; w++) {P_at('w')} = 0UL;
    for (int s = 0; s < n; s++) {{
        int c = (int){SID_at('s')};
        {SLOT_at('c')} = ({slot_msl_t})(s + 1);
        uint w_ = (uint)(c >> 6);
        {P_at('w_')} |= (1UL << (uint)(c & 63));
        {P_at(f'{nwords} + (w_ >> 6)')} |= (1UL << (w_ & 63u));
    }}"""
    else:
        init_slot_p = f"""    for (int s = 0; s < n; s++) {{
        {SLOT_at(f'(int){SID_at("s")}')} = ({slot_msl_t})(s + 1);
    }}"""

    nb_s1 = w_S1 if "S1" not in tr else nb
    if not use_skip_s1:
        s1_init_decl = "    ulong s1_acc = 0UL;\n"
        s1_init_add = (
            f"        s1_acc += g;\n"
            f"        if (((s + 1) & {bsize - 1}) == 0) {{ {S1_at(f's >> {blk}')} = s1_acc; s1_acc = 0UL; }}\n"
        )
        s1_init_fin = (
            f"    if ((n & {bsize - 1}) != 0) {S1_at(f'n >> {blk}')} = s1_acc;\n"
            f"    for (int b = (n + {bsize - 1}) >> {blk}; b < {nb_s1}; b++) {S1_at('b')} = 0UL;"
        )
    else:
        s1_init_decl = ""
        s1_init_add = ""
        s1_init_fin = ""

    init_g_tail = f"""    int b_end = ((n + {bsize - 1}) >> {blk}) << {blk};
    if (b_end > {C}) b_end = {C};
    for (int s = n; s < b_end; s++) {{
        {G_at('s')} = 0UL;
        {f"{B_at('s')} = 0UL;" if (has_pair and not b_own) else ""}
    }}"""

    if has_pair and b_own and not use_fast_binit:
        init_b_own = f"""    for (int ob = 0; ob < {nown}; ob++) {B_at('ob')} = 0UL;
    for (int s = 0; s < n; s++) {{
        int c = (int){SID_at('s')};
        ulong xu = (ulong)(uint){X_at('s')};
        for (int k = (int)tp[c]; k < (int)tp[c + 1]; k++) {{
            {B_at('(int)tp_ob[k]')} += tK[k] * xu;
        }}
    }}"""
    else:
        init_b_own = ""

    scratch_call = (
        f"scratch_fn(c, {x_slot_args()}, {p_arg}{nw_wid_a}, psum, op, pK, op_partner, os_b, os_r, ow_m, ow_r)"
        if (need_scratch and use_psum_reg) else
        (f"scratch_fn(c, {x_slot_args()}, {p_arg}{nw_wid_a}, op, pK, op_partner, os_b, os_r, ow_m, ow_r)"
         if need_scratch else "")
    )
    homo_init_term = "        rc += Hc[c] * (ulong)(uint)(x32 - 1);\n" if has_homo else ""
    if has_pair and b_own and use_fast_binit:
        pair_init_term = (
            f"        int ob = (int)bs[c];\n"
            f"        if (ob >= 0) {{\n"
            f"            ulong bv_ = {scratch_call};\n"
            f"            {B_at('ob')} = bv_;\n"
            f"            rc += bv_;\n"
            f"        }}\n"
        )
    elif has_pair and b_own:
        pair_init_term = f"        int ob = (int)bs[c];\n        if (ob >= 0) rc += {B_at('ob')};\n"
    elif has_pair:
        pair_init_term = (
            f"        ulong bv_ = (op[c] != op[c + 1]) ? {scratch_call} : 0UL;\n"
            f"        {B_at('s')} = bv_;\n"
            f"        rc += bv_;\n"
        )
    else:
        pair_init_term = ""

    zc_lit = f"0x{int(zc_val) & 0xFFFFFFFFFFFFFFFF:016X}UL"
    init_tot_start = zc_lit if has_z else "0UL"

    def add_obs_w(idx_expr: str, delta_expr: str, indent: str = "                ") -> str:
        if use_scalar_obs:
            if nobs == 1:
                return f"{indent}obs_0 += {delta_expr};"
            parts = [f"int _oi = {idx_expr}; long _od = {delta_expr};"]
            for oi in range(nobs):
                kw = "if" if oi == 0 else ("else if" if oi < nobs - 1 else "else")
                cond = f" (_oi == {oi})" if oi < nobs - 1 else ""
                parts.append(f"{kw}{cond} obs_{oi} += _od;")
            return f"{indent}{{ {' '.join(parts)} }}"
        return f"{indent}{OBS_w(idx_expr)} += {delta_expr};"

    if has_obs:
        if use_scalar_obs:
            init_obs_pre = "\n".join(f"    long obs_{oi} = 0L;" for oi in range(nobs))
            init_obs_step = (
                f"        long x_obs = (long)x32;\n"
                f"        for (int e = (int)so_ptr[c]; e < (int)so_ptr[c + 1]; e++) {{\n"
                f"{add_obs_w('(int)so_idx[e]', '(long)so_w[e] * x_obs', '            ')}\n"
                f"        }}\n"
            )
            init_obs_post = "\n".join(f"    {OBS_at(str(oi))} = obs_{oi};" for oi in range(nobs))
        elif use_reg_obs:
            init_obs_pre = f"    long obs_r[{nobs}];\n    for (int o = 0; o < {nobs}; o++) obs_r[o] = 0L;"
            init_obs_step = (
                f"        long x_obs = (long)x32;\n"
                f"        for (int e = (int)so_ptr[c]; e < (int)so_ptr[c + 1]; e++) {{\n"
                f"            obs_r[(int)so_idx[e]] += (long)so_w[e] * x_obs;\n"
                f"        }}\n"
            )
            init_obs_post = f"    for (int o = 0; o < {nobs}; o++) {OBS_at('o')} = obs_r[o];"
        else:
            init_obs_pre = f"    for (int o = 0; o < {nobs}; o++) {OBS_at('o')} = 0L;"
            init_obs_step = (
                f"        long x_obs = (long)x32;\n"
                f"        for (int e = (int)so_ptr[c]; e < (int)so_ptr[c + 1]; e++) {{\n"
                f"            {OBS_at('(int)so_idx[e]')} += (long)so_w[e] * x_obs;\n"
                f"        }}\n"
            )
            init_obs_post = ""
    else:
        init_obs_pre = ""
        init_obs_step = ""
        init_obs_post = ""

    def ovf_prod_cond(fk_e: str, gs_e: str) -> str:
        if has_fn:
            return f"(((float)({fk_e}) * (float)({gs_e}) >= 3.99e18f) && f64_ge(f64_mul(f64_from_u64({fk_e}), f64_from_u64({gs_e})), {flim_bits_lit}))"
        return f"((float)({fk_e}) * (float)({gs_e}) >= 4.0e18f)"

    if has_grp:
        fk_init_expr = f"factor_fn(k{fn_obs_args}, {factor_tbl_args})" if has_fn else "grp_K[k]"
        init_grp = f"""    int bad = 0;
    for (int k = 0; k < {ngrp}; k++) {{
        ulong fk = {fk_init_expr};
        if (fk >= 0x4000000000000000UL) bad = 1;
        {FKS_at('2 * k')} = fk;
        {FKS_at('2 * k + 1')} = 0UL;
    }}
    {f'''for (int gi = 0; gi < {ngen}; gi++) {{
        ulong a = mprod_fn((int)gq[gi], {x_slot_args()}, rp, ri);
        {GEN_at('gi')} = a;
        {FKS_at('2 * (int)ggrp[gi] + 1')} += a;
    }}''' if has_gen else ''}
    for (int k = 0; k < {ngrp}; k++) {{
        ulong fk = {FKS_at('2 * k')};
        ulong gs = {FKS_at('2 * k + 1')};
        if ({ovf_prod_cond('fk', 'gs')}) bad = 1;
        tot += fk * gs;
    }}
    if (bad != 0) tot = 0x4000000000000000UL;"""
    else:
        init_grp = ""

    out.append(f"""
kernel void k_init(
{params_decl(init_bufs, ordered=False)})
{{
    uint nw = _scl.nwalkers;
    if (gid >= nw) return;
    uint wid = gid;
{table_decls()}
{row_decls(include_walk=False)}
    int n = N[wid];
{zero_slot}
{init_slot_p}
{init_g_tail}
{init_b_own}
{init_obs_pre}
    ulong tot = {init_tot_start};
{s1_init_decl}    for (int s = 0; s < n; s++) {{
        int c = (int){SID_at('s')};
        int x32 = {X_at('s')};
        ulong rc = Uc[c];
{homo_init_term}{pair_init_term}        ulong g = (ulong)(uint)x32 * rc;
        {G_at('s')} = g;
{s1_init_add}        tot += g;
{init_obs_step}    }}
{s1_init_fin}
{init_obs_post}
{init_grp}
    TOT[wid] = tot;
}}
""")

    # --- k_walk ---
    invs_lit = float(np.float32(invs_f32)).hex() + "f"
    if clock_mode != "libm":
        wait_step = f"""        float rawE = _nlog_rawE((uint)(z1 >> 40UL));
        float tot_f = _u64_to_f32_lt62(tot);
        float _clkt;
        if (_scl.clkscale_eff > 0.0f) {{
            _clkt = (rawE / tot_f) * _scl.clkscale_eff;
        }} else {{
            _clkt = ((rawE * 9.313225746154785e-10f) / (tot_f * {invs_lit})) * _scl.clkscale;
        }}
        t += _f32_clock_ticks(_clkt);"""
    else:
        wait_step = f"""        float _clkt = ((nlog_fn(z1 >> 40UL) / (((float)tot) * {invs_lit})) * _scl.clkscale);
        t += (long)(((_clkt < 4.611686018427388e+18f) ? _clkt : 4.611686018427388e+18f) + 0.5f);"""

    # Zero-order & group selection
    other_sel = ""
    if has_z or has_grp:
        z_code = ""
        if has_z:
            if nz == 1:
                z_inner = "                j = (int)zq[0];"
            else:
                z_inner = f"""                ulong r2 = mulhi(mix64(s), {zc_lit});
                int lo = 0, hi = {nz - 1};
                while (lo < hi) {{
                    int mid = (lo + hi) >> 1;
                    if (r2 < zC[mid]) hi = mid;
                    else lo = mid + 1;
                }}
                if (r2 < zC[lo]) j = (int)zq[lo];"""
            z_code = f"""            if (r < {zc_lit}) {{
                inother = 1;
{z_inner}
            }} else {{
                r -= {zc_lit};
            }}"""
        grp_code = ""
        if has_grp:
            grp_code = f"""            if (inother == 0) {{
                if (r < gsum) {{
                    inother = 1;
                    for (int k = 0; k < {ngrp}; k++) {{
                        ulong fk = {FKS_w('2 * k')};
                        ulong v = fk * {FKS_w('2 * k + 1')};
                        if (r < v) {{
                            int e_s = (int)gp_ptr[k];
                            int e_e = (int)gp_ptr[k + 1];
                            if (e_s + 1 == e_e) {{
                                j = (int)gq[(int)gp_idx[e_s]];
                            }} else {{
                                for (int e = e_s; e < e_e; e++) {{
                                    int gi = (int)gp_idx[e];
                                    ulong wq = fk * {GEN_w('gi')};
                                    if (r < wq) {{ j = (int)gq[gi]; break; }}
                                    r -= wq;
                                }}
                            }}
                            break;
                        }}
                        r -= v;
                    }}
                }} else {{
                    r -= gsum;
                }}
            }}"""
        other_sel = f"        int inother = 0;\n{z_code}\n{grp_code}"

    # Block + slot selection (vectorized ulong4 when row-major!)
    if use_skip_s1:
        s1_scan = "            int b = 0;"
    elif use_vec4_s1:
        s1_scan = f"""            int b = 0;
            while (b < {nb}) {{
                ulong4 v4 = *(const device ulong4*)(S1_row + b);
                ulong s01 = v4.x + v4.y;
                ulong s4 = s01 + v4.z + v4.w;
                if (r >= s4) {{ r -= s4; b += 4; continue; }}
                if (r >= s01) {{
                    r -= s01; b += 2;
                    if (r >= v4.z) {{ r -= v4.z; b += 1; }}
                }} else {{
                    if (r >= v4.x) {{ r -= v4.x; b += 1; }}
                }}
                break;
            }}"""
    else:
        s1_scan = f"""            int b = 0;
            while (b < {nb}) {{
                ulong v = {S1_at('b')};
                if (r < v) break;
                r -= v;
                b++;
            }}"""

    if use_vec4_g:
        g_scan = f"""            int sl = b << {blk};
            int end = (b < {nb}) ? (sl + {bsize}) : sl;
            while (sl < end) {{
                ulong4 v4 = *(const device ulong4*)(G_row + sl);
                ulong s01 = v4.x + v4.y;
                ulong s4 = s01 + v4.z + v4.w;
                if (r >= s4) {{ r -= s4; sl += 4; continue; }}
                if (r >= s01) {{
                    r -= s01; sl += 2;
                    if (r >= v4.z) {{ r -= v4.z; sl += 1; }}
                }} else {{
                    if (r >= v4.x) {{ r -= v4.x; sl += 1; }}
                }}
                break;
            }}"""
    else:
        g_scan = f"""            int sl = b << {blk};
            int end = (b < {nb}) ? (sl + {bsize}) : sl;
            while (sl < end) {{
                ulong v = {G_at('sl')};
                if (r < v) break;
                r -= v;
                sl++;
            }}"""

    # Unimolecular binary search on suC with lo == hi fast path
    uni_sel = """                        int lo = (int)su_ptr[leaf];
                        int hi = (int)su_ptr[leaf + 1] - 1;
                        if (lo == hi) {
                            j = (int)su_q[lo];
                        } else {
                            while (lo < hi) {
                                int mid = (lo + hi) >> 1;
                                if (r2 < suC[mid]) hi = mid;
                                else lo = mid + 1;
                            }
                            if (r2 < suC[lo]) j = (int)su_q[lo];
                        }"""

    pair_inner = """                                        int e_s = (int)prs[k];
                                        int e_e = (int)prs[k + 1];
                                        if (e_s + 1 == e_e) {
                                            j = (int)rq[e_s];
                                        } else {
                                            for (int e = e_s; e < e_e; e++) {
                                                ulong wq = rK[e] * xp;
                                                if (r2 < wq) { j = (int)rq[e]; break; }
                                                r2 -= wq;
                                            }
                                        }"""

    if has_pair:
        if use_psum_reg:
            het_bm = f"""                            int done = 0;
                            ulong sb = os_b[leaf];
                            ulong hs = sb & psum;
                            int os_base = (int)os_r[leaf];
                            while (hs != 0UL && done == 0) {{
                                {bit_pop("hs", "w", "bel")}
                                int e0 = os_base + (int)popcount(sb & bel);
                                ulong mk = ow_m[e0];
                                ulong m = mk & {P_at("w")};
                                if (m != 0UL) {{
                                    int ow_base = (int)ow_r[e0];
                                    while (m != 0UL) {{
                                        {bit_pop("m", "bit", "below")}
                                        int pt = (int)((w << 6) + bit);
                                        int k = ow_base + (int)popcount(mk & below);
                                        ulong xp = (ulong)(uint){X_at(f'(int){SLOT_at("pt")} - 1')};
                                        ulong wgt = pK[k] * xp;
                                        if (r2 < wgt) {{
{pair_inner}
                                            done = 1;
                                            break;
                                        }}
                                        r2 -= wgt;
                                    }}
                                }}
                            }}"""
        else:
            het_bm = f"""                            int done = 0;
                            for (int sw = 0; sw < {nsw} && done == 0; sw++) {{
                                ulong sb = os_b[leaf * {nsw} + sw];
                                ulong hs = sb & {P_at(f'{nwords} + sw')};
                                if (hs != 0UL) {{
                                    int os_base = (int)os_r[leaf * {nsw} + sw];
                                    while (hs != 0UL && done == 0) {{
                                        {bit_pop("hs", "wb", "bel")}
                                        int w = (sw << 6) + (int)wb;
                                        int e0 = os_base + (int)popcount(sb & bel);
                                        ulong mk = ow_m[e0];
                                        ulong m = mk & {P_at("w")};
                                        if (m != 0UL) {{
                                            int ow_base = (int)ow_r[e0];
                                            while (m != 0UL) {{
                                                {bit_pop("m", "bit", "below")}
                                                int pt = (w << 6) + (int)bit;
                                                int k = ow_base + (int)popcount(mk & below);
                                                ulong xp = (ulong)(uint){X_at(f'(int){SLOT_at("pt")} - 1')};
                                                ulong wgt = pK[k] * xp;
                                                if (r2 < wgt) {{
{pair_inner}
                                                    done = 1;
                                                    break;
                                                }}
                                                r2 -= wgt;
                                            }}
                                        }}
                                    }}
                                }}
                            }}"""
        het_sel = f"""                            int op0 = (int)op[leaf];
                            int op1 = (int)op[leaf + 1];
                            if (op1 - op0 <= 8) {{
                                for (int k = op0; k < op1; k++) {{
                                    int pt = (int)op_partner[k];
                                    int psl = (int){SLOT_at("pt")};
                                    if (psl != 0) {{
                                        ulong xp = (ulong)(uint){X_at("psl - 1")};
                                        ulong wgt = pK[k] * xp;
                                        if (r2 < wgt) {{
{pair_inner}
                                            break;
                                        }}
                                        r2 -= wgt;
                                    }}
                                }}
                            }} else {{
{het_bm}
                            }}"""
    else:
        het_sel = ""

    # Inner species selection
    if has_homo or has_pair:
        rc_lines = ["                    ulong uval = Uc[leaf];", "                    ulong rc = uval;"]
        if has_homo:
            rc_lines.append(f"                    ulong xm = (ulong)(uint)({X_at('sl')} - 1);")
            rc_lines.append("                    ulong hx = Hc[leaf] * xm;")
            rc_lines.append("                    rc += hx;")
        if has_pair:
            if b_own:
                rc_lines.append("                    int ob = (int)bs[leaf];")
                rc_lines.append(f"                    if (ob >= 0) rc += {read_b('ob')};")
            else:
                rc_lines.append(f"                    rc += {B_at('sl')};")
        if has_homo and has_pair:
            non_uni = f"""                        if (r2 < hx) {{
                            for (int e = (int)sh_ptr[leaf]; e < (int)sh_ptr[leaf + 1]; e++) {{
                                ulong wq = sh_K[e] * xm;
                                if (r2 < wq) {{ j = (int)sh_q[e]; break; }}
                                r2 -= wq;
                            }}
                        }} else {{
                            r2 -= hx;
{het_sel}
                        }}"""
        elif has_homo:
            non_uni = """                        for (int e = (int)sh_ptr[leaf]; e < (int)sh_ptr[leaf + 1]; e++) {
                            ulong wq = sh_K[e] * xm;
                            if (r2 < wq) { j = (int)sh_q[e]; break; }
                            r2 -= wq;
                        }"""
        else:
            non_uni = het_sel
        leaf_sel_body = f"""{chr(10).join(rc_lines)}
                    ulong r2 = mulhi(mix64(s), rc);
                    if (r2 < uval) {{
{uni_sel}
                    }} else {{
                        r2 -= uval;
{non_uni}
                    }}"""
    else:
        leaf_sel_body = f"""                    ulong r2 = mulhi(mix64(s), Uc[leaf]);
{uni_sel}"""

    if has_one:
        leaf_sel = f"""                int leaf = (int){SID_at('sl')};
                int one_j = (int)gc_one[leaf];
                if (one_j >= 0) {{
                    j = one_j;
                }} else {{
{leaf_sel_body}
                }}"""
    else:
        leaf_sel = f"""                int leaf = (int){SID_at('sl')};
{leaf_sel_body}"""

    if not has_own_group:
        main_sel = ""
    elif has_z or has_grp:
        main_sel = f"""        if (inother == 0) {{
{s1_scan}
{g_scan}
            if (sl < end) {{
{leaf_sel}
            }}
        }}"""
    else:
        main_sel = f"""        {{
{s1_scan}
{g_scan}
            if (sl < end) {{
{leaf_sel}
            }}
        }}"""

    # --- Phase 1: stoichiometry update + slot alloc + presence bits + register cache ---
    if pack_siv:
        load_stoich = "_Stoich st_ = siv[p];\n            int c = (int)st_.s;\n            int dv = (int)st_.v;"
    else:
        load_stoich = "int c = (int)si[p];\n            int dv = (int)sv[p];"

    psum_toggle = (
        "                        psum ^= (1UL << (uint)(w & 63));"
        if use_psum_reg else
        f"                        {P_at(f'{nwords} + (w >> 6)')} ^= (1UL << (uint)(w & 63));"
    )
    if use_opmask_reg:
        opmask_toggle = "\n                    int ob_f = (int)bs[c];\n                    if (ob_f >= 0) opmask ^= (1UL << (uint)ob_f);"
    elif use_opmask_mw:
        opmask_toggle = "\n                    int ob_f = (int)bs[c];\n                    if (ob_f >= 0) opm[(uint)ob_f >> 6] ^= (1UL << ((uint)ob_f & 63u));"
    elif use_obmap:
        if n_omw == 1:
            obm_sw = "opm0 ^= (1UL << (uint)ob_f);"
        else:
            parts = ["uint _ow = (uint)ob_f >> 6; ulong _bm = 1UL << ((uint)ob_f & 63u);"]
            for ow in range(n_omw):
                kw = "if" if ow == 0 else ("else if" if ow < n_omw - 1 else "else")
                cond = f" (_ow == {ow}u)" if ow < n_omw - 1 else ""
                parts.append(f"{kw}{cond} opm{ow} ^= _bm;")
            obm_sw = "{ " + " ".join(parts) + " }"
        opmask_toggle = f"\n                    int ob_f = (int)bs[c];\n                    if (ob_f >= 0) {obm_sw}"
    else:
        opmask_toggle = ""
    p_flip_code = f"""                if (flip != 0) {{{opmask_toggle}
                    int w = c >> 6;
                    ulong pold = {P_at("w")};
                    ulong pnew = pold ^ (1UL << (uint)(c & 63));
                    {P_at("w")} = pnew;
                    if ((pold == 0UL) != (pnew == 0UL)) {{
{psum_toggle}
                    }}
                }}""" if has_pair else ""

    obs_p1_code = (
        f"            for (int _eo = (int)so_ptr[c]; _eo < (int)so_ptr[c + 1]; _eo++) {{\n"
        f"{add_obs_w('(int)so_idx[_eo]', '(long)so_w[_eo] * (long)dv', '                ')}\n"
        f"            }}\n"
        if has_obs else ""
    )

    need_chg_dv = (p2_mode in ("own_bitmap", "own_obmap")) and has_pair
    need_chg_app = has_pair and (p2_mode != "own_always")
    if use_chg_cache:
        phase1 = f"""        int p_start = sp[j];
        int p_end = sp[j + 1];
        int nchg = p_end - p_start;
        int chg_c[{max_chg}];
        {f"int chg_dv[{max_chg}];" if need_chg_dv else ""}
        int chg_sl[{max_chg}];
        int chg_after[{max_chg}];
        {f"uchar chg_app[{max_chg}];" if need_chg_app else ""}
        int any_zero = 0;
        int full = 0;
        for (int u = 0; u < nchg; u++) {{
            int p = p_start + u;
            {load_stoich}
            int sl1 = (int){SLOT_at("c")};
            int sl_idx;
            int after;
            { "uchar app = 0;" if need_chg_app else "" }
            { "int flip = 0;" if has_pair else "" }
{obs_p1_code}            if (sl1 == 0) {{
                if (n >= {C}) {{ full = 1; break; }}
                sl_idx = n;
                {SID_at("n")} = ({sid_msl_t})c;
                {G_at("n")} = 0UL;
                {f"{B_at('n')} = 0UL;" if (has_pair and not b_own) else ""}
                {X_at("n")} = dv;
                after = dv;
                n++;
                {SLOT_at("c")} = ({slot_msl_t})n;
                { "app = 1;" if need_chg_app else "" }
                { "flip = 1;" if has_pair else "" }
            }} else {{
                sl_idx = sl1 - 1;
                after = {X_at("sl_idx")} + dv;
                {X_at("sl_idx")} = after;
                if (after == 0) {{
                    any_zero = 1;
                    { "flip = 1;" if has_pair else "" }
                }}
            }}
            chg_c[u] = c;
            { "chg_dv[u] = dv;" if need_chg_dv else "" }
            chg_sl[u] = sl_idx;
            chg_after[u] = after;
            { "chg_app[u] = app;" if need_chg_app else "" }
{p_flip_code}
        }}
        if (full != 0) {{
            ev = -4398046511104L;
            tot = 0UL;
            break;
        }}"""
    else:
        phase1 = f"""        int p_start = sp[j];
        int p_end = sp[j + 1];
        int any_zero = 0;
        int full = 0;
        for (int p = p_start; p < p_end; p++) {{
            {load_stoich}
            int sl1 = (int){SLOT_at("c")};
            { "int flip = 0;" if has_pair else "" }
{obs_p1_code}            if (sl1 == 0) {{
                if (n >= {C}) {{ full = 1; break; }}
                {SID_at("n")} = ({sid_msl_t})c;
                {G_at("n")} = 0UL;
                {f"{B_at('n')} = 0UL;" if (has_pair and not b_own) else ""}
                {X_at("n")} = dv;
                n++;
                {SLOT_at("c")} = ({slot_msl_t})n;
                { "flip = 1;" if has_pair else "" }
            }} else {{
                int after = {X_at("sl1 - 1")} + dv;
                {X_at("sl1 - 1")} = after;
                if (after == 0) {{
                    any_zero = 1;
                    { "flip = 1;" if has_pair else "" }
                }}
            }}
{p_flip_code}
        }}
        if (full != 0) {{
            ev = -4398046511104L;
            tot = 0UL;
            break;
        }}"""

    # --- Phase 2: partner updates ---
    s1_add_so = f"                    {S1_at(f'so >> {blk}')} += dG;\n" if not use_skip_s1 else ""
    s1_add_so_delta = f"                            {S1_at(f'so >> {blk}')} += delta;\n" if not use_skip_s1 else ""

    if not has_pair:
        phase2 = ""
    elif p2_mode == "own_always":
        phase2 = f"""        for (int de = (int)ru_ptr[j]; de < (int)ru_ptr[j + 1]; de++) {{
            ulong dB = ru_delta[de];
            int ob = (int)ru_ob[de];
{add_b("ob", "dB", "            ")}
            int so1 = (int){SLOT_at("(int)bo[ob]")};
            if (so1 != 0) {{
                int so = so1 - 1;
                ulong dG = (ulong)(uint){X_at("so")} * dB;
                {G_at("so")} += dG;
{s1_add_so}                tot += dG;
            }}
        }}
        for (int de = (int)rc_ptr[j]; de < (int)rc_ptr[j + 1]; de++) {{
            int ob = (int)rc_ob[de];
{add_b("ob", "rc_delta[de]", "            ")}
        }}"""
    elif p2_mode == "own_mask":
        phase2 = f"""        {{
            ulong rm = ru_mask[j];
            ulong hit = rm & opmask;
            if (hit != 0UL) {{
                int ru_base = (int)ru_ptr[j];
                while (hit != 0UL) {{
                    {bit_pop("hit", "ob", "bel")}
                    int de = ru_base + (int)popcount(rm & bel);
                    ulong dB = ru_delta[de];
{add_b("ob", "dB", "                    ")}
                    int so = (int){SLOT_at("(int)bo[ob]")} - 1;
                    ulong dG = (ulong)(uint){X_at("so")} * dB;
                    {G_at("so")} += dG;
{s1_add_so}                    tot += dG;
                }}
            }}
            for (int de = (int)rc_ptr[j]; de < (int)rc_ptr[j + 1]; de++) {{
                uint ob = (uint)rc_ob[de];
                if ((opmask & (1UL << ob)) == 0UL) continue;
                int so = (int){SLOT_at("(int)bo[ob]")} - 1;
                if ({X_at("so")} == (int)rc_odv[de]) continue;
{add_b("ob", "rc_delta[de]", "                ")}
            }}
        }}"""
    elif p2_mode == "own_mask_mw":
        phase2 = f"""        {{
            int ru0 = (int)ru_ptr[j];
            if (ru0 != (int)ru_ptr[j + 1]) {{
                int ru_base = ru0;
                const device ulong* rm_p = (const device ulong*)(ru_mask_mw + (ulong)(uint)j * {n_omw}UL);
                for (int ow = 0; ow < {n_omw}; ow++) {{
                    ulong rm = rm_p[ow];
                    ulong hit = rm & opm[ow];
                    while (hit != 0UL) {{
                        {bit_pop("hit", "bit", "bel")}
                        uint ob = ((uint)ow << 6) + bit;
                        int de = ru_base + (int)popcount(rm & bel);
                        ulong dB = ru_delta[de];
{add_b("ob", "dB", "                        ")}
                        int so = (int){SLOT_at("(int)bo[ob]")} - 1;
                        ulong dG = (ulong)(uint){X_at("so")} * dB;
                        {G_at("so")} += dG;
{s1_add_so}                        tot += dG;
                    }}
                    ru_base += (int)popcount(rm);
                }}
            }}
            for (int de = (int)rc_ptr[j]; de < (int)rc_ptr[j + 1]; de++) {{
                uint ob = (uint)rc_ob[de];
                if ((opm[ob >> 6] & (1UL << (ob & 63u))) == 0UL) continue;
                int so = (int){SLOT_at("(int)bo[ob]")} - 1;
                if ({X_at("so")} == (int)rc_odv[de]) continue;
{add_b("ob", "rc_delta[de]", "                ")}
            }}
        }}"""
    elif p2_mode == "own_bitmap":
        if use_chg_cache:
            bm_hdr = "        for (int u = 0; u < nchg; u++) {\n            int c = chg_c[u];\n            int dv = chg_dv[u];"
            bm_chg_chk = """                        int chg = 0, app = 0;
                        for (int u2 = 0; u2 < nchg; u2++) {
                            if (chg_c[u2] == o) { chg = 1; app = (int)chg_app[u2]; break; }
                        }"""
        else:
            bm_hdr = f"        for (int p = p_start; p < p_end; p++) {{\n            {load_stoich}"
            bm_chg_chk = f"""                        int chg = 0, app = 0;
                        for (int p2_ = p_start; p2_ < p_end; p2_++) {{
                            int s2_ = { '(int)siv[p2_].s' if pack_siv else '(int)si[p2_]' };
                            if (s2_ == o) {{
                                chg = 1;
                                int v2_ = { '(int)siv[p2_].v' if pack_siv else '(int)sv[p2_]' };
                                if ({X_at(f'(int){SLOT_at("o")} - 1')} == v2_) app = 1;
                                break;
                            }}
                        }}"""
        if use_psum_reg:
            phase2 = f"""{bm_hdr}
            ulong sb = ps_b[c];
            ulong hs = sb & psum;
            if (hs != 0UL) {{
                ulong mag = (dv > 0) ? (ulong)(uint)dv : (ulong)(uint)(-dv);
                int ps_base = (int)ps_r[c];
                while (hs != 0UL) {{
                    {bit_pop("hs", "w", "bel")}
                    int e0 = ps_base + (int)popcount(sb & bel);
                    ulong mk = pw_m[e0];
                    ulong m = mk & {P_at("w")};
                    if (m != 0UL) {{
                        int pw_base = (int)pw_r[e0];
                        while (m != 0UL) {{
                            {bit_pop("m", "bit", "below")}
                            int o = (int)((w << 6) + bit);
                            int k = pw_base + (int)popcount(mk & below);
{bm_chg_chk}
                            if (app != 0) continue;
                            ulong dB = tK[k] * mag;
                            int ob = (int)bs[o];
                            if (dv > 0) {B_at("ob")} += dB;
                            else {B_at("ob")} -= dB;
                            if (chg == 0) {{
                                int so = (int){SLOT_at("o")} - 1;
                                ulong dG = (ulong)(uint){X_at("so")} * dB;
                                ulong delta = (dv > 0) ? dG : (0UL - dG);
                                {G_at("so")} += delta;
{s1_add_so_delta}                                tot += delta;
                            }}
                        }}
                    }}
                }}
            }}
        }}"""
        else:
            phase2 = f"""{bm_hdr}
            ulong mag = (dv > 0) ? (ulong)(uint)dv : (ulong)(uint)(-dv);
            for (int sw = 0; sw < {nsw}; sw++) {{
                ulong sb = ps_b[c * {nsw} + sw];
                ulong hs = sb & {P_at(f'{nwords} + sw')};
                if (hs != 0UL) {{
                    int ps_base = (int)ps_r[c * {nsw} + sw];
                    while (hs != 0UL) {{
                        {bit_pop("hs", "wb", "bel")}
                        int w = (sw << 6) + (int)wb;
                        int e0 = ps_base + (int)popcount(sb & bel);
                        ulong mk = pw_m[e0];
                        ulong m = mk & {P_at("w")};
                        if (m != 0UL) {{
                            int pw_base = (int)pw_r[e0];
                            while (m != 0UL) {{
                                {bit_pop("m", "bit", "below")}
                                int o = (w << 6) + (int)bit;
                                int k = pw_base + (int)popcount(mk & below);
{bm_chg_chk}
                                if (app != 0) continue;
                                ulong dB = tK[k] * mag;
                                int ob = (int)bs[o];
                                if (dv > 0) {B_at("ob")} += dB;
                                else {B_at("ob")} -= dB;
                                if (chg == 0) {{
                                    int so = (int){SLOT_at("o")} - 1;
                                    ulong dG = (ulong)(uint){X_at("so")} * dB;
                                    ulong delta = (dv > 0) ? dG : (0UL - dG);
                                    {G_at("so")} += delta;
{s1_add_so_delta}                                    tot += delta;
                                }}
                            }}
                        }}
                    }}
                }}
            }}
        }}"""
    elif p2_mode == "own_obmap":
        if use_chg_cache:
            ob_hdr = "        for (int u = 0; u < nchg; u++) {\n            int c = chg_c[u];\n            int dv = chg_dv[u];"
            ob_chg_chk = """                        int chg = 0, app = 0;
                        for (int u2 = 0; u2 < nchg; u2++) {
                            if (chg_c[u2] == o) { chg = 1; app = (int)chg_app[u2]; break; }
                        }"""
        else:
            ob_hdr = f"        for (int p = p_start; p < p_end; p++) {{\n            {load_stoich}"
            ob_chg_chk = f"""                        int chg = 0, app = 0;
                        for (int p2_ = p_start; p2_ < p_end; p2_++) {{
                            int s2_ = { '(int)siv[p2_].s' if pack_siv else '(int)si[p2_]' };
                            if (s2_ == o) {{
                                chg = 1;
                                int v2_ = { '(int)siv[p2_].v' if pack_siv else '(int)sv[p2_]' };
                                if ({X_at(f'(int){SLOT_at("o")} - 1')} == v2_) app = 1;
                                break;
                            }}
                        }}"""
        mk_decls = "\n".join(
            f"            ulong mk{ow} = po_m[(ulong)(uint)c * {n_omw}UL + {ow}UL];\n"
            f"            ulong m{ow} = mk{ow} & opm{ow};"
            for ow in range(n_omw)
        )
        any_m = " | ".join(f"m{ow}" for ow in range(n_omw))
        ow_blocks = []
        for ow in range(n_omw):
            ow_blocks.append(f"""                if (m{ow} != 0UL) {{
                    int po_base = (int)po_r[(ulong)(uint)c * {n_omw}UL + {ow}UL];
                    while (m{ow} != 0UL) {{
                        {bit_pop(f"m{ow}", f"bit{ow}", f"bel{ow}")}
                        uint ob = {ow * 64}u + bit{ow};
                        int o = (int)bo[ob];
{ob_chg_chk}
                        if (app != 0) continue;
                        int k = po_base + (int)popcount(mk{ow} & bel{ow});
                        ulong dB = tK[k] * mag;
                        if (dv > 0) {B_at("ob")} += dB;
                        else {B_at("ob")} -= dB;
                        if (chg == 0) {{
                            int so = (int){SLOT_at("o")} - 1;
                            ulong dG = (ulong)(uint){X_at("so")} * dB;
                            ulong delta = (dv > 0) ? dG : (0UL - dG);
                            {G_at("so")} += delta;
{s1_add_so_delta}                            tot += delta;
                        }}
                    }}
                }}""")
        phase2 = f"""{ob_hdr}
{mk_decls}
            if (({any_m}) != 0UL) {{
                ulong mag = (dv > 0) ? (ulong)(uint)dv : (ulong)(uint)(-dv);
{chr(10).join(ow_blocks)}
            }}
        }}"""
    elif p2_mode == "own_present":
        phase2 = f"""        for (int de = (int)ru_ptr[j]; de < (int)ru_ptr[j + 1]; de++) {{
            int ob = (int)ru_ob[de];
            int so1 = (int){SLOT_at("(int)bo[ob]")};
            if (so1 == 0) continue;
            int so = so1 - 1;
            ulong dB = ru_delta[de];
{add_b("ob", "dB", "            ")}
            ulong dG = (ulong)(uint){X_at("so")} * dB;
            {G_at("so")} += dG;
{s1_add_so}            tot += dG;
        }}
        for (int de = (int)rc_ptr[j]; de < (int)rc_ptr[j + 1]; de++) {{
            int ob = (int)rc_ob[de];
            int so1 = (int){SLOT_at("(int)bo[ob]")};
            if (so1 == 0) continue;
            int so = so1 - 1;
            if ({X_at("so")} == (int)rc_odv[de]) continue;
{add_b("ob", "rc_delta[de]", "            ")}
        }}"""
    else:  # slot
        phase2 = f"""        for (int de = (int)ru_ptr[j]; de < (int)ru_ptr[j + 1]; de++) {{
            int so1 = (int){SLOT_at("(int)ru_owner[de]")};
            if (so1 == 0) continue;
            int so = so1 - 1;
            ulong dB = ru_delta[de];
            {B_at("so")} += dB;
            ulong dG = (ulong)(uint){X_at("so")} * dB;
            {G_at("so")} += dG;
{s1_add_so}            tot += dG;
        }}
        for (int de = (int)rc_ptr[j]; de < (int)rc_ptr[j + 1]; de++) {{
            int so1 = (int){SLOT_at("(int)rc_owner[de]")};
            if (so1 == 0) continue;
            int so = so1 - 1;
            if ({X_at("so")} == (int)rc_odv[de]) continue;
            {B_at("so")} += rc_delta[de];
        }}"""

    # --- Phase 3: each changed species' own group + gen reactions ---
    if use_chg_cache:
        p3_hdr = "        for (int u = 0; u < nchg; u++) {\n            int c = chg_c[u];\n            int sl = chg_sl[u];\n            int x32 = chg_after[u];"
        p3_app = "chg_app[u] != 0"
    else:
        p3_hdr = f"        for (int p = p_start; p < p_end; p++) {{\n            {load_stoich}\n            int sl = (int){SLOT_at('c')} - 1;\n            int x32 = {X_at('sl')};"
        p3_app = "x32 == dv"

    p3_homo = "                rc += Hc[c] * (ulong)(uint)(x32 - 1);\n" if has_homo else ""
    if not has_pair:
        p3_pair = ""
    elif p2_mode == "own_always":
        p3_pair = f"                int ob = (int)bs[c];\n                if (ob >= 0) rc += {read_b('ob')};\n"
    elif b_own:
        p3_pair = (
            f"                int ob = (int)bs[c];\n"
            f"                if (ob >= 0) {{\n"
            f"                    ulong bv_;\n"
            f"                    if ({p3_app}) {{\n"
            f"                        bv_ = {scratch_call};\n"
            f"{set_b('ob', 'bv_', '                        ')}\n"
            f"                    }} else {{\n"
            f"                        bv_ = {read_b('ob')};\n"
            f"                    }}\n"
            f"                    rc += bv_;\n"
            f"                }}\n"
        )
    else:
        p3_pair = (
            f"                ulong bv_;\n"
            f"                if ({p3_app}) {{\n"
            f"                    bv_ = (op[c] != op[c + 1]) ? {scratch_call} : 0UL;\n"
            f"                    {B_at('sl')} = bv_;\n"
            f"                }} else {{\n"
            f"                    bv_ = {B_at('sl')};\n"
            f"                }}\n"
            f"                rc += bv_;\n"
        )

    s1_add_sl = f"                {S1_at(f'sl >> {blk}')} += d;\n" if not use_skip_s1 else ""

    if has_gen:
        p3_gen = f"""            for (int e = (int)sg_ptr[c]; e < (int)sg_ptr[c + 1]; e++) {{
                int gi = (int)sg_idx[e];
                ulong a_g = mprod_fn((int)gq[gi], {x_slot_args()}, rp, ri);
                ulong old_g = {GEN_w("gi")};
                if (a_g != old_g) {{
                    int k = (int)ggrp[gi];
                    ulong d_g = a_g - old_g;
                    {GEN_w("gi")} = a_g;
                    ulong gs = {FKS_w("2 * k + 1")} + d_g;
                    {FKS_w("2 * k + 1")} = gs;
                    ulong fk = {FKS_w("2 * k")};
                    ulong dt_g = fk * d_g;
                    tot += dt_g;
                    gsum += dt_g;
                    if ({ovf_prod_cond('fk', 'gs')}) ovf = 1;
                }}
            }}"""
    else:
        p3_gen = ""

    if has_obs:
        p3_obs = f"""            if (_rn != 0) {{
                for (int e = (int)sf_ptr[c]; e < (int)sf_ptr[c + 1]; e++) {{
                    int k = (int)sf_idx[e];
                    ulong fk = factor_fn(k{fn_obs_args}, {factor_tbl_args});
                    ulong old_fk = {FKS_w("2 * k")};
                    if (fk != old_fk) {{
                        ulong gs = {FKS_w("2 * k + 1")};
                        {FKS_w("2 * k")} = fk;
                        ulong dt_f = (fk - old_fk) * gs;
                        tot += dt_f;
                        gsum += dt_f;
                        if (fk >= 0x4000000000000000UL || {ovf_prod_cond('fk', 'gs')}) ovf = 1;
                    }}
                }}
            }}"""
    else:
        p3_obs = ""

    p3_rnet_decl = "        int _rn = (int)rnet[j];\n" if has_obs else ""
    if has_own_group:
        p3_own_block = f"""            ulong a = 0UL;
            if (x32 != 0) {{
                ulong rc = Uc[c];
{p3_homo}{p3_pair}                a = (ulong)(uint)x32 * rc;
            }}
            ulong old = {G_at("sl")};
            if (a != old) {{
                ulong d = a - old;
                {G_at("sl")} = a;
{s1_add_sl}                tot += d;
            }}"""
    else:
        p3_own_block = "            (void)sl; (void)x32;"

    phase3 = f"""{p3_rnet_decl}{p3_hdr}
{p3_own_block}
{p3_gen}
{p3_obs}
        }}"""

    # --- Phase 4: free extinguished slots (ONLY executed if any_zero != 0!) ---
    p4_loop_hdr = (
        "            for (int u = 0; u < nchg; u++) {\n                int c = chg_c[u];"
        if use_chg_cache else
        f"            for (int p = p_start; p < p_end; p++) {{\n                int c = { '(int)siv[p].s' if pack_siv else '(int)si[p]' };"
    )
    p4_s1_swap = (
        f"                        if ((sl >> {blk}) != (last >> {blk})) {{\n"
        f"                            {S1_at(f'last >> {blk}')} -= gl;\n"
        f"                            {S1_at(f'sl >> {blk}')} += gl;\n"
        f"                        }}\n"
        if not use_skip_s1 else ""
    )
    phase4 = f"""        if (any_zero != 0) {{
{p4_loop_hdr}
                int sl = (int){SLOT_at("c")} - 1;
                if ({X_at("sl")} == 0) {{
                    int last = n - 1;
                    if (sl != last) {{
                        int cl = (int){SID_at("last")};
                        {SID_at("sl")} = ({sid_msl_t})cl;
                        {f"{B_at('sl')} = {B_at('last')};" if (has_pair and not b_own) else ""}
                        {X_at("sl")} = {X_at("last")};
                        ulong gl = {G_at("last")};
                        {G_at("sl")} = gl;
                        {G_at("last")} = 0UL;
{p4_s1_swap}                        {SLOT_at("cl")} = ({slot_msl_t})(sl + 1);
                    }}
                    {SLOT_at("c")} = 0;
                    n = last;
                }}
            }}
        }}"""

    # Register loads/stores at k_walk entry/exit
    psum_load = f"    ulong psum = {P_at(str(nwords))};" if use_psum_reg else ""
    psum_store = f"    {P_at(str(nwords))} = psum;" if use_psum_reg else ""
    if use_opmask_reg:
        opmask_load = (
            f"    ulong opmask = 0UL;\n"
            f"    for (int _s0 = 0; _s0 < n; _s0++) {{\n"
            f"        int _ob0 = (int)bs[(int){SID_at('_s0')}];\n"
            f"        if (_ob0 >= 0) opmask |= (1UL << (uint)_ob0);\n"
            f"    }}"
        )
    elif use_opmask_mw:
        opmask_load = (
            f"    ulong opm[{n_omw}];\n"
            f"    for (int _ow = 0; _ow < {n_omw}; _ow++) opm[_ow] = 0UL;\n"
            f"    for (int _s0 = 0; _s0 < n; _s0++) {{\n"
            f"        int _ob0 = (int)bs[(int){SID_at('_s0')}];\n"
            f"        if (_ob0 >= 0) opm[(uint)_ob0 >> 6] |= (1UL << ((uint)_ob0 & 63u));\n"
            f"    }}"
        )
    elif use_obmap:
        ld_decls = "\n".join(f"    ulong opm{ow} = 0UL;" for ow in range(n_omw))
        if n_omw == 1:
            ld_sw = "opm0 |= (1UL << (uint)_ob0);"
        else:
            parts = ["uint _ow = (uint)_ob0 >> 6; ulong _bm = 1UL << ((uint)_ob0 & 63u);"]
            for ow in range(n_omw):
                kw = "if" if ow == 0 else ("else if" if ow < n_omw - 1 else "else")
                cond = f" (_ow == {ow}u)" if ow < n_omw - 1 else ""
                parts.append(f"{kw}{cond} opm{ow} |= _bm;")
            ld_sw = "{ " + " ".join(parts) + " }"
        opmask_load = (
            f"{ld_decls}\n"
            f"    for (int _s0 = 0; _s0 < n; _s0++) {{\n"
            f"        int _ob0 = (int)bs[(int){SID_at('_s0')}];\n"
            f"        if (_ob0 >= 0) {ld_sw}\n"
            f"    }}"
        )
    else:
        opmask_load = ""
    if use_reg_b:
        reg_b_load = "\n".join(f"    ulong b_reg_{bi} = B_row[{bi}];" for bi in range(nown))
        reg_b_store = "\n".join(f"    B_row[{bi}] = b_reg_{bi};" for bi in range(nown))
    else:
        reg_b_load = ""
        reg_b_store = ""

    if use_scalar_obs:
        reg_obs_load = "\n".join(f"    long obs_{oi} = {OBS_at(str(oi))};" for oi in range(nobs))
        reg_obs_store = "\n".join(f"    {OBS_at(str(oi))} = obs_{oi};" for oi in range(nobs))
    elif use_reg_obs:
        reg_obs_load = f"    long obs_r[{nobs}];\n    for (int _o = 0; _o < {nobs}; _o++) obs_r[_o] = {OBS_at('_o')};"
        reg_obs_store = f"    for (int _o = 0; _o < {nobs}; _o++) {OBS_at('_o')} = obs_r[_o];"
    else:
        reg_obs_load = ""
        reg_obs_store = ""
    if use_reg_fks:
        reg_fks_load = f"    ulong fks_r[{2 * ngrp}];\n    for (int _k = 0; _k < {2 * ngrp}; _k++) fks_r[_k] = {FKS_at('_k')};"
        reg_fks_store = f"    for (int _k = 0; _k < {2 * ngrp}; _k++) {FKS_at('_k')} = fks_r[_k];"
    else:
        reg_fks_load = ""
        reg_fks_store = ""
    if use_reg_gen:
        reg_gen_load = f"    ulong gen_r[{ngen}];\n    for (int _g = 0; _g < {ngen}; _g++) gen_r[_g] = {GEN_at('_g')};"
        reg_gen_store = f"    for (int _g = 0; _g < {ngen}; _g++) {GEN_at('_g')} = gen_r[_g];"
    else:
        reg_gen_load = ""
        reg_gen_store = ""

    grp_init_walk = (
        f"    ulong gsum = 0UL;\n"
        f"    for (int k = 0; k < {ngrp}; k++) gsum += {FKS_w('2 * k')} * {FKS_w('2 * k + 1')};\n"
        f"    int ovf = 0;"
        if has_grp else ""
    )
    grp_ovf_check = (
        "        if (ovf != 0) {\n            ev = -1099511627776L;\n            tot = 0UL;\n            break;\n        }"
        if has_grp else ""
    )

    walk_body = f"""    long tauticks = _scl.tauticks;
{table_decls()}
{row_decls(include_walk=True)}
    ulong s = S[wid];
    ulong tot = TOT[wid];
    int n = N[wid];
    long t = 0L;
    long ev = 0L;
    ulong mx = 0UL;
{psum_load}
{opmask_load}
{reg_b_load}
{reg_obs_load}
{reg_fks_load}
{reg_gen_load}
{grp_init_walk}
    while (true) {{
        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{
            ev = -1099511627776L;
            tot = 0UL;
            break;
        }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z1 = mix64(s);
{wait_step}
        if (t > tauticks) break;
        s += 0x9E3779B97F4A7C15UL;
        ulong r = mulhi(mix64(s), tot);
        s += 0x9E3779B97F4A7C15UL;
        int j = -1;
{other_sel}
{main_sel}
        if (j < 0) {{
            ev = -2199023255552L;
            tot = 0UL;
            break;
        }}
{phase1}
{phase2}
{phase3}
{phase4}
        if (FC_DO_COUNT != 0L) CNT[(ulong)wid * {max(nr, 1)}UL + (ulong)(uint)j] += 1;
        ev++;
{grp_ovf_check}
    }}
{psum_store}
{reg_b_store}
{reg_obs_store}
{reg_fks_store}
{reg_gen_store}
    S[wid] = s;
    EV[wid] += ev;
    if (mx > MX[wid]) MX[wid] = mx;
    TOT[wid] = tot;
    N[wid] = n;"""

    out.append(f"""
kernel void k_walk(
{params_decl(walk_bufs, ordered=False)})
{{
    uint nw = _scl.nwalkers;
    if (gid >= nw) return;
    uint wid = gid;
{walk_body}
}}

kernel void k_walk_ord(
{params_decl(walk_bufs, ordered=True)})
{{
    uint nw = _scl.nwalkers;
    if (gid >= nw) return;
    uint wid = _ezg_ord[gid];
{walk_body}
}}
""")
    return "\n".join(out), init_bufs, walk_bufs


class _MetalCompactPair(GpuKernelPair):
    """Specialized Metal kernel pair for GpuEngine5 (compact)."""

    _SCAL_PACK = struct.Struct("<qffII")

    def __init__(self, backend, eng, clock_mode: str, nlog_c: np.ndarray, nlog_n: np.ndarray,
                 static_names: list[str], extra_names: list[str], p2_mode: str):
        L = eng.L
        self.L = L
        self.p2_mode = p2_mode
        self.invs = float(np.float32(eng.invs))
        has_homo = bool(int(L.sh_ptr[-1]) > 0)
        has_pair = bool(L.n_pairs > 0)
        static_dict = dict(zip(static_names, eng._static))
        extra_dict = dict(zip(extra_names, eng._extra))
        gc_one = static_dict["gc_one"]
        has_one = bool((gc_one >= 0).any()) and (int((gc_one >= 0).sum()) * 4 >= L.ns)
        has_z = bool(L.nz > 0)
        has_gen = bool(L.ngen > 0)
        has_grp = bool(L.ngrp > 0)
        has_fn = bool(eng.fsrc)
        has_obs = bool(has_fn and L.nobs > 0)
        b_own = p2_mode in ("own_always", "own_mask", "own_mask_mw", "own_present", "own_bitmap", "own_obmap")
        use_fast_binit = (
            has_pair and b_own and (p2_mode != "own_always")
            and (os.environ.get("EZG_COMPACT_FAST_BINIT", "1") != "0")
        )

        blob, self.t_off, tbl_types, pack_siv = _build_compact_tables(
            L, static_dict, extra_dict, p2_mode, has_homo, has_pair, has_one, has_z, has_gen, has_grp,
            has_fn=has_fn, has_obs=has_obs, use_fast_binit=use_fast_binit,
        )
        self.tbl_bytes = len(blob)
        self.tbl = backend.to_device(np.frombuffer(blob, np.uint8))

        slot_msl_t = _metal.msl_type_of(eng.slot_dtype)
        sid_msl_t = _metal.msl_type_of(eng.sid_dtype)
        tbl_qual = "constant" if (os.environ.get("EZG_METAL_COMPACT_CONST_TBL", "0") == "1") else "const device"

        msl, init_bufs, walk_bufs = _emit_compact_msl(
            L, eng.C, eng.blk, eng.nown, p2_mode, set(eng.tr),
            eng._w_G, eng._w_B, eng._w_S1, eng._w_SLOT, eng._w_P,
            slot_msl_t, sid_msl_t,
            self.t_off, tbl_types, pack_siv,
            has_homo, has_pair, has_one, has_z, has_gen, has_grp,
            clock_mode, nlog_c, nlog_n, self.invs, int(L.Zc), tbl_qual=tbl_qual,
            has_fn=has_fn, has_obs=has_obs, fscale=float(eng.fscale),
        )
        self._msl = msl
        self._init_order = init_bufs
        self._walk_order = walk_bufs

        fmt_map = {"ulong": "Q", "long": "q", "int": "i", "uint": "I", "ushort": "H", "uchar": "B"}
        buf_msl_t = {
            "G": "ulong", "B": "ulong", "X": "int", "SID": sid_msl_t, "S1": "ulong",
            "SLOT": slot_msl_t, "P": "ulong", "GEN": "ulong", "OBS": "long", "FKS": "ulong",
            "TOT": "ulong", "N": "int", "S": "ulong", "EV": "long", "MX": "ulong", "CNT": "int",
        }
        init_sig = [(nm, "array", buf_msl_t[nm], fmt_map[buf_msl_t[nm]]) for nm in init_bufs]
        init_sig += [("tbl", "array", "uchar", "B"), ("scl", "bytes", "uchar", "B")]
        walk_sig = [(nm, "array", buf_msl_t[nm], fmt_map[buf_msl_t[nm]]) for nm in walk_bufs]
        walk_sig += [("tbl", "array", "uchar", "B"), ("scl", "bytes", "uchar", "B")]
        walk_ord_sig = list(walk_sig) + [("_ezg_ord", "array", "uint", "I")]

        self.k_init = _metal.MetalKernel(msl, "k_init", init_sig)
        self.k_walk = _metal.MetalKernel(msl, "k_walk", walk_sig, default_fc=((0, 0),))
        self.k_walk_ord = _metal.MetalKernel(msl, "k_walk_ord", walk_ord_sig, default_fc=((0, 0),))
        self._sort_ws = None
        self._launch_lock = threading.RLock()

    def _pack_scalars(self, scalars: dict) -> bytes:
        tau = float(scalars.get("tau", 1.0))
        cs = clock_scale(tau)
        tt = clock_threshold(tau)
        cs_eff = _compute_clkscale_eff(cs, self.invs)
        nw = int(scalars["nwalkers"])
        do_cnt = int(bool(scalars.get("do_count", 0)))
        return self._SCAL_PACK.pack(tt, cs, cs_eff, nw, do_cnt)

    def launch_init(self, blocks, tpb, arrays: dict, scalars: dict):
        raw = self._pack_scalars(scalars)
        with self._launch_lock:
            self.k_init[int(blocks), int(tpb)](*[arrays[nm] for nm in self._init_order], self.tbl, raw)

    def launch_walk(self, blocks, tpb, arrays: dict, scalars: dict, repeat: int = 1):
        do_cnt = int(bool(scalars.get("do_count", 0)))
        fc = ((0, do_cnt),)
        raw = self._pack_scalars(scalars)
        with self._launch_lock:
            self.k_walk.specialize(fc, int(blocks), int(tpb))(
                *[arrays[nm] for nm in self._walk_order], self.tbl, raw, repeat=int(repeat)
            )

    def launch_init_and_walk(self, blocks, tpb, init_arrays, walk_arrays, scalars, chunks=1, gpu_sort=False):
        do_cnt = int(bool(scalars.get("do_count", 0)))
        fc = ((0, do_cnt),)
        raw = self._pack_scalars(scalars)
        nw = int(scalars.get("nwalkers", 0))
        use_sort = bool(gpu_sort and nw > 32)
        with self._launch_lock:
            ops = [{
                "kernel": self.k_init, "blocks": int(blocks), "tpb": int(tpb),
                "args": tuple(init_arrays[nm] for nm in self._init_order) + (self.tbl, raw),
                "fc": None, "tg_bytes": 0, "repeat": 1,
            }]
            if use_sort:
                if self._sort_ws is None:
                    self._sort_ws = MetalSortWorkspace(nw)
                ops.extend(build_metal_sort_ops("tot", walk_arrays["TOT"], nw, self._sort_ws))
                w_args = tuple(walk_arrays[nm] for nm in self._walk_order) + (self.tbl, raw, self._sort_ws.order)
                w_kern = self.k_walk_ord
            else:
                w_args = tuple(walk_arrays[nm] for nm in self._walk_order) + (self.tbl, raw)
                w_kern = self.k_walk
            ops.append({
                "kernel": w_kern, "blocks": int(blocks), "tpb": int(tpb),
                "args": w_args, "fc": fc, "tg_bytes": 0, "repeat": int(chunks),
            })
            _metal.dispatch_batch(ops, single_encoder=True)

    def launch_tiled_segment(self, tiles, tpb, chunks=1, gpu_sort=False):
        with self._launch_lock:
            if gpu_sort and tiles:
                max_nw = max(int(s.get("nwalkers", 0)) for _, _, _, s in tiles)
                if max_nw > 32:
                    if self._sort_ws is None:
                        self._sort_ws = MetalSortWorkspace(max_nw)
                    else:
                        self._sort_ws.ensure(max_nw)
            ops = []
            for blocks, init_arrays, walk_arrays, scalars in tiles:
                do_cnt = int(bool(scalars.get("do_count", 0)))
                fc = ((0, do_cnt),)
                raw = self._pack_scalars(scalars)
                nw = int(scalars.get("nwalkers", 0))
                use_sort = bool(gpu_sort and nw > 32)
                ops.append({
                    "kernel": self.k_init, "blocks": int(blocks), "tpb": int(tpb),
                    "args": tuple(init_arrays[nm] for nm in self._init_order) + (self.tbl, raw),
                    "fc": None, "tg_bytes": 0, "repeat": 1,
                })
                if use_sort:
                    ops.extend(build_metal_sort_ops("tot", walk_arrays["TOT"], nw, self._sort_ws))
                    w_args = tuple(walk_arrays[nm] for nm in self._walk_order) + (self.tbl, raw, self._sort_ws.order)
                    w_kern = self.k_walk_ord
                else:
                    w_args = tuple(walk_arrays[nm] for nm in self._walk_order) + (self.tbl, raw)
                    w_kern = self.k_walk
                ops.append({
                    "kernel": w_kern, "blocks": int(blocks), "tpb": int(tpb),
                    "args": w_args, "fc": fc, "tg_bytes": 0, "repeat": int(chunks),
                })
            _metal.dispatch_batch(ops, single_encoder=True)


def build_metal_compact_pair(backend, eng, static_names: list[str], extra_names: list[str],
                             clock_mode: str, nlog_c: np.ndarray, nlog_n: np.ndarray,
                             p2_mode: str) -> _MetalCompactPair:
    L = eng.L
    tbl_qual_flag = os.environ.get("EZG_METAL_COMPACT_CONST_TBL", "0")
    fast_binit_flag = os.environ.get("EZG_COMPACT_FAST_BINIT", "1")
    h = hashlib.blake2b(digest_size=16)
    h.update(
        f"{eng.m.ns}|{eng.m.nr}|{eng.m.scale_bits}|{eng.C}|{eng.blk}|{eng.nown}|{p2_mode}|{sorted(eng.tr)}|"
        f"{eng._w_G}|{eng._w_B}|{eng._w_S1}|{eng._w_SLOT}|{eng._w_P}|"
        f"{np.dtype(eng.slot_dtype).str}|{np.dtype(eng.sid_dtype).str}|{clock_mode}|{tbl_qual_flag}|{fast_binit_flag}|".encode()
    )
    for arr_m in (eng.m.K, eng.m.rp, eng.m.ri, eng.m.sp, eng.m.si, eng.m.sv):
        a_c = np.ascontiguousarray(arr_m)
        h.update(f"{a_c.dtype.str}|{a_c.shape}|".encode())
        h.update(a_c.tobytes())
    if eng.fsrc or L.ngrp > 0:
        h.update(f"|{eng.fsrc}|{float(eng.fscale)!r}|{eng.nobs}|{eng.ngrp}|".encode())
        for a in eng._extra:
            arr = np.ascontiguousarray(a)
            h.update(f"{arr.dtype.str}|{arr.shape}|".encode())
            h.update(arr.tobytes())
    key = ("metal_compact_v2", h.hexdigest())
    with _COMPACT_CACHE_LOCK:
        pair = _COMPACT_CACHE.get(key)
        if pair is None:
            pair = _MetalCompactPair(
                backend, eng, clock_mode, nlog_c, nlog_n, static_names, extra_names, p2_mode
            )
            _COMPACT_CACHE[key] = pair
        return pair
