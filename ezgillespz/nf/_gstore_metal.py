"""Apple Metal backend for ezgillespz.nf.gstore.

Implements the exact network-free graph store simulator (all variants: base, leaf, uf, delta, coop, instr,
and their combinations) in Metal Shading Language (MSL), with:
  - Compact GPU-private (`STORAGE_PRIVATE`) working state (`int16` indices/counts + `uint32` BFS stamps
    when NM, NSITE, NIMGS <= 32766) cutting per-walker working set >50%, paired with a coalesced 32-lane
    `k_export` fused into the same command buffer so host NumPy views stay 100% bit-exact;
  - Metal `[[function_constant]]` specialization for model dimensions (`NC`, `P`, `R`, `NB`, `HAS_CTX`)
    to unroll hot loops, specialize `div_nc`, and elide unused context checks;
  - 32-lane simdgroup cooperative connectivity search (`coop_finish`) AND 32-lane cooperative exact pair
    fallback (`coop_pair_exact`) eliminating single-lane gel-regime stalls with 100% bit-exact parity;
  - IEEE-754 bit-exact software float64 clock accumulation (`f64_add_pos_f32`) matching CPU float64
    walkers bit-for-bit across arbitrary horizons tau and event counts;
  - `noinline` cold paths (`slot_free`, `merge_uf`, `pair_exact`, `coop_finish`, `coop_pair_exact`)
    to keep `k_walk` register-lean on Apple Silicon AGX.
"""

from __future__ import annotations

import ctypes
import os
import struct
import threading

import numpy as np

from ezgillespz import _metal
from ezgillespz import species_kernel as _sk
from ezgillespz.nf import rule_kernel as _rk

# State arrays in exact Engine.state_names() order (canonical host dtypes)
_STATE_SPECS = (
    ("S",    np.uint64, lambda gm, n: (n,)),
    ("EV",   np.int64,  lambda gm, n: (n,)),
    ("MX",   np.uint64, lambda gm, n: (n,)),
    ("NUL",  np.int64,  lambda gm, n: (n,)),
    ("DRW",  np.int64,  lambda gm, n: (n,)),
    ("ST",   np.int8,   lambda gm, n: (n, gm.NM * gm.NC)),
    ("PR",   np.int32,  lambda gm, n: (n, gm.NM * gm.NC)),
    ("CX",   np.int32,  lambda gm, n: (n, gm.NM)),
    ("CS",   np.int32,  lambda gm, n: (n, gm.NM)),
    ("CM",   np.int32,  lambda gm, n: (n, gm.NM * gm.P)),
    ("MK",   np.int32,  lambda gm, n: (n, gm.NM * gm.P)),
    ("IMG",  np.int32,  lambda gm, n: (n, max(gm.NIMGS, 1))),
    ("IPOS", np.int32,  lambda gm, n: (n, max(gm.NIMGS, 1))),
    ("NIMG", np.int32,  lambda gm, n: (n, gm.P)),
    ("DD",   np.int64,  lambda gm, n: (n, gm.R)),
    ("CUM",  np.uint64, lambda gm, n: (n, gm.R + gm.NB + 1)),
    ("LF",   np.int32,  lambda gm, n: (n, gm.NM)),
    ("NLF",  np.int32,  lambda gm, n: (n,)),
    ("QQ",   np.int32,  lambda gm, n: (n, gm.NM)),
    ("MKS",  np.int64,  lambda gm, n: (n, gm.NM)),
    ("STM",  np.int64,  lambda gm, n: (n,)),
    ("DIR",  np.int32,  lambda gm, n: (n, gm.DMAX)),
    ("SEL",  np.int32,  lambda gm, n: (n, 2)),
    ("JS",   np.int32,  lambda gm, n: (n, gm.CMAX)),
    ("VIS",  np.int64,  lambda gm, n: (n,)),
    ("VMX",  np.int64,  lambda gm, n: (n,)),
    ("VHI",  np.int64,  lambda gm, n: (n, 32)),
    ("UPS",  np.int32,  lambda gm, n: (n, gm.NM)),
    ("NCP",  np.int64,  lambda gm, n: (n,)),
    ("NMT",  np.int64,  lambda gm, n: (n, 3)),
)

# Arrays narrowed to int16 (`short`) or uint32 (`uint`) in compact GPU-private mode
_COMPACT_I16_NAMES = frozenset(("PR", "CX", "CS", "CM", "MK", "IMG", "IPOS", "LF", "QQ", "UPS"))
_COMPACT_U32_NAMES = frozenset(("MKS",))

_STATIC_NAMES = (
    "mtype", "c_name", "t_nc",
    "p_kind", "p_t", "p_cn", "p_sm", "p_bk",
    "x_ptr", "x_name", "x_sm", "x_bk", "x_q",
    "r_pat", "r_kind", "r_act", "r_nprod", "r_bop", "r_K", "r_sh", "r_L",
    "j_ptr", "j_slot", "j_end",
    "o_ptr", "o_code", "o_a", "o_b",
    "at_ptr", "at_pat", "an_ptr", "an_pat", "at_msk", "an_msk",
    "s_cls", "s_rank", "p_cls", "p_off",
    "st0",
)

# Declarative ABI for GStoreParams (identical order in MSL struct and Python struct.pack; 8-byte aligned)
_PARAM_FIELDS = (
    [(f"off_{nm}", "ulong", "Q") for nm, _, _ in _STATE_SPECS]
    + [(f"hoff_{nm}", "ulong", "Q") for nm, _, _ in _STATE_SPECS]
    + [(f"off_{nm}", "ulong", "Q") for nm in _STATIC_NAMES]
    + [
        ("tau_bits",    "ulong", "Q"),
        ("nwalkers",    "int",   "i"),
        ("tau_neg",     "int",   "i"),
        ("NM",          "int",   "i"),
        ("NC",          "int",   "i"),
        ("P",           "int",   "i"),
        ("R",           "int",   "i"),
        ("NB",          "int",   "i"),
        ("NSITE",       "int",   "i"),
        ("NIMGS_ALLOC", "int",   "i"),
        ("DMAX",        "int",   "i"),
        ("CMAX",        "int",   "i"),
        ("CUM_STRIDE",  "int",   "i"),
        ("nc_mul",      "uint",  "I"),
        ("nc_sh",       "uint",  "I"),
        ("invs",        "float", "f"),
        ("invs_eff",    "float", "f"),
    ]
)

_PARAM_STRUCT_FMT = "<" + "".join(fmt for _, _, fmt in _PARAM_FIELDS)
_PARAM_STRUCT_BYTES = struct.calcsize(_PARAM_STRUCT_FMT)

# Byte offsets for in-place tau updates in GStoreParams (avoids repacking 115 fields per run())
_TAU_BITS_OFF = struct.calcsize("<" + "".join(fmt for nm, _, fmt in _PARAM_FIELDS[:len(_STATE_SPECS) * 2 + len(_STATIC_NAMES)]))
_TAU_NEG_OFF = _TAU_BITS_OFF + 12  # after tau_bits (8B) + nwalkers (4B)


def update_params_tau(prm_view: np.ndarray, tau: float) -> None:
    """Patch only tau_bits and tau_neg in place inside the mapped GStoreParams buffer."""
    tau_f64 = float(tau)
    tau_neg = 1 if tau_f64 < 0.0 else 0
    tau_bits = 0 if tau_f64 <= 0.0 else int(np.float64(tau_f64).view(np.uint64))
    struct.pack_into("<Q", prm_view, _TAU_BITS_OFF, tau_bits)
    struct.pack_into("<i", prm_view, _TAU_NEG_OFF, tau_neg)


def can_use_compact(gm) -> bool:
    """True when all graph indices, complex counts, and image counts fit losslessly in int16."""
    if os.environ.get("EZG_GSTORE_COMPACT", "1").strip().lower() in ("0", "off", "false"):
        return False
    return (
        int(gm.NM) <= 32766
        and int(gm.NSITE) <= 32766
        and int(gm.NIMGS) <= 32766
        and int(gm.NC) <= 32766
    )


def _magic_u32_div(d: int) -> tuple[int, int]:
    """Return (mul, sh) such that for all 0 <= s < 2^31:
    s // d == (s >> sh) if mul == 0 else mulhi_u32(s, mul) >> sh.
    """
    if (d & (d - 1)) == 0:
        return 0, d.bit_length() - 1
    sh = d.bit_length() - 1
    m = ((1 << (32 + sh)) + d - 1) // d
    return m, sh


class _MetalBufferOwner:
    """Keeps a MetalArray alive for as long as any NumPy view derived from it exists."""

    def __init__(self, ma: _metal.MetalArray):
        self._ma = ma
        ptr = ma._lib.mrt_contents(ma._ptr)
        raw_t = ctypes.c_ubyte * max(ma.nbytes, 1)
        self._raw = raw_t.from_address(ptr)
        self.__array_interface__ = {
            "shape": (ma.nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def alloc_packed_state(gm, n: int, zero: bool = True, rt=_metal):
    """Allocate one 64-byte-aligned shared MetalArray for all 30 canonical walker state arrays (rt: the runtime that
    holds it, `_metal` or, on AMD, `_hip_nf`, whose host view keeps its own memory alive).

    Returns (metal_buf, views_dict, offsets_dict).
    """
    offsets = {}
    layouts = []
    cur = 0
    for nm, dt, shape_fn in _STATE_SPECS:
        cur = (cur + 63) & ~63
        shape = shape_fn(gm, n)
        dtype = np.dtype(dt)
        nbytes = int(np.prod(shape)) * dtype.itemsize
        offsets[nm] = cur
        layouts.append((nm, dtype, shape, cur, nbytes))
        cur += max(nbytes, 1)
    total = (cur + 63) & ~63
    buf = rt.device_array(total, np.uint8, zero=bool(zero))
    base = np.array(_MetalBufferOwner(buf), copy=False) if rt is _metal else buf._mapped_view()
    views = {}
    for nm, dtype, shape, off, nbytes in layouts:
        views[nm] = base[off:off + nbytes].view(dtype).reshape(shape)
    return buf, views, offsets


def alloc_compact_private_state(gm, n: int, rt=_metal):
    """Allocate one 64-byte-aligned GPU-private MetalArray with int16 indices & uint32 BFS stamps.

    Returns (metal_buf, offsets_dict).
    """
    offsets = {}
    cur = 0
    for nm, dt, shape_fn in _STATE_SPECS:
        cur = (cur + 63) & ~63
        shape = shape_fn(gm, n)
        if nm in _COMPACT_I16_NAMES:
            dtype = np.dtype(np.int16)
        elif nm in _COMPACT_U32_NAMES:
            dtype = np.dtype(np.uint32)
        else:
            dtype = np.dtype(dt)
        nbytes = int(np.prod(shape)) * dtype.itemsize
        offsets[nm] = cur
        cur += max(nbytes, 1)
    total = (cur + 63) & ~63
    buf = rt.device_array(total, np.uint8, storage_mode=rt.STORAGE_PRIVATE, zero=False)
    return buf, offsets


def pack_static_tables(gm, rt=_metal):
    """Pack all 38 model tables + st0 into one 8-byte-aligned read-only MetalArray."""
    cached = getattr(gm, "_metal_static_blob", None)
    if cached is not None:
        blob_bytes, offsets = cached
    else:
        blob = bytearray()
        offsets = {}
        for nm in _STATIC_NAMES:
            while len(blob) % 8:
                blob.append(0)
            offsets[nm] = len(blob)
            arr = gm.st0 if nm == "st0" else gm.tab[nm]
            blob += np.ascontiguousarray(arr).tobytes()
        while len(blob) % 8:
            blob.append(0)
        blob_bytes = bytes(blob)
        gm._metal_static_blob = (blob_bytes, offsets)
    buf = rt.to_device(np.frombuffer(blob_bytes, np.uint8))
    return buf, offsets


def pack_params(state_offs: dict, table_offs: dict, gm, n: int, tau: float,
                host_offs: dict | None = None) -> bytes:
    """Pack GStoreParams struct bytes matching the MSL definition."""
    tau_f64 = float(tau)
    tau_neg = 1 if tau_f64 < 0.0 else 0
    tau_bits = 0 if tau_f64 <= 0.0 else int(np.float64(tau_f64).view(np.uint64))
    nc_mul, nc_sh = _magic_u32_div(int(gm.NC))
    h_offs = state_offs if host_offs is None else host_offs
    vals = [state_offs[nm] for nm, _, _ in _STATE_SPECS]
    vals += [h_offs[nm] for nm, _, _ in _STATE_SPECS]
    vals += [table_offs[nm] for nm in _STATIC_NAMES]
    invs_f = float(np.float32(gm.invs))
    # Exact fused wait-time multiplier when invs is a normal power of two (2^-sb, -30 <= sb <= 120):
    # (rawE * 2^-30) / (ftot * 2^-sb) == (rawE / ftot) * 2^(sb - 30) bit-for-bit in IEEE-754 float32.
    sb = getattr(gm, "scale_bits", getattr(gm, "bits", None))
    if sb is not None and -30 <= int(sb) <= 120 and invs_f == float(np.float32(2.0 ** (-int(sb)))):
        invs_eff = float(np.float32(2.0 ** (int(sb) - 30)))
    else:
        invs_eff = 0.0
    vals += [
        tau_bits,
        int(n),
        tau_neg,
        int(gm.NM),
        int(gm.NC),
        int(gm.P),
        int(gm.R),
        int(gm.NB),
        int(gm.NSITE),
        int(max(gm.NIMGS, 1)),
        int(gm.DMAX),
        int(gm.CMAX),
        int(gm.R + gm.NB + 1),
        int(nc_mul),
        int(nc_sh),
        invs_f,
        invs_eff,
    ]
    return struct.pack(_PARAM_STRUCT_FMT, *vals)


_PTBL_NAMES = ("PI", "K_TAB", "SH_TAB", "L_TAB", "T_BREAK", "THIN_THR")

_PARAM_EXTRA_FIELDS = [
    ("poff_PI",       "ulong", "Q"),
    ("poff_K_TAB",    "ulong", "Q"),
    ("poff_SH_TAB",   "ulong", "Q"),
    ("poff_L_TAB",    "ulong", "Q"),
    ("poff_T_BREAK",  "ulong", "Q"),
    ("poff_THIN_THR", "ulong", "Q"),
    ("t0_bits",       "ulong", "Q"),
    ("K_SETS",        "int",   "i"),
    ("M_SEGS",        "int",   "i"),
]


def emit_msl(
    flags: tuple[int, int, int, int, int],
    bud: int,
    jmax: int,
    compact: int = 1,
    lanes: int = 1,
    has_params: int = 0,
    has_tv: int = 0,
) -> str:
    """Emit complete MSL source for gstore (k_init, k_walk, optional k_recalc, optional k_export)."""
    from ezgillespz._py2msl import agx_nlog_msl_helpers, agx_clock_msl_helpers
    from ezgillespz.nf._f64_msl import F64_CLOCK_MSL

    hp = int(bool(has_params))
    htv = int(bool(has_tv))
    if htv and not hp:
        raise ValueError("has_tv=1 requires has_params=1")

    leaf, instr, uf, delta, coop = (int(x) for x in flags)
    fields = list(_PARAM_FIELDS) + (_PARAM_EXTRA_FIELDS if hp else [])
    struct_lines = "\n".join(f"    {mtype} {nm};" for nm, mtype, _ in fields)
    agx_helpers = agx_nlog_msl_helpers() + agx_clock_msl_helpers(u64_to_f32=True, fast_ticks=False) + F64_CLOCK_MSL
    ctx_pt = "\n    const device uchar* pt;" if hp else ""

    header = f"""#include <metal_stdlib>
using namespace metal;

#define LEAF       {leaf}
#define INSTR      {instr}
#define UF         {uf}
#define DELTA      {delta}
#define COOP       {coop}
#define COMPACT    {int(compact)}
#define LANES      {int(lanes)}
#define LANES_SH   {int(lanes).bit_length() - 1}
#define LANES_M    {int(lanes) - 1}
#define LANES_BM   0x{((1 << int(lanes)) - 1):08X}u
#define BUD        {int(bud)}
#define JMAX       {int(jmax)}L
#define HAS_PARAMS {hp}
#define HAS_TV     {htv}

#if COMPACT
typedef short idx_t;
typedef uint  mks_t;
#else
typedef int   idx_t;
typedef long  mks_t;
#endif

constant long FC_NC      [[function_constant(0)]];
constant long FC_P       [[function_constant(1)]];
constant long FC_R       [[function_constant(2)]];
constant long FC_NB      [[function_constant(3)]];
constant long FC_HAS_CTX [[function_constant(4)]];

#define GET_NC() (FC_NC > 0L ? (int)FC_NC : ctx.p->NC)
#define GET_P()  (FC_P  > 0L ? (int)FC_P  : ctx.p->P)
#define GET_R()  (FC_R  > 0L ? (int)FC_R  : ctx.p->R)
#define GET_NB() (FC_NB > 0L ? (int)FC_NB : ctx.p->NB)

#define BLK            {int(_rk.INCR_BLOCK)}
#define OVERFLOW_FLAG  ({int(_sk.OVERFLOW)}L)
#define BADSEL_FLAG    ({int(_sk.BADSEL)}L)
#define LIMIT_RATE     0x{int(_sk.LIMIT):016X}UL
#define GAMMA          0x{int(_sk.GAMMA):016X}UL
#define MIX_M1         0x{int(_sk.M1):016X}UL
#define MIX_M2         0x{int(_sk.M2):016X}UL

#define NLOG_Q    {float(_sk.NLOG_Q)!r}f

#define C_EV        0L
#define C_DONE      1L
#define C_PARK      2L
#define C_NULL      3L
#define C_PARK_PAIR 4L
#define C_CONT      5L
#define C_CONT_PAIR 6L
#define C_THIN      7L

{agx_helpers}

struct GStoreParams {{
{struct_lines}
}};

struct Ctx {{
    device uchar* st;
    constant uchar* tb;
    constant GStoreParams* p;{ctx_pt}
}};
"""
    return header + _MSL_BODY


_MSL_BODY = r"""
// Typed buffer accessors (keep register pressure low: only 3 base pointers in Ctx)
#define S_PTR       ((device ulong*)(ctx.st + ctx.p->off_S))
#define EV_PTR      ((device long*)(ctx.st + ctx.p->off_EV))
#define MX_PTR      ((device ulong*)(ctx.st + ctx.p->off_MX))
#define NUL_PTR     ((device long*)(ctx.st + ctx.p->off_NUL))
#define DRW_PTR     ((device long*)(ctx.st + ctx.p->off_DRW))
#define ST_PTR      ((device char*)(ctx.st + ctx.p->off_ST))
#define PR_PTR      ((device idx_t*)(ctx.st + ctx.p->off_PR))
#define CX_PTR      ((device idx_t*)(ctx.st + ctx.p->off_CX))
#define CS_PTR      ((device idx_t*)(ctx.st + ctx.p->off_CS))
#define CM_PTR      ((device idx_t*)(ctx.st + ctx.p->off_CM))
#define MK_PTR      ((device idx_t*)(ctx.st + ctx.p->off_MK))
#define IMG_PTR     ((device idx_t*)(ctx.st + ctx.p->off_IMG))
#define IPOS_PTR    ((device idx_t*)(ctx.st + ctx.p->off_IPOS))
#define NIMG_PTR    ((device int*)(ctx.st + ctx.p->off_NIMG))
#define DD_PTR      ((device long*)(ctx.st + ctx.p->off_DD))
#define CUM_PTR     ((device ulong*)(ctx.st + ctx.p->off_CUM))
#define LF_PTR      ((device idx_t*)(ctx.st + ctx.p->off_LF))
#define NLF_PTR     ((device int*)(ctx.st + ctx.p->off_NLF))
#define QQ_PTR      ((device idx_t*)(ctx.st + ctx.p->off_QQ))
#define MKS_PTR     ((device mks_t*)(ctx.st + ctx.p->off_MKS))
#define STM_PTR     ((device long*)(ctx.st + ctx.p->off_STM))
#define DIR_PTR     ((device int*)(ctx.st + ctx.p->off_DIR))
#define SEL_PTR     ((device int*)(ctx.st + ctx.p->off_SEL))
#define JS_PTR      ((device int*)(ctx.st + ctx.p->off_JS))
#define VIS_PTR     ((device long*)(ctx.st + ctx.p->off_VIS))
#define VMX_PTR     ((device long*)(ctx.st + ctx.p->off_VMX))
#define VHI_PTR     ((device long*)(ctx.st + ctx.p->off_VHI))
#define UPS_PTR     ((device idx_t*)(ctx.st + ctx.p->off_UPS))
#define NCP_PTR     ((device long*)(ctx.st + ctx.p->off_NCP))
#define NMT_PTR     ((device long*)(ctx.st + ctx.p->off_NMT))

#define MTYPE_PTR   ((constant int*)(ctx.tb + ctx.p->off_mtype))
#define C_NAME_PTR  ((constant int*)(ctx.tb + ctx.p->off_c_name))
#define T_NC_PTR    ((constant int*)(ctx.tb + ctx.p->off_t_nc))
#define P_KIND_PTR  ((constant int*)(ctx.tb + ctx.p->off_p_kind))
#define P_T_PTR     ((constant int*)(ctx.tb + ctx.p->off_p_t))
#define P_CN_PTR    ((constant int*)(ctx.tb + ctx.p->off_p_cn))
#define P_SM_PTR    ((constant ulong*)(ctx.tb + ctx.p->off_p_sm))
#define P_BK_PTR    ((constant int*)(ctx.tb + ctx.p->off_p_bk))
#define X_PTR_PTR   ((constant int*)(ctx.tb + ctx.p->off_x_ptr))
#define X_NAME_PTR  ((constant int*)(ctx.tb + ctx.p->off_x_name))
#define X_SM_PTR    ((constant ulong*)(ctx.tb + ctx.p->off_x_sm))
#define X_BK_PTR    ((constant int*)(ctx.tb + ctx.p->off_x_bk))
#define X_Q_PTR     ((constant int*)(ctx.tb + ctx.p->off_x_q))
#define R_PAT_PTR   ((constant int*)(ctx.tb + ctx.p->off_r_pat))
#define R_KIND_PTR  ((constant int*)(ctx.tb + ctx.p->off_r_kind))
#define R_ACT_PTR   ((constant int*)(ctx.tb + ctx.p->off_r_act))
#define R_NPROD_PTR ((constant int*)(ctx.tb + ctx.p->off_r_nprod))
#define R_BOP_PTR   ((constant int*)(ctx.tb + ctx.p->off_r_bop))
#define R_K_PTR     ((constant ulong*)(ctx.tb + ctx.p->off_r_K))
#define R_SH_PTR    ((constant int*)(ctx.tb + ctx.p->off_r_sh))
#define R_L_PTR     ((constant ulong*)(ctx.tb + ctx.p->off_r_L))
#define J_PTR_PTR   ((constant int*)(ctx.tb + ctx.p->off_j_ptr))
#define J_SLOT_PTR  ((constant int*)(ctx.tb + ctx.p->off_j_slot))
#define J_END_PTR   ((constant int*)(ctx.tb + ctx.p->off_j_end))
#define O_PTR_PTR   ((constant int*)(ctx.tb + ctx.p->off_o_ptr))
#define O_CODE_PTR  ((constant int*)(ctx.tb + ctx.p->off_o_code))
#define O_A_PTR     ((constant int*)(ctx.tb + ctx.p->off_o_a))
#define O_B_PTR     ((constant int*)(ctx.tb + ctx.p->off_o_b))
#define AT_MSK_PTR  ((constant ulong*)(ctx.tb + ctx.p->off_at_msk))
#define AN_MSK_PTR  ((constant ulong*)(ctx.tb + ctx.p->off_an_msk))
#define S_CLS_PTR   ((constant int*)(ctx.tb + ctx.p->off_s_cls))
#define S_RANK_PTR  ((constant int*)(ctx.tb + ctx.p->off_s_rank))
#define P_CLS_PTR   ((constant int*)(ctx.tb + ctx.p->off_p_cls))
#define P_OFF_PTR   ((constant long*)(ctx.tb + ctx.p->off_p_off))
#define ST0_PTR     ((constant char*)(ctx.tb + ctx.p->off_st0))
#if HAS_PARAMS
#define PI_PTR       ((const device int*)(ctx.pt + ctx.p->poff_PI))
#define K_TAB_PTR    ((const device ulong*)(ctx.pt + ctx.p->poff_K_TAB))
#define SH_TAB_PTR   ((const device int*)(ctx.pt + ctx.p->poff_SH_TAB))
#define L_TAB_PTR    ((const device ulong*)(ctx.pt + ctx.p->poff_L_TAB))
#define T_BREAK_PTR  ((const device ulong*)(ctx.pt + ctx.p->poff_T_BREAK))
#define THIN_THR_PTR ((const device ulong*)(ctx.pt + ctx.p->poff_THIN_THR))
#endif

// ----------------------------------------------------------------------------- primitives
inline int div_nc(Ctx ctx, int s) {
    uint u = (uint)s;
    if (FC_NC == 1) return s;
    if (FC_NC == 2) return (int)(u >> 1u);
    if (FC_NC == 3) return (int)(mulhi(u, 0xAAAAAAABu) >> 1u);
    if (FC_NC == 4) return (int)(u >> 2u);
    if (FC_NC == 8) return (int)(u >> 3u);
    uint m = ctx.p->nc_mul;
    uint sh = ctx.p->nc_sh;
    return (int)((m == 0u) ? (u >> sh) : (mulhi(u, m) >> sh));
}

inline ulong mix64(ulong s) {
    ulong z = s;
    z = (z ^ (z >> 30UL)) * MIX_M1;
    z = (z ^ (z >> 27UL)) * MIX_M2;
    return z ^ (z >> 31UL);
}

inline float wait_dt(Ctx ctx, ulong z1, ulong tot) {
    float rawE = _nlog_rawE(z1 >> 40UL);
    float ftot = _u64_to_f32_lt62(tot);
    float ie = ctx.p->invs_eff;
    return (ie != 0.0f) ? ((rawE / ftot) * ie) : ((rawE * NLOG_Q) / (ftot * ctx.p->invs));
}

inline ulong krate(ulong a, ulong k, int sh) {
    if (sh == 0) return a * k;
    ulong lo = a * k;
    ulong hi = mulhi(a, k);
    ulong h = 1UL << (ulong)(sh - 1);
    ulong lo2 = lo + h;
    if (lo2 < lo) hi += 1UL;
    ulong out = (hi << (ulong)(64 - sh)) | (lo2 >> (ulong)sh);
    if (out == 0UL && a != 0UL) out = 1UL;
    return out;
}

#if HAS_TV
inline int thin_accept(Ctx ctx, int i, int r, ulong t, thread ulong& s) {
    int M = ctx.p->M_SEGS;
    int R = GET_R();
    int pi = PI_PTR[i];
    f64_t t_abs = f64_add(ctx.p->t0_bits, t);
    const device ulong* tbr = T_BREAK_PTR;
    int lo = 0;
    int hi = M;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (f64_le(tbr[mid], t_abs)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int seg = lo - 1;
    if (seg < 0) return -1;
    ulong thr = THIN_THR_PTR[((long)pi * (long)M + (long)seg) * (long)R + (long)r];
    if (thr == 0UL) return 0;
    if (thr != 0xFFFFFFFFFFFFFFFFUL) {
        s = s + GAMMA;
        if (mix64(s) >= thr) return 0;
    }
    return 1;
}
#endif

// ----------------------------------------------------------------------------- graph store helpers
inline int ctxok(Ctx ctx, int i, int m, int excl, int e0, int e1) {
    if (!FC_HAS_CTX || e0 >= e1) return 1;
    int NC = GET_NC();
    long base_s = (long)i * (long)ctx.p->NSITE;
    int t = MTYPE_PTR[m];
    int nc = T_NC_PTR[t];
    device const char* ST = ST_PTR + base_s;
    device const idx_t* PR = PR_PTR + base_s;
    for (int e = e0; e < e1; ++e) {
        int want = X_Q_PTR[e];
        int nid = X_NAME_PTR[e];
        ulong sm = X_SM_PTR[e];
        int bk = X_BK_PTR[e];
        int got = 0;
        for (int c = 0; c < nc; ++c) {
            int s = m * NC + c;
            if (s == excl) continue;
            if (C_NAME_PTR[t * NC + c] != nid) continue;
            if (((sm >> (ulong)(int)ST[s]) & 1UL) == 0UL) continue;
            if (bk == 1) {
                if ((int)PR[s] >= 0) continue;
            } else if (bk == 2) {
                if ((int)PR[s] < 0) continue;
            }
            got += 1;
            if (got >= want) break;
        }
        if (got < want) return 0;
    }
    return 1;
}

inline int match_site(Ctx ctx, int i, int p, int s) {
    int NC = GET_NC();
    long base_s = (long)i * (long)ctx.p->NSITE;
    int m = div_nc(ctx, s);
    int c = s - m * NC;
    int t = MTYPE_PTR[m];
    if (t != P_T_PTR[p * 2]) return 0;
    if (C_NAME_PTR[t * NC + c] != P_CN_PTR[p * 2]) return 0;
    device const char* ST = ST_PTR + base_s;
    device const idx_t* PR = PR_PTR + base_s;
    if (((P_SM_PTR[p * 2] >> (ulong)(int)ST[s]) & 1UL) == 0UL) return 0;
    int bk = P_BK_PTR[p * 2];
    int prs = (int)PR[s];
    if (bk == 1) {
        if (prs >= 0) return 0;
    } else if (bk == 2) {
        if (prs < 0) return 0;
    }
    if (FC_HAS_CTX && ctxok(ctx, i, m, s, X_PTR_PTR[2 * p], X_PTR_PTR[2 * p + 1]) == 0)
        return 0;
    if (P_KIND_PTR[p] == 1) {
        int s1 = prs;
        if (s1 < 0) return 0;
        int m1 = div_nc(ctx, s1);
        if (m1 == m) return 0;
        int c1 = s1 - m1 * NC;
        int t1 = MTYPE_PTR[m1];
        if (t1 != P_T_PTR[p * 2 + 1]) return 0;
        if (C_NAME_PTR[t1 * NC + c1] != P_CN_PTR[p * 2 + 1]) return 0;
        if (((P_SM_PTR[p * 2 + 1] >> (ulong)(int)ST[s1]) & 1UL) == 0UL) return 0;
        if (FC_HAS_CTX && ctxok(ctx, i, m1, s1, X_PTR_PTR[2 * p + 1], X_PTR_PTR[2 * p + 2]) == 0)
            return 0;
    }
    return 1;
}

inline int cxof(Ctx ctx, int i, int m) {
    long base_m = (long)i * (long)ctx.p->NM;
    device idx_t* CX = CX_PTR + base_m;
    if (UF == 0) return (int)CX[m];
    device idx_t* UPS = UPS_PTR + base_m;
    int a = (int)CX[m];
    int pa = (int)UPS[a];
    if (pa != a) {
        do {
            int g = (int)UPS[pa];
            UPS[a] = (idx_t)g;
            a = g;
            pa = (int)UPS[a];
        } while (pa != a);
        CX[m] = (idx_t)a;
    }
    return a;
}

inline int cxof_ro(Ctx ctx, int i, int m) {
    long base_m = (long)i * (long)ctx.p->NM;
    device const idx_t* CX = CX_PTR + base_m;
    if (UF == 0) return (int)CX[m];
    device const idx_t* UPS = UPS_PTR + base_m;
    int a = (int)CX[m];
    int pa = (int)UPS[a];
    while (pa != a) {
        a = pa;
        pa = (int)UPS[a];
    }
    return a;
}

static __attribute__((noinline)) void slot_free(Ctx ctx, int i) {
    int NM = ctx.p->NM;
    long base_m = (long)i * (long)NM;
    for (int m = 0; m < NM; ++m) {
        cxof(ctx, i, m);
    }
    device idx_t* UPS = UPS_PTR + base_m;
    device const idx_t* CS = CS_PTR + base_m;
    device idx_t* LF = LF_PTR + base_m;
    int n = 0;
    for (int a = 0; a < NM; ++a) {
        UPS[a] = (idx_t)a;
        if ((int)CS[a] == 0) {
            LF[n] = (idx_t)a;
            n += 1;
        }
    }
    NLF_PTR[i] = n;
    if (INSTR == 1) {
        NCP_PTR[i] += 1L;
    }
}

inline void cm_add(Ctx ctx, int i, int lab, int p, long d) {
    if (d == 0L) return;
    int NM = ctx.p->NM;
    int P = GET_P();
    int R = GET_R();
    device idx_t* CM = CM_PTR + (long)i * (long)(NM * P);
    device long* DD = DD_PTR + (long)i * (long)R;
    long cur = (long)CM[lab * P + p];
    for (int r = 0; r < R; ++r) {
        if (R_KIND_PTR[r] != 2) continue;
        int p1 = R_PAT_PTR[r * 2];
        int p2 = R_PAT_PTR[r * 2 + 1];
        if (p1 == p && p2 == p) {
            DD[r] += d * (2L * cur + d);
        } else if (p1 == p) {
            DD[r] += d * (long)CM[lab * P + p2];
        } else if (p2 == p) {
            DD[r] += d * (long)CM[lab * P + p1];
        }
    }
    CM[lab * P + p] = (idx_t)(cur + d);
}

static __attribute__((noinline)) int merge_uf(Ctx ctx, int i, int ra, int rb) {
    int NM = ctx.p->NM;
    int P = GET_P();
    long base_m = (long)i * (long)NM;
    device idx_t* CS = CS_PTR + base_m;
    device idx_t* CM = CM_PTR + (long)i * (long)(NM * P);
    device idx_t* UPS = UPS_PTR + base_m;
    int small = ra;
    int big = rb;
    if ((int)CS[ra] > (int)CS[rb] || ((int)CS[ra] == (int)CS[rb] && ra < rb)) {
        small = rb;
        big = ra;
    }
    for (int p = 0; p < P; ++p) {
        long v = (long)CM[small * P + p];
        if (v != 0L) {
            cm_add(ctx, i, small, p, -v);
            cm_add(ctx, i, big, p, v);
        }
    }
    CS[big] = (idx_t)((int)CS[big] + (int)CS[small]);
    CS[small] = (idx_t)0;
    UPS[small] = (idx_t)big;
    return big;
}

struct PairOut {
    ulong s;
    int a;
    int bb;
};

static __attribute__((noinline)) PairOut pair_exact(Ctx ctx, int i, ulong s, int r, int p1, int p2) {
    int NM = ctx.p->NM;
    int P = GET_P();
    int R = GET_R();
    device const int* NIMG = NIMG_PTR + (long)i * (long)P;
    device const idx_t* IMG = IMG_PTR + (long)i * (long)ctx.p->NIMGS_ALLOC;
    device const idx_t* CM = CM_PTR + (long)i * (long)(NM * P);
    device const long* DD = DD_PTR + (long)i * (long)R;
    long n1 = (long)NIMG[p1];
    long n2 = (long)NIMG[p2];
    long W = n1 * n2 - DD[r];
    int o1 = (int)P_OFF_PTR[p1];
    int o2 = (int)P_OFF_PTR[p2];
    s = s + GAMMA;
    long u = (long)mulhi(mix64(s), (ulong)W);
    int a = -1;
    int la = -1;
    long wa = 0L;
    for (int k = 0; k < (int)n1; ++k) {
        a = (int)IMG[o1 + k];
        la = cxof(ctx, i, div_nc(ctx, a));
        wa = n2 - (long)CM[la * P + p2];
        if (u < wa) break;
        u -= wa;
    }
    s = s + GAMMA;
    long v = (long)mulhi(mix64(s), (ulong)wa);
    int bb = -1;
    for (int k = 0; k < (int)n2; ++k) {
        bb = (int)IMG[o2 + k];
        if (cxof(ctx, i, div_nc(ctx, bb)) != la) {
            if (v == 0L) break;
            v -= 1L;
        }
    }
    return {s, a, bb};
}

inline void strip_mol(Ctx ctx, int i, int m) {
    int NM = ctx.p->NM;
    int NC = GET_NC();
    int P = GET_P();
    int t = MTYPE_PTR[m];
    int nc = T_NC_PTR[t];
    int lab = cxof(ctx, i, m);
    long base_img = (long)i * (long)ctx.p->NIMGS_ALLOC;
    device idx_t* IMG = IMG_PTR + base_img;
    device idx_t* IPOS = IPOS_PTR + base_img;
    device int* NIMG = NIMG_PTR + (long)i * (long)P;
    device idx_t* MK = MK_PTR + (long)i * (long)(NM * P);
    int s_base = m * NC;
    for (int p = 0; p < P; ++p) {
        if (t != P_T_PTR[p * 2]) continue;
        int mk_cur = (int)MK[m * P + p];
        if (mk_cur == 0) continue;
        int po = (int)P_OFF_PTR[p];
        int pc = P_CLS_PTR[p];
        int n = NIMG[p];
        int removed = 0;
        for (int c = 0; c < nc; ++c) {
            int s = s_base + c;
            if (S_CLS_PTR[s] != pc) continue;
            int sr = S_RANK_PTR[s];
            int k = (int)IPOS[po + sr];
            if (k < 0) continue;
            n -= 1;
            int last = (int)IMG[po + n];
            IMG[po + k] = (idx_t)last;
            IPOS[po + S_RANK_PTR[last]] = (idx_t)k;
            IMG[po + n] = (idx_t)(-1);
            IPOS[po + sr] = (idx_t)(-1);
            removed += 1;
            if (removed == mk_cur) break;
        }
        if (removed > 0) {
            NIMG[p] = n;
            if (INSTR == 1) {
                NMT_PTR[(long)i * 3L + 1L] += (long)removed;
            }
            MK[m * P + p] = (idx_t)(mk_cur - removed);
            cm_add(ctx, i, lab, p, -(long)removed);
        }
    }
}

inline void fill_mol(Ctx ctx, int i, int m) {
    int NM = ctx.p->NM;
    int NC = GET_NC();
    int P = GET_P();
    int t = MTYPE_PTR[m];
    int nc = T_NC_PTR[t];
    int lab = cxof(ctx, i, m);
    long base_img = (long)i * (long)ctx.p->NIMGS_ALLOC;
    device idx_t* IMG = IMG_PTR + base_img;
    device idx_t* IPOS = IPOS_PTR + base_img;
    device int* NIMG = NIMG_PTR + (long)i * (long)P;
    device idx_t* MK = MK_PTR + (long)i * (long)(NM * P);
    long base_s = (long)i * (long)ctx.p->NSITE;
    device const char* ST = ST_PTR + base_s;
    device const idx_t* PR = PR_PTR + base_s;
    int s_base = m * NC;
    constant int* cn_t = C_NAME_PTR + t * NC;
    for (int p = 0; p < P; ++p) {
        if (INSTR == 0 && t != P_T_PTR[p * 2]) continue;
        int po = (int)P_OFF_PTR[p];
        int added = 0;
        int n = NIMG[p];
        int p_cn = P_CN_PTR[p * 2];
        ulong p_sm = P_SM_PTR[p * 2];
        int p_bk = P_BK_PTR[p * 2];
        int p_kind = P_KIND_PTR[p];
        int xe0 = FC_HAS_CTX ? X_PTR_PTR[2 * p] : 0;
        int xe1 = FC_HAS_CTX ? X_PTR_PTR[2 * p + 1] : 0;
        for (int c = 0; c < nc; ++c) {
            int s = s_base + c;
            if (INSTR == 1) {
                NMT_PTR[(long)i * 3L + 0L] += 1L;
            }
            int ok = 1;
            if (INSTR == 1 && t != P_T_PTR[p * 2]) ok = 0;
            else if (cn_t[c] != p_cn) ok = 0;
            else if (((p_sm >> (ulong)(int)ST[s]) & 1UL) == 0UL) ok = 0;
            else if (p_bk == 1 && (int)PR[s] >= 0) ok = 0;
            else if (p_bk == 2 && (int)PR[s] < 0) ok = 0;
            else if (FC_HAS_CTX && xe0 < xe1 && ctxok(ctx, i, m, s, xe0, xe1) == 0) ok = 0;
            else if (p_kind == 1) {
                int s1 = (int)PR[s];
                if (s1 < 0) ok = 0;
                else {
                    int m1 = div_nc(ctx, s1);
                    int c1 = s1 - m1 * NC;
                    int t1 = MTYPE_PTR[m1];
                    if (m1 == m || t1 != P_T_PTR[p * 2 + 1]
                        || C_NAME_PTR[t1 * NC + c1] != P_CN_PTR[p * 2 + 1]
                        || (((P_SM_PTR[p * 2 + 1] >> (ulong)(int)ST[s1]) & 1UL) == 0UL)
                        || (FC_HAS_CTX && X_PTR_PTR[2 * p + 1] < X_PTR_PTR[2 * p + 2]
                            && ctxok(ctx, i, m1, s1, X_PTR_PTR[2 * p + 1], X_PTR_PTR[2 * p + 2]) == 0))
                        ok = 0;
                }
            }
            if (ok == 1) {
                IMG[po + n] = (idx_t)s;
                IPOS[po + S_RANK_PTR[s]] = (idx_t)n;
                n += 1;
                added += 1;
            }
        }
        if (added > 0) {
            NIMG[p] = n;
            if (INSTR == 1) {
                NMT_PTR[(long)i * 3L + 2L] += (long)added;
            }
            MK[m * P + p] = (idx_t)((int)MK[m * P + p] + added);
            cm_add(ctx, i, lab, p, (long)added);
        }
    }
}

inline void delta_mol(Ctx ctx, int i, int m, ulong msk) {
    if (msk == 0UL) return;
    int NM = ctx.p->NM;
    int NC = GET_NC();
    int P = GET_P();
    int t = MTYPE_PTR[m];
    int nc = T_NC_PTR[t];
    int lab = cxof(ctx, i, m);
    long base_img = (long)i * (long)ctx.p->NIMGS_ALLOC;
    device idx_t* IMG = IMG_PTR + base_img;
    device idx_t* IPOS = IPOS_PTR + base_img;
    device int* NIMG = NIMG_PTR + (long)i * (long)P;
    device idx_t* MK = MK_PTR + (long)i * (long)(NM * P);
    int s_base = m * NC;
#if INSTR == 0 && COOP == 1
    long base_s = (long)i * (long)ctx.p->NSITE;
    device const char* ST = ST_PTR + base_s;
    device const idx_t* PR = PR_PTR + base_s;
    for (int p = 0; p < P; ++p) {
        if (((msk >> (ulong)p) & 1UL) == 0UL) continue;
        if (t != P_T_PTR[p * 2]) continue;
        int po = (int)P_OFF_PTR[p];
        int pc = P_CLS_PTR[p];
        int n = NIMG[p];
        int delta = 0;
        ulong p_sm = P_SM_PTR[p * 2];
        int p_bk = P_BK_PTR[p * 2];
        int p_kind = P_KIND_PTR[p];
        int xe0 = FC_HAS_CTX ? X_PTR_PTR[2 * p] : 0;
        int xe1 = FC_HAS_CTX ? X_PTR_PTR[2 * p + 1] : 0;
        for (int c = 0; c < nc; ++c) {
            int s = s_base + c;
            if (S_CLS_PTR[s] != pc) continue;
            int sr = S_RANK_PTR[s];
            int k = (int)IPOS[po + sr];
            int prs = (int)PR[s];
            int now = (((p_sm >> (ulong)(int)ST[s]) & 1UL) != 0UL)
                   && !(p_bk == 1 && prs >= 0)
                   && !(p_bk == 2 && prs < 0);
            if (now && FC_HAS_CTX && xe0 < xe1) {
                now = ctxok(ctx, i, m, s, xe0, xe1);
            }
            if (now && p_kind == 1) {
                if (prs < 0) {
                    now = 0;
                } else {
                    int m1 = div_nc(ctx, prs);
                    int c1 = prs - m1 * NC;
                    int t1 = MTYPE_PTR[m1];
                    now = (m1 != m) && (t1 == P_T_PTR[p * 2 + 1])
                       && (C_NAME_PTR[t1 * NC + c1] == P_CN_PTR[p * 2 + 1])
                       && (((P_SM_PTR[p * 2 + 1] >> (ulong)(int)ST[prs]) & 1UL) != 0UL);
                    if (now && FC_HAS_CTX && X_PTR_PTR[2 * p + 1] < X_PTR_PTR[2 * p + 2]) {
                        now = ctxok(ctx, i, m1, prs, X_PTR_PTR[2 * p + 1], X_PTR_PTR[2 * p + 2]);
                    }
                }
            }
            if (now == 1 && k < 0) {
                IMG[po + n] = (idx_t)s;
                IPOS[po + sr] = (idx_t)n;
                n += 1;
                delta += 1;
            } else if (now == 0 && k >= 0) {
                n -= 1;
                int last = (int)IMG[po + n];
                IMG[po + k] = (idx_t)last;
                IPOS[po + S_RANK_PTR[last]] = (idx_t)k;
                IMG[po + n] = (idx_t)(-1);
                IPOS[po + sr] = (idx_t)(-1);
                delta -= 1;
            }
        }
        if (delta != 0) {
            NIMG[p] = n;
            MK[m * P + p] = (idx_t)((int)MK[m * P + p] + delta);
            cm_add(ctx, i, lab, p, (long)delta);
        }
    }
#else
    for (int p = 0; p < P; ++p) {
        if (((msk >> (ulong)p) & 1UL) == 0UL) continue;
        if (INSTR == 0 && t != P_T_PTR[p * 2]) continue;
        int po = (int)P_OFF_PTR[p];
        int pc = P_CLS_PTR[p];
        int n = NIMG[p];
        int delta = 0;
        for (int c = 0; c < nc; ++c) {
            int s = s_base + c;
            if (INSTR == 0 && S_CLS_PTR[s] != pc) continue;
            int k = -1;
            if (S_CLS_PTR[s] == pc) {
                k = (int)IPOS[po + S_RANK_PTR[s]];
            }
            if (INSTR == 1) {
                NMT_PTR[(long)i * 3L + 0L] += 1L;
            }
            int now = match_site(ctx, i, p, s);
            if (now == 1 && k < 0) {
                IMG[po + n] = (idx_t)s;
                IPOS[po + S_RANK_PTR[s]] = (idx_t)n;
                n += 1;
                delta += 1;
                if (INSTR == 1) {
                    NMT_PTR[(long)i * 3L + 2L] += 1L;
                }
            } else if (now == 0 && k >= 0) {
                n -= 1;
                int last = (int)IMG[po + n];
                IMG[po + k] = (idx_t)last;
                IPOS[po + S_RANK_PTR[last]] = (idx_t)k;
                IMG[po + n] = (idx_t)(-1);
                IPOS[po + S_RANK_PTR[s]] = (idx_t)(-1);
                delta -= 1;
                if (INSTR == 1) {
                    NMT_PTR[(long)i * 3L + 1L] += 1L;
                }
            }
        }
        if (delta != 0) {
            NIMG[p] = n;
            MK[m * P + p] = (idx_t)((int)MK[m * P + p] + delta);
            cm_add(ctx, i, lab, p, (long)delta);
        }
    }
#endif
}

inline int collect_bfs(Ctx ctx, int i, int m0, mks_t stamp, int at) {
    int NM = ctx.p->NM;
    int NC = GET_NC();
    long base_m = (long)i * (long)NM;
    device idx_t* QQ = QQ_PTR + base_m;
    device mks_t* MKS = MKS_PTR + base_m;
    device const idx_t* PR = PR_PTR + (long)i * (long)ctx.p->NSITE;
    QQ[at] = (idx_t)m0;
    MKS[m0] = stamp;
    int n = 1;
    int h = 0;
    while (h < n) {
        int m = (int)QQ[at + h];
        h += 1;
        int nc = T_NC_PTR[MTYPE_PTR[m]];
        int sb = m * NC;
        for (int c = 0; c < nc; ++c) {
            int s1 = (int)PR[sb + c];
            if (s1 < 0) continue;
            int m1 = div_nc(ctx, s1);
            if (MKS[m1] != stamp) {
                MKS[m1] = stamp;
                QQ[at + n] = (idx_t)m1;
                n += 1;
            }
        }
    }
    return n;
}

inline int degree_mol(Ctx ctx, int i, int m) {
    int NC = GET_NC();
    device const idx_t* PR = PR_PTR + (long)i * (long)ctx.p->NSITE;
    int d = 0;
    int nc = T_NC_PTR[MTYPE_PTR[m]];
    int sb = m * NC;
    for (int c = 0; c < nc; ++c) {
        if ((int)PR[sb + c] >= 0) d += 1;
    }
    return d;
}

inline void note_visits(Ctx ctx, int i, long n, int kind) {
    VIS_PTR[i] += n;
    if (n > VMX_PTR[i]) VMX_PTR[i] = n;
    int b = 0;
    long v = n;
    while (v > 1L && b < 15) {
        v >>= 1;
        b += 1;
    }
    VHI_PTR[(long)i * 32L + (long)(b + 16 * kind)] += 1L;
}

struct SplitOut {
    int w;
    int second; // visits (split_bfs) or over (split_bfs_b)
};

inline SplitOut split_bfs(Ctx ctx, int i, int ma, int mb, mks_t stamp) {
    int NM = ctx.p->NM;
    int NC = GET_NC();
    long base_m = (long)i * (long)NM;
    device idx_t* QQ = QQ_PTR + base_m;
    device mks_t* MKS = MKS_PTR + base_m;
    device const idx_t* PR = PR_PTR + (long)i * (long)ctx.p->NSITE;
    if (LEAF == 1) {
        if (degree_mol(ctx, i, ma) == 0) {
            QQ[0] = (idx_t)ma;
            return {1, 1};
        }
        if (degree_mol(ctx, i, mb) == 0) {
            QQ[NM - 1] = (idx_t)mb;
            return {-1, 2};
        }
    }
    mks_t st1 = stamp + (mks_t)1;
    QQ[0] = (idx_t)ma;
    MKS[ma] = stamp;
    int na = 1;
    int ha = 0;
    QQ[NM - 1] = (idx_t)mb;
    MKS[mb] = st1;
    int nb = 1;
    int hb = 0;
    while (true) {
        if (ha >= na) return {na, ha + hb};
        int m = (int)QQ[ha];
        ha += 1;
        int nc = T_NC_PTR[MTYPE_PTR[m]];
        int sb = m * NC;
        for (int c = 0; c < nc; ++c) {
            int s1 = (int)PR[sb + c];
            if (s1 < 0) continue;
            int m1 = div_nc(ctx, s1);
            mks_t mk = MKS[m1];
            if (mk == st1) return {0, ha + hb};
            if (mk != stamp) {
                MKS[m1] = stamp;
                QQ[na] = (idx_t)m1;
                na += 1;
            }
        }
        if (hb >= nb) return {-nb, ha + hb};
        m = (int)QQ[NM - 1 - hb];
        hb += 1;
        nc = T_NC_PTR[MTYPE_PTR[m]];
        sb = m * NC;
        for (int c = 0; c < nc; ++c) {
            int s1 = (int)PR[sb + c];
            if (s1 < 0) continue;
            int m1 = div_nc(ctx, s1);
            mks_t mk = MKS[m1];
            if (mk == stamp) return {0, ha + hb};
            if (mk != st1) {
                MKS[m1] = st1;
                QQ[NM - 1 - nb] = (idx_t)m1;
                nb += 1;
            }
        }
    }
}

inline SplitOut split_bfs_b(Ctx ctx, int i, int ma, int mb, mks_t stamp) {
    int NM = ctx.p->NM;
    int NC = GET_NC();
    long base_m = (long)i * (long)NM;
    device idx_t* QQ = QQ_PTR + base_m;
    device mks_t* MKS = MKS_PTR + base_m;
    device const idx_t* PR = PR_PTR + (long)i * (long)ctx.p->NSITE;
    if (LEAF == 1) {
        if (degree_mol(ctx, i, ma) == 0) {
            QQ[0] = (idx_t)ma;
            return {1, 0};
        }
        if (degree_mol(ctx, i, mb) == 0) {
            QQ[NM - 1] = (idx_t)mb;
            return {-1, 0};
        }
    }
    mks_t st1 = stamp + (mks_t)1;
    QQ[0] = (idx_t)ma;
    MKS[ma] = stamp;
    int na = 1;
    int ha = 0;
    QQ[NM - 1] = (idx_t)mb;
    MKS[mb] = st1;
    int nb = 1;
    int hb = 0;
    while (true) {
        if (ha >= na) return {na, 0};
        if (ha + hb >= BUD) return {0, 1};
        int m = (int)QQ[ha];
        ha += 1;
        int nc = T_NC_PTR[MTYPE_PTR[m]];
        int sb = m * NC;
        for (int c = 0; c < nc; ++c) {
            int s1 = (int)PR[sb + c];
            if (s1 < 0) continue;
            int m1 = div_nc(ctx, s1);
            mks_t mk = MKS[m1];
            if (mk == st1) return {0, 0};
            if (mk != stamp) {
                MKS[m1] = stamp;
                QQ[na] = (idx_t)m1;
                na += 1;
            }
        }
        if (hb >= nb) return {-nb, 0};
        m = (int)QQ[NM - 1 - hb];
        hb += 1;
        nc = T_NC_PTR[MTYPE_PTR[m]];
        sb = m * NC;
        for (int c = 0; c < nc; ++c) {
            int s1 = (int)PR[sb + c];
            if (s1 < 0) continue;
            int m1 = div_nc(ctx, s1);
            mks_t mk = MKS[m1];
            if (mk == stamp) return {0, 0};
            if (mk != st1) {
                MKS[m1] = st1;
                QQ[NM - 1 - nb] = (idx_t)m1;
                nb += 1;
            }
        }
    }
}

inline void relabel_piece(Ctx ctx, int i, int at, int n, int newlab) {
    int NM = ctx.p->NM;
    int P = GET_P();
    long base_m = (long)i * (long)NM;
    device const idx_t* QQ = QQ_PTR + base_m;
    device idx_t* CX = CX_PTR + base_m;
    device idx_t* CS = CS_PTR + base_m;
    device const idx_t* MK = MK_PTR + (long)i * (long)(NM * P);
    int old = cxof(ctx, i, (int)QQ[at]);
    if (P <= 8) {
        int acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int e = 0; e < n; ++e) {
            int m = (int)QQ[at + e];
            CX[m] = (idx_t)newlab;
            device const idx_t* mkp = MK + m * P;
            for (int p = 0; p < P; ++p) {
                acc[p] += (int)mkp[p];
            }
        }
        for (int p = 0; p < P; ++p) {
            if (acc[p] != 0) {
                cm_add(ctx, i, old, p, -(long)acc[p]);
                cm_add(ctx, i, newlab, p, (long)acc[p]);
            }
        }
    } else {
        for (int e = 0; e < n; ++e) {
            int m = (int)QQ[at + e];
            CX[m] = (idx_t)newlab;
            for (int p = 0; p < P; ++p) {
                long d = (long)MK[m * P + p];
                if (d != 0L) {
                    cm_add(ctx, i, old, p, -d);
                    cm_add(ctx, i, newlab, p, d);
                }
            }
        }
    }
    CS[old] = (idx_t)((int)CS[old] - n);
    CS[newlab] = (idx_t)((int)CS[newlab] + n);
}

inline int set_rates(Ctx ctx, int i) {
    int P = GET_P();
    int R = GET_R();
    int NB = GET_NB();
    device const int* NIMG = NIMG_PTR + (long)i * (long)P;
    device const long* DD = DD_PTR + (long)i * (long)R;
    device ulong* CUM = CUM_PTR + (long)i * (long)ctx.p->CUM_STRIDE;
#if HAS_PARAMS
    int pi = PI_PTR[i];
    long rbase = (long)pi * (long)R;
#endif
    int ovf = 0;
    ulong g = 0UL;
    for (int b = 0; b < NB; ++b) {
        ulong bt = 0UL;
        int q0 = b * BLK;
        int q1 = q0 + BLK;
        if (q1 > R) q1 = R;
        for (int r = q0; r < q1; ++r) {
            ulong a;
            if (R_KIND_PTR[r] == 1) {
                a = (ulong)(long)NIMG[R_PAT_PTR[r * 2]];
            } else {
                long n1 = (long)NIMG[R_PAT_PTR[r * 2]];
                long n2 = (long)NIMG[R_PAT_PTR[r * 2 + 1]];
                long v = n1 * n2 - DD[r];
                if (v < 0L) return 2;
                a = (ulong)v;
            }
#if HAS_PARAMS
            if (a > (L_TAB_PTR[rbase + r] >> 2UL)) {
                ovf = 1;
                a = 0UL;
            }
            ulong cr = krate(a, K_TAB_PTR[rbase + r], SH_TAB_PTR[rbase + r]);
#else
            if (a > (R_L_PTR[r] >> 2UL)) {
                ovf = 1;
                a = 0UL;
            }
            ulong cr = krate(a, R_K_PTR[r], R_SH_PTR[r]);
#endif
            CUM[r] = cr;
            bt += cr;
        }
        CUM[R + b] = bt;
        g += bt;
    }
    CUM[R + NB] = g;
    return ovf;
}

inline int dirty_mols(Ctx ctx, int i, int nt) {
    int NC = GET_NC();
    device const idx_t* PR = PR_PTR + (long)i * (long)ctx.p->NSITE;
    device int* DIR = DIR_PTR + (long)i * (long)ctx.p->DMAX;
    int n = nt;
    for (int e = 0; e < nt; ++e) {
        int m = DIR[e];
        int nc = T_NC_PTR[MTYPE_PTR[m]];
        int sb = m * NC;
        for (int c = 0; c < nc; ++c) {
            int s1 = (int)PR[sb + c];
            if (s1 < 0) continue;
            int m1 = div_nc(ctx, s1);
            int dup = 0;
            for (int q = 0; q < n; ++q) {
                if (DIR[q] == m1) {
                    dup = 1;
                    break;
                }
            }
            if (dup == 0) {
                DIR[n] = m1;
                n += 1;
            }
        }
    }
    return n;
}

inline void apply_ops(Ctx ctx, int i, int r) {
    long base_s = (long)i * (long)ctx.p->NSITE;
    device char* ST = ST_PTR + base_s;
    device idx_t* PR = PR_PTR + base_s;
    device const int* JS = JS_PTR + (long)i * (long)ctx.p->CMAX;
    int e0 = O_PTR_PTR[r];
    int e1 = O_PTR_PTR[r + 1];
    for (int e = e0; e < e1; ++e) {
        int oc = O_CODE_PTR[e];
        if (oc == 1) {
            ST[JS[O_A_PTR[e]]] = (char)O_B_PTR[e];
        } else if (oc == 2) {
            int s1 = JS[O_A_PTR[e]];
            int s2 = JS[O_B_PTR[e]];
            PR[s1] = (idx_t)s2;
            PR[s2] = (idx_t)s1;
        } else {
            int s1 = JS[O_A_PTR[e]];
            int s2 = JS[O_B_PTR[e]];
            PR[s1] = (idx_t)(-1);
            PR[s2] = (idx_t)(-1);
        }
    }
}

inline int unsplit_null(Ctx ctx, int i, int r) {
    if (R_NPROD_PTR[r] == 2) {
        device idx_t* PR = PR_PTR + (long)i * (long)ctx.p->NSITE;
        device const int* JS = JS_PTR + (long)i * (long)ctx.p->CMAX;
        int bo = O_PTR_PTR[r] + R_BOP_PTR[r];
        int s1 = JS[O_A_PTR[bo]];
        int s2 = JS[O_B_PTR[bo]];
        PR[s1] = (idx_t)s2;
        PR[s2] = (idx_t)s1;
        return 1;
    }
    return 0;
}

inline void split_relabel(Ctx ctx, int i, int w) {
    int NM = ctx.p->NM;
    int at = 0;
    int npc = w;
    if (w < 0) {
        npc = -w;
        at = NM - npc;
    }
    if (NLF_PTR[i] <= 0) {
        slot_free(ctx, i);
    }
    int nlf = NLF_PTR[i];
    int nl = (int)LF_PTR[(long)i * (long)NM + (long)(nlf - 1)];
    NLF_PTR[i] = nlf - 1;
    relabel_piece(ctx, i, at, npc, nl);
    if (UF == 1) {
        UPS_PTR[(long)i * (long)NM + (long)nl] = (idx_t)nl;
    }
}

inline int tail_update(Ctx ctx, int i, int r, int nd, int nt) {
    device const int* DIR = DIR_PTR + (long)i * (long)ctx.p->DMAX;
    if (DELTA == 1) {
        ulong atm = AT_MSK_PTR[r];
        ulong anm = AN_MSK_PTR[r];
        int e_lim = (anm == 0UL) ? nt : nd;
        for (int e = 0; e < e_lim; ++e) {
            int m = DIR[e];
            ulong msk = (e < nt) ? atm : anm;
            if (msk != 0UL) delta_mol(ctx, i, m, msk);
        }
    } else {
        for (int e = 0; e < nd; ++e) {
            strip_mol(ctx, i, DIR[e]);
        }
        for (int e = 0; e < nd; ++e) {
            fill_mol(ctx, i, DIR[e]);
        }
    }
    return set_rates(ctx, i);
}

// ----------------------------------------------------------------------------- init & export kernels
kernel void k_init(
    device uchar* state [[buffer(0)]],
    constant uchar* tbl [[buffer(1)]],
    constant GStoreParams& prm [[buffer(2)]],
#if HAS_PARAMS
    const device uchar* ptbl [[buffer(3)]],
    const device uchar* hstate [[buffer(4)]],
#else
    const device uchar* hstate [[buffer(3)]],
#endif
    uint gid [[thread_position_in_grid]])
{
    int i = (int)gid;
    if (i >= prm.nwalkers) return;
#if HAS_PARAMS
    Ctx ctx = {state, tbl, &prm, ptbl};
#else
    Ctx ctx = {state, tbl, &prm};
#endif
    int NM = prm.NM;
    int NSITE = prm.NSITE;
    int P = GET_P();
    int R = GET_R();

#if COMPACT
    S_PTR[i] = ((const device ulong*)(hstate + prm.hoff_S))[i];
    EV_PTR[i] = 0L;
    MX_PTR[i] = 0UL;
    NUL_PTR[i] = 0L;
    DRW_PTR[i] = 0L;
    NLF_PTR[i] = 0;
    STM_PTR[i] = 0L;
    VIS_PTR[i] = 0L;
    VMX_PTR[i] = 0L;
    NCP_PTR[i] = 0L;
    {
        device long* vhi = VHI_PTR + (long)i * 32L;
        for (int k = 0; k < 32; ++k) vhi[k] = 0L;
        device long* nmt = NMT_PTR + (long)i * 3L;
        nmt[0] = 0L; nmt[1] = 0L; nmt[2] = 0L;
        device int* sel = SEL_PTR + (long)i * 2L;
        sel[0] = 0; sel[1] = 0;
        device int* js = JS_PTR + (long)i * (long)prm.CMAX;
        for (int k = 0; k < prm.CMAX; ++k) js[k] = 0;
        device int* dir = DIR_PTR + (long)i * (long)prm.DMAX;
        for (int k = 0; k < prm.DMAX; ++k) dir[k] = 0;
        device long* dd = DD_PTR + (long)i * (long)R;
        for (int k = 0; k < R; ++k) dd[k] = 0L;
        device ulong* cum = CUM_PTR + (long)i * (long)prm.CUM_STRIDE;
        for (int k = 0; k < prm.CUM_STRIDE; ++k) cum[k] = 0UL;
    }
#endif

    long base_s = (long)i * (long)NSITE;
    device char* ST = ST_PTR + base_s;
    device idx_t* PR = PR_PTR + base_s;
    for (int s = 0; s < NSITE; ++s) {
        ST[s] = ST0_PTR[s];
        PR[s] = (idx_t)(-1);
    }
    long base_m = (long)i * (long)NM;
    device idx_t* CX = CX_PTR + base_m;
    device idx_t* CS = CS_PTR + base_m;
    device idx_t* UPS = UPS_PTR + base_m;
#if COMPACT
    device idx_t* LF = LF_PTR + base_m;
    device idx_t* QQ = QQ_PTR + base_m;
    device mks_t* MKS = MKS_PTR + base_m;
#endif
    for (int m = 0; m < NM; ++m) {
        CX[m] = (idx_t)m;
        CS[m] = (idx_t)1;
        UPS[m] = (idx_t)m;
#if COMPACT
        LF[m] = (idx_t)0;
        QQ[m] = (idx_t)0;
        MKS[m] = (mks_t)0;
#endif
    }
#if COMPACT
    {
        long nmp = (long)NM * (long)P;
        device idx_t* CM = CM_PTR + (long)i * nmp;
        device idx_t* MK = MK_PTR + (long)i * nmp;
        for (long k = 0L; k < nmp; ++k) {
            CM[k] = (idx_t)0;
            MK[k] = (idx_t)0;
        }
    }
#endif
    device int* NIMG = NIMG_PTR + (long)i * (long)P;
    for (int p = 0; p < P; ++p) {
        NIMG[p] = 0;
    }
    int nimgs_tot = (int)P_OFF_PTR[P];
    long base_img = (long)i * (long)prm.NIMGS_ALLOC;
    device idx_t* IMG = IMG_PTR + base_img;
    device idx_t* IPOS = IPOS_PTR + base_img;
    for (int k = 0; k < nimgs_tot; ++k) {
        IPOS[k] = (idx_t)(-1);
        IMG[k] = (idx_t)(-1);
    }
    if (nimgs_tot == 0) {
        IPOS[0] = (idx_t)(-1);
        IMG[0] = (idx_t)(-1);
    }
    for (int m = 0; m < NM; ++m) {
        fill_mol(ctx, i, m);
    }
    if (set_rates(ctx, i) != 0) {
        EV_PTR[i] = OVERFLOW_FLAG;
    }
}

#if COMPACT
// Coalesced 32-lanes-per-walker export from compact GPU-private buffer to canonical host-shared buffer
kernel void k_export(
    const device uchar* cstate [[buffer(0)]],
    device uchar* hstate [[buffer(1)]],
    constant GStoreParams& prm [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int i = (int)(gid >> 5);
    int lane = (int)(gid & 31u);
    if (i >= prm.nwalkers) return;

    int NM = prm.NM;
    int NSITE = prm.NSITE;
    int P = prm.P;
    int R = prm.R;
    int nimgs = prm.NIMGS_ALLOC;

    if (lane == 0) {
        ((device ulong*)(hstate + prm.hoff_S))[i]   = ((const device ulong*)(cstate + prm.off_S))[i];
        ((device long*)(hstate + prm.hoff_EV))[i]   = ((const device long*)(cstate + prm.off_EV))[i];
        ((device ulong*)(hstate + prm.hoff_MX))[i]  = ((const device ulong*)(cstate + prm.off_MX))[i];
        ((device long*)(hstate + prm.hoff_NUL))[i]  = ((const device long*)(cstate + prm.off_NUL))[i];
        ((device long*)(hstate + prm.hoff_DRW))[i]  = ((const device long*)(cstate + prm.off_DRW))[i];
        ((device int*)(hstate + prm.hoff_NLF))[i]   = ((const device int*)(cstate + prm.off_NLF))[i];
        ((device long*)(hstate + prm.hoff_STM))[i]  = ((const device long*)(cstate + prm.off_STM))[i];
        ((device long*)(hstate + prm.hoff_VIS))[i]  = ((const device long*)(cstate + prm.off_VIS))[i];
        ((device long*)(hstate + prm.hoff_VMX))[i]  = ((const device long*)(cstate + prm.off_VMX))[i];
        ((device long*)(hstate + prm.hoff_NCP))[i]  = ((const device long*)(cstate + prm.off_NCP))[i];
        for (int k = 0; k < P; ++k)
            ((device int*)(hstate + prm.hoff_NIMG))[(long)i * P + k] = ((const device int*)(cstate + prm.off_NIMG))[(long)i * P + k];
        for (int k = 0; k < R; ++k)
            ((device long*)(hstate + prm.hoff_DD))[(long)i * R + k] = ((const device long*)(cstate + prm.off_DD))[(long)i * R + k];
        for (int k = 0; k < prm.CUM_STRIDE; ++k)
            ((device ulong*)(hstate + prm.hoff_CUM))[(long)i * prm.CUM_STRIDE + k] = ((const device ulong*)(cstate + prm.off_CUM))[(long)i * prm.CUM_STRIDE + k];
        for (int k = 0; k < prm.DMAX; ++k)
            ((device int*)(hstate + prm.hoff_DIR))[(long)i * prm.DMAX + k] = ((const device int*)(cstate + prm.off_DIR))[(long)i * prm.DMAX + k];
        for (int k = 0; k < 2; ++k)
            ((device int*)(hstate + prm.hoff_SEL))[(long)i * 2L + k] = ((const device int*)(cstate + prm.off_SEL))[(long)i * 2L + k];
        for (int k = 0; k < prm.CMAX; ++k)
            ((device int*)(hstate + prm.hoff_JS))[(long)i * prm.CMAX + k] = ((const device int*)(cstate + prm.off_JS))[(long)i * prm.CMAX + k];
        for (int k = 0; k < 3; ++k)
            ((device long*)(hstate + prm.hoff_NMT))[(long)i * 3L + k] = ((const device long*)(cstate + prm.off_NMT))[(long)i * 3L + k];
    }
    ((device long*)(hstate + prm.hoff_VHI))[(long)i * 32L + lane] = ((const device long*)(cstate + prm.off_VHI))[(long)i * 32L + lane];

    long bs = (long)i * (long)NSITE;
    const device char*  st_c = (const device char*)(cstate + prm.off_ST) + bs;
    device char*        st_h = (device char*)(hstate + prm.hoff_ST) + bs;
    const device short* pr_c = (const device short*)(cstate + prm.off_PR) + bs;
    device int*         pr_h = (device int*)(hstate + prm.hoff_PR) + bs;
    for (int k = lane; k < NSITE; k += 32) {
        st_h[k] = st_c[k];
        pr_h[k] = (int)pr_c[k];
    }

    long bm = (long)i * (long)NM;
    const device short* cx_c  = (const device short*)(cstate + prm.off_CX) + bm;
    device int*         cx_h  = (device int*)(hstate + prm.hoff_CX) + bm;
    const device short* cs_c  = (const device short*)(cstate + prm.off_CS) + bm;
    device int*         cs_h  = (device int*)(hstate + prm.hoff_CS) + bm;
    const device short* lf_c  = (const device short*)(cstate + prm.off_LF) + bm;
    device int*         lf_h  = (device int*)(hstate + prm.hoff_LF) + bm;
    const device short* qq_c  = (const device short*)(cstate + prm.off_QQ) + bm;
    device int*         qq_h  = (device int*)(hstate + prm.hoff_QQ) + bm;
    const device short* ups_c = (const device short*)(cstate + prm.off_UPS) + bm;
    device int*         ups_h = (device int*)(hstate + prm.hoff_UPS) + bm;
    const device uint*  mks_c = (const device uint*)(cstate + prm.off_MKS) + bm;
    device long*        mks_h = (device long*)(hstate + prm.hoff_MKS) + bm;
    for (int k = lane; k < NM; k += 32) {
        cx_h[k]  = (int)cx_c[k];
        cs_h[k]  = (int)cs_c[k];
        lf_h[k]  = (int)lf_c[k];
        qq_h[k]  = (int)qq_c[k];
        ups_h[k] = (int)ups_c[k];
        mks_h[k] = (long)(ulong)mks_c[k];
    }

    int nmp = NM * P;
    long bmp = (long)i * (long)nmp;
    const device short* cm_c = (const device short*)(cstate + prm.off_CM) + bmp;
    device int*         cm_h = (device int*)(hstate + prm.hoff_CM) + bmp;
    const device short* mk_c = (const device short*)(cstate + prm.off_MK) + bmp;
    device int*         mk_h = (device int*)(hstate + prm.hoff_MK) + bmp;
    for (int k = lane; k < nmp; k += 32) {
        cm_h[k] = (int)cm_c[k];
        mk_h[k] = (int)mk_c[k];
    }

    long bi = (long)i * (long)nimgs;
    const device short* img_c  = (const device short*)(cstate + prm.off_IMG) + bi;
    device int*         img_h  = (device int*)(hstate + prm.hoff_IMG) + bi;
    const device short* ipos_c = (const device short*)(cstate + prm.off_IPOS) + bi;
    device int*         ipos_h = (device int*)(hstate + prm.hoff_IPOS) + bi;
    for (int k = lane; k < nimgs; k += 32) {
        img_h[k]  = (int)img_c[k];
        ipos_h[k] = (int)ipos_c[k];
    }
}
#endif

#if COOP == 0
// ----------------------------------------------------------------------------- non-coop walk kernel
kernel void k_walk(
    device uchar* state [[buffer(0)]],
    constant uchar* tbl [[buffer(1)]],
    constant GStoreParams& prm [[buffer(2)]],
#if HAS_PARAMS
    const device uchar* ptbl [[buffer(3)]],
#endif
    uint gid [[thread_position_in_grid]])
{
    int i = (int)gid;
    if (i >= prm.nwalkers) return;
#if HAS_PARAMS
    Ctx ctx = {state, tbl, &prm, ptbl};
#else
    Ctx ctx = {state, tbl, &prm};
#endif
    if (EV_PTR[i] < 0L) return;

    int NM = prm.NM;
    int P = GET_P();
    int R = GET_R();
    int NB = GET_NB();
    int TOT = R + NB;
    float invs = prm.invs;
    ulong tau_bits = prm.tau_bits;
    int tau_neg = prm.tau_neg;

    long base_m = (long)i * (long)NM;
    device ulong* CUM = CUM_PTR + (long)i * (long)prm.CUM_STRIDE;
    device const idx_t* IMG = IMG_PTR + (long)i * (long)prm.NIMGS_ALLOC;
    device const int* NIMG = NIMG_PTR + (long)i * (long)P;
    device int* SEL = SEL_PTR + (long)i * 2L;
    device int* JS = JS_PTR + (long)i * (long)prm.CMAX;
    device int* DIR = DIR_PTR + (long)i * (long)prm.DMAX;
    device idx_t* PR = PR_PTR + (long)i * (long)prm.NSITE;
    device const idx_t* CX = CX_PTR + base_m;
    device const idx_t* CS = CS_PTR + base_m;
    device idx_t* LF = LF_PTR + base_m;

    ulong s = S_PTR[i];
    ulong t = 0UL;
    long ev = 0L;
    ulong mx = 0UL;
    long nulls = 0L;
    long draws = 0L;

    while (true) {
        ulong tot = CUM[TOT];
        if (tot >= LIMIT_RATE) {
            ev = OVERFLOW_FLAG;
            break;
        }
        if (tot == 0UL) break;
        if (tot > mx) mx = tot;
        s = s + GAMMA;
        ulong z1 = mix64(s);
        float dt = wait_dt(ctx, z1, tot);
        t = f64_add_pos_f32(t, dt);
        if (tau_neg != 0 || t > tau_bits) break;

        s = s + GAMMA;
        ulong rr = mulhi(mix64(s), tot);
        int b = 0;
        while (b < NB - 1) {
            ulong v = CUM[R + b];
            if (rr < v) break;
            rr -= v;
            b += 1;
        }
        int r = b * BLK;
        int rl = r + BLK - 1;
        if (rl > R - 1) rl = R - 1;
        while (r < rl) {
            ulong v = CUM[r];
            if (rr < v) break;
            rr -= v;
            r += 1;
        }

#if HAS_TV
        {
            int th = thin_accept(ctx, i, r, t, s);
            if (th < 0) {
                ev = BADSEL_FLAG;
                break;
            }
            if (th == 0) {
                nulls += 1L;
                continue;
            }
        }
#endif

        if (R_KIND_PTR[r] == 1) {
            int p = R_PAT_PTR[r * 2];
            ulong n = (ulong)(long)NIMG[p];
            ulong u = 0UL;
            if (n > 1UL) {
                s = s + GAMMA;
                u = mulhi(mix64(s), n);
            }
            SEL[0] = (int)IMG[(int)P_OFF_PTR[p] + (int)u];
            draws += 1L;
        } else {
            int p1 = R_PAT_PTR[r * 2];
            int p2 = R_PAT_PTR[r * 2 + 1];
            ulong n1 = (ulong)(long)NIMG[p1];
            ulong n2 = (ulong)(long)NIMG[p2];
            int o1 = (int)P_OFF_PTR[p1];
            int o2 = (int)P_OFF_PTR[p2];
            long j = 0L;
            int a = -1;
            int bb = -1;
            int acc = 0;
            while (j < JMAX) {
                s = s + GAMMA;
                a = (int)IMG[o1 + (int)mulhi(mix64(s), n1)];
                s = s + GAMMA;
                bb = (int)IMG[o2 + (int)mulhi(mix64(s), n2)];
                j += 1L;
                if (cxof(ctx, i, div_nc(ctx, a)) != cxof(ctx, i, div_nc(ctx, bb))) {
                    acc = 1;
                    break;
                }
            }
            draws += 2L * j;
            if (acc == 0) {
                PairOut po = pair_exact(ctx, i, s, r, p1, p2);
                s = po.s;
                a = po.a;
                bb = po.bb;
                draws += 2L;
            }
            SEL[0] = a;
            SEL[1] = bb;
        }

        int j0 = J_PTR_PTR[r];
        int nj = J_PTR_PTR[r + 1] - j0;
        for (int e = 0; e < nj; ++e) {
            int q = j0 + e;
            int ss = SEL[J_SLOT_PTR[q]];
            if (J_END_PTR[q] == 1) {
                ss = (int)PR[ss];
            }
            JS[e] = ss;
        }

        int nt = 0;
        for (int e = 0; e < nj; ++e) {
            int m = div_nc(ctx, JS[e]);
            int dup = 0;
            for (int q = 0; q < nt; ++q) {
                if (DIR[q] == m) { dup = 1; break; }
            }
            if (dup == 0) {
                DIR[nt] = m;
                nt += 1;
            }
        }
        int nd = dirty_mols(ctx, i, nt);
        int act = R_ACT_PTR[r];

        if (act == 1) {
            int bo = O_PTR_PTR[r] + R_BOP_PTR[r];
            int ma = div_nc(ctx, JS[O_A_PTR[bo]]);
            int mb = div_nc(ctx, JS[O_B_PTR[bo]]);
            int ca = cxof(ctx, i, ma);
            int cb = cxof(ctx, i, mb);
            if (ca != cb) {
                if (UF == 1) {
                    merge_uf(ctx, i, ca, cb);
                } else {
                    int small = ca;
                    int big = cb;
                    if ((int)CS[ca] > (int)CS[cb] || ((int)CS[ca] == (int)CS[cb] && ca < cb)) {
                        small = cb;
                        big = ca;
                    }
                    int m0 = ((int)CX[ma] == small) ? ma : mb;
                    STM_PTR[i] += 2L;
                    int nsm = collect_bfs(ctx, i, m0, (mks_t)STM_PTR[i], 0);
                    if (INSTR == 1) {
                        note_visits(ctx, i, (long)nsm, 0);
                    }
                    relabel_piece(ctx, i, 0, nsm, big);
                    NLF_PTR[i] += 1;
                    LF[NLF_PTR[i] - 1] = (idx_t)small;
                }
            }
        }

        apply_ops(ctx, i, r);

        if (act == 2) {
            int bo = O_PTR_PTR[r] + R_BOP_PTR[r];
            int ma = div_nc(ctx, JS[O_A_PTR[bo]]);
            int mb = div_nc(ctx, JS[O_B_PTR[bo]]);
            STM_PTR[i] += 2L;
            SplitOut sp = split_bfs(ctx, i, ma, mb, (mks_t)STM_PTR[i]);
            if (INSTR == 1) {
                note_visits(ctx, i, (long)sp.second, 1);
            }
            if (sp.w == 0) {
                if (unsplit_null(ctx, i, r) == 1) {
                    nulls += 1L;
                    ev += 1L;
                    continue;
                }
            } else {
                split_relabel(ctx, i, sp.w);
            }
        }

        if (tail_update(ctx, i, r, nd, nt) != 0) {
            ev = OVERFLOW_FLAG;
            break;
        }
        ev += 1L;
    }

    S_PTR[i] = s;
    if (ev < 0L) {
        EV_PTR[i] = ev;
    } else {
        EV_PTR[i] += ev;
    }
    if (mx > MX_PTR[i]) MX_PTR[i] = mx;
    NUL_PTR[i] += nulls;
    DRW_PTR[i] += draws;
}

#else
// ----------------------------------------------------------------------------- simdgroup cooperative path (COOP == 1)
inline uint wballot(bool pred) {
    return (uint)(simd_vote::vote_t)simd_ballot(pred);
}

inline void wsync() {
    simdgroup_barrier(mem_flags::mem_device);
}

inline ulong wshfl_u64(ulong v, ushort lane) {
    uint2 u = as_type<uint2>(v);
    u.x = simd_shuffle(u.x, lane);
    u.y = simd_shuffle(u.y, lane);
    return as_type<ulong>(u);
}

inline ulong wshfl_up_u64(ulong v, ushort delta) {
    uint2 u = as_type<uint2>(v);
    u.x = simd_shuffle_up(u.x, delta);
    u.y = simd_shuffle_up(u.y, delta);
    return as_type<ulong>(u);
}

inline ulong wscan_u64(ulong v, uint lane) {
    for (ushort off = 1; off < 32; off <<= 1) {
        ulong y = wshfl_up_u64(v, off);
        if (lane >= (uint)off) v += y;
    }
    return v;
}

// 32-lane bit-exact cooperative pair_exact (eliminates gel-regime linear-scan stalls)
static __attribute__((noinline)) PairOut coop_pair_exact(Ctx ctx, int j, int lane, ulong s_in, int r, int p1, int p2) {
    int NM = ctx.p->NM;
    int P = GET_P();
    int R = GET_R();
    device const int* NIMG = NIMG_PTR + (long)j * (long)P;
    device const idx_t* IMG = IMG_PTR + (long)j * (long)ctx.p->NIMGS_ALLOC;
    device const idx_t* CM = CM_PTR + (long)j * (long)(NM * P);
    device const long* DD = DD_PTR + (long)j * (long)R;
    long n1 = (long)NIMG[p1];
    long n2 = (long)NIMG[p2];
    int o1 = (int)P_OFF_PTR[p1];
    int o2 = (int)P_OFF_PTR[p2];

    ulong s = s_in;
    ulong u = 0UL;
    if (lane == 0) {
        long W = n1 * n2 - DD[r];
        s = s + GAMMA;
        u = mulhi(mix64(s), (ulong)W);
    }
    u = wshfl_u64(u, 0);

    int a = -1;
    int la = -1;
    ulong wa = 0UL;
#if COMPACT
    for (int k0 = 0; k0 < (int)n1; k0 += 32) {
        int k = k0 + lane;
        int ak = -1;
        int lak = -1;
        uint wk = 0u;
        if (k < (int)n1) {
            ak = (int)IMG[o1 + k];
            lak = cxof_ro(ctx, j, div_nc(ctx, ak));
            wk = (uint)((int)n2 - (int)CM[lak * P + p2]);
        }
        uint incl = simd_prefix_inclusive_sum(wk);
        uint hit = wballot((k < (int)n1) && (u < (ulong)incl));
        if (hit != 0u) {
            ushort f = (ushort)ctz(hit);
            a = simd_shuffle(ak, f);
            la = simd_shuffle(lak, f);
            wa = (ulong)simd_shuffle(wk, f);
            break;
        }
        u -= (ulong)simd_shuffle(incl, 31);
    }
#else
    for (int k0 = 0; k0 < (int)n1; k0 += 32) {
        int k = k0 + lane;
        int ak = -1;
        int lak = -1;
        ulong wk = 0UL;
        if (k < (int)n1) {
            ak = (int)IMG[o1 + k];
            lak = cxof_ro(ctx, j, div_nc(ctx, ak));
            wk = (ulong)(n2 - (long)CM[lak * P + p2]);
        }
        ulong incl = wscan_u64(wk, (uint)lane);
        uint hit = wballot((k < (int)n1) && (u < incl));
        if (hit != 0u) {
            ushort f = (ushort)ctz(hit);
            a = simd_shuffle(ak, f);
            la = simd_shuffle(lak, f);
            wa = wshfl_u64(wk, f);
            break;
        }
        u -= wshfl_u64(incl, 31);
    }
#endif

    ulong v = 0UL;
    if (lane == 0) {
        s = s + GAMMA;
        v = mulhi(mix64(s), wa);
    }
    v = wshfl_u64(v, 0);

    uint lt = (1u << (uint)lane) - 1u;
    int bb = -1;
    for (int k0 = 0; k0 < (int)n2; k0 += 32) {
        int k = k0 + lane;
        int bk = -1;
        bool ok = false;
        if (k < (int)n2) {
            bk = (int)IMG[o2 + k];
            ok = (cxof_ro(ctx, j, div_nc(ctx, bk)) != la);
        }
        uint bal = wballot(ok);
        ulong cnt = (ulong)popcount(bal);
        if (v < cnt) {
            bool is_hit = ok && ((ulong)popcount(bal & lt) == v);
            uint hb = wballot(is_hit);
            ushort f = (ushort)ctz(hb);
            bb = simd_shuffle(bk, f);
            break;
        }
        v -= cnt;
    }
    return {s_in + GAMMA + GAMMA, a, bb};
}

struct ChunkOut {
    int n;
    int h;
    uint met;
};

inline ChunkOut coop_chunk(Ctx ctx, int j, int lane, int h, int n, int side, mks_t own, mks_t oth) {
    int NM = ctx.p->NM;
    int NC = GET_NC();
    long base_m = (long)j * (long)NM;
    device idx_t* QQ = QQ_PTR + base_m;
    device mks_t* MKS = MKS_PTR + base_m;
    device const idx_t* PR = PR_PTR + (long)j * (long)ctx.p->NSITE;

    int n0 = n;
    int k = h + lane;
    int m = 0;
    int nc = 0;
    if (k < n0) {
        m = (side == 0) ? (int)QQ[k] : (int)QQ[NM - 1 - k];
        nc = T_NC_PTR[MTYPE_PTR[m]];
    }
    uint lt = (1u << (uint)lane) - 1u;
    int meet = 0;
    int sb = m * NC;
    for (int c = 0; c < NC; ++c) {
        int ch = -1;
        if (c < nc) {
            int s1 = (int)PR[sb + c];
            if (s1 >= 0) {
                int m1 = div_nc(ctx, s1);
                mks_t mk = MKS[m1];
                if (mk == oth) {
                    meet = 1;
                } else if (mk != own) {
                    ch = m1;
                }
            }
        }
        uint bal = wballot(ch >= 0);
        if (bal != 0u) {
            if (ch >= 0) {
                int pos = n + (int)popcount(bal & lt);
                MKS[ch] = own;
                if (side == 0) {
                    QQ[pos] = (idx_t)ch;
                } else {
                    QQ[NM - 1 - pos] = (idx_t)ch;
                }
            }
            n += (int)popcount(bal);
        }
    }
    uint met = wballot(meet == 1);
    wsync();
    int hn = h + 32;
    if (hn > n0) hn = n0;
    return {n, hn, met};
}

inline int coop_collect(Ctx ctx, int j, int lane, int m0, mks_t st) {
    long base_m = (long)j * (long)ctx.p->NM;
    if (lane == 0) {
        QQ_PTR[base_m] = (idx_t)m0;
        MKS_PTR[base_m + (long)m0] = st;
    }
    wsync();
    int n = 1;
    int h = 0;
    while (h < n) {
        ChunkOut co = coop_chunk(ctx, j, lane, h, n, 0, st, (mks_t)(-7));
        n = co.n;
        h = co.h;
    }
    return n;
}

inline int coop_split(Ctx ctx, int j, int lane, int ma, int mb, mks_t st) {
    int NM = ctx.p->NM;
    long base_m = (long)j * (long)NM;
    mks_t st1 = st + (mks_t)1;
    if (lane == 0) {
        QQ_PTR[base_m] = (idx_t)ma;
        MKS_PTR[base_m + (long)ma] = st;
        QQ_PTR[base_m + (long)(NM - 1)] = (idx_t)mb;
        MKS_PTR[base_m + (long)mb] = st1;
    }
    wsync();
    int na = 1;
    int ha = 0;
    int nb = 1;
    int hb = 0;
    int turn = 0;
    while (true) {
        bool exa = ha >= na;
        bool exb = hb >= nb;
        if (exa && exb) {
            return (na <= nb) ? na : -nb;
        }
        if (exa && nb >= na) return na;
        if (exb && na > nb) return -nb;
        int side = turn;
        if (exa) side = 1;
        else if (exb) side = 0;
        uint met;
        if (side == 0) {
            ChunkOut co = coop_chunk(ctx, j, lane, ha, na, 0, st, st1);
            na = co.n; ha = co.h; met = co.met;
        } else {
            ChunkOut co = coop_chunk(ctx, j, lane, hb, nb, 1, st1, st);
            nb = co.n; hb = co.h; met = co.met;
        }
        if (met != 0u) return 0;
        turn = 1 - turn;
    }
}

inline void coop_relabel(Ctx ctx, int j, int lane, int at, int n, int newlab) {
    int NM = ctx.p->NM;
    int P = GET_P();
    long base_m = (long)j * (long)NM;
    device const idx_t* QQ = QQ_PTR + base_m;
    device idx_t* CX = CX_PTR + base_m;
    device idx_t* CS = CS_PTR + base_m;
    device const idx_t* MK = MK_PTR + (long)j * (long)(NM * P);
    int old = 0;
    if (lane == 0) {
        old = cxof(ctx, j, (int)QQ[at]);
    }
    old = simd_shuffle(old, 0);
    if (UF == 1) wsync();
    if (P <= 8) {
        int acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = lane; k < n; k += 32) {
            int m = (int)QQ[at + k];
            CX[m] = (idx_t)newlab;
            device const idx_t* mkp = MK + m * P;
            for (int p = 0; p < P; ++p) {
                acc[p] += (int)mkp[p];
            }
        }
        for (int p = 0; p < P; ++p) {
            int s = simd_sum(acc[p]);
            if (lane == 0 && s != 0) {
                cm_add(ctx, j, old, p, -(long)s);
                cm_add(ctx, j, newlab, p, (long)s);
            }
        }
    } else {
        for (int p = 0; p < P; ++p) {
            int acc = 0;
            for (int k = lane; k < n; k += 32) {
                acc += (int)MK[(int)QQ[at + k] * P + p];
            }
            acc = simd_sum(acc);
            if (lane == 0 && acc != 0) {
                cm_add(ctx, j, old, p, -(long)acc);
                cm_add(ctx, j, newlab, p, (long)acc);
            }
        }
        for (int k = lane; k < n; k += 32) {
            CX[(int)QQ[at + k]] = (idx_t)newlab;
        }
    }
    wsync();
    if (lane == 0) {
        CS[old] = (idx_t)((int)CS[old] - n);
        CS[newlab] = (idx_t)((int)CS[newlab] + n);
    }
    wsync();
}

static __attribute__((noinline)) int coop_finish(Ctx ctx, int j, int lane, int kind, int a1, int a2, int a3) {
    int NM = ctx.p->NM;
    ulong st_u64 = 0UL;
    if (lane == 0) {
        long st_new = STM_PTR[j] + 2L;
        STM_PTR[j] = st_new;
        NCP_PTR[j] += 1L;
        st_u64 = (ulong)st_new;
    }
    mks_t st = (mks_t)wshfl_u64(st_u64, 0);
    if (kind == 1) {
        int nsm = coop_collect(ctx, j, lane, a1, st);
        coop_relabel(ctx, j, lane, 0, nsm, a3);
        if (lane == 0) {
            NLF_PTR[j] += 1;
            LF_PTR[(long)j * (long)NM + (long)(NLF_PTR[j] - 1)] = (idx_t)a2;
        }
        wsync();
        return 1;
    }
    int w = coop_split(ctx, j, lane, a1, a2, st);
    if (w != 0) {
        int at = 0;
        int npc = w;
        if (w < 0) {
            npc = -w;
            at = NM - npc;
        }
        int nl = 0;
        int did_sf = 0;
        if (lane == 0) {
            if (NLF_PTR[j] <= 0) {
                slot_free(ctx, j);
                did_sf = 1;
            }
            int nlf = NLF_PTR[j];
            nl = (int)LF_PTR[(long)j * (long)NM + (long)(nlf - 1)];
            NLF_PTR[j] = nlf - 1;
        }
        nl = simd_shuffle(nl, 0);
        if (simd_shuffle(did_sf, 0) != 0) wsync();
        coop_relabel(ctx, j, lane, at, npc, nl);
        if (lane == 0) {
            if (UF == 1) {
                UPS_PTR[(long)j * (long)NM + (long)nl] = (idx_t)nl;
            }
        }
        wsync();
    }
    return w;
}

struct SelectOut {
    long code;
    ulong s;
    ulong t;
    ulong tot;
    long draws;
    int r;
    int p1;
    int p2;
};

inline SelectOut step_select(Ctx ctx, int i, ulong s, ulong t) {
    int P = GET_P();
    int R = GET_R();
    int NB = GET_NB();
    int TOT = R + NB;
    float invs = ctx.p->invs;
    ulong tau_bits = ctx.p->tau_bits;
    int tau_neg = ctx.p->tau_neg;

    device const ulong* CUM = CUM_PTR + (long)i * (long)ctx.p->CUM_STRIDE;
    device const idx_t* IMG = IMG_PTR + (long)i * (long)ctx.p->NIMGS_ALLOC;
    device const int* NIMG = NIMG_PTR + (long)i * (long)P;
    device int* SEL = SEL_PTR + (long)i * 2L;

    long draws = 0L;
    ulong tot = CUM[TOT];
    if (tot >= LIMIT_RATE) {
        return {OVERFLOW_FLAG, s, t, 0UL, draws, 0, 0, 0};
    }
    if (tot == 0UL) {
        return {C_DONE, s, t, tot, draws, 0, 0, 0};
    }
    s = s + GAMMA;
    ulong z1 = mix64(s);
    float dt = wait_dt(ctx, z1, tot);
    t = f64_add_pos_f32(t, dt);
    if (tau_neg != 0 || t > tau_bits) {
        return {C_DONE, s, t, tot, draws, 0, 0, 0};
    }

    s = s + GAMMA;
    ulong rr = mulhi(mix64(s), tot);
    int b = 0;
    while (b < NB - 1) {
        ulong v = CUM[R + b];
        if (rr < v) break;
        rr -= v;
        b += 1;
    }
    int r = b * BLK;
    int rl = r + BLK - 1;
    if (rl > R - 1) rl = R - 1;
    while (r < rl) {
        ulong v = CUM[r];
        if (rr < v) break;
        rr -= v;
        r += 1;
    }

#if HAS_TV
    {
        int th = thin_accept(ctx, i, r, t, s);
        if (th < 0) return {BADSEL_FLAG, s, t, tot, draws, 0, 0, 0};
        if (th == 0) return {C_THIN, s, t, tot, draws, 0, 0, 0};
    }
#endif

    if (R_KIND_PTR[r] == 1) {
        int p = R_PAT_PTR[r * 2];
        ulong n = (ulong)(long)NIMG[p];
        ulong u = 0UL;
        if (n > 1UL) {
            s = s + GAMMA;
            u = mulhi(mix64(s), n);
        }
        SEL[0] = (int)IMG[(int)P_OFF_PTR[p] + (int)u];
        draws += 1L;
        return {C_CONT, s, t, tot, draws, r, 0, 0};
    }
    int p1 = R_PAT_PTR[r * 2];
    int p2 = R_PAT_PTR[r * 2 + 1];
    ulong n1 = (ulong)(long)NIMG[p1];
    ulong n2 = (ulong)(long)NIMG[p2];
    int o1 = (int)P_OFF_PTR[p1];
    int o2 = (int)P_OFF_PTR[p2];
    long j = 0L;
    int a = -1;
    int bb = -1;
    int acc = 0;
    while (j < JMAX) {
        s = s + GAMMA;
        a = (int)IMG[o1 + (int)mulhi(mix64(s), n1)];
        s = s + GAMMA;
        bb = (int)IMG[o2 + (int)mulhi(mix64(s), n2)];
        j += 1L;
        if (cxof(ctx, i, div_nc(ctx, a)) != cxof(ctx, i, div_nc(ctx, bb))) {
            acc = 1;
            break;
        }
    }
    draws += 2L * j;
    if (acc == 0) {
        return {C_PARK_PAIR, s, t, tot, draws, r, p1, p2};
    }
    SEL[0] = a;
    SEL[1] = bb;
    return {C_CONT, s, t, tot, draws, r, 0, 0};
}

struct ApplyOut {
    long code;
    int kind;
    int nd;
    int nt;
    int a1;
    int a2;
    int a3;
};

inline ApplyOut step_apply(Ctx ctx, int i, int r) {
    int NM = ctx.p->NM;
    long base_m = (long)i * (long)NM;
    device const int* SEL = SEL_PTR + (long)i * 2L;
    device int* JS = JS_PTR + (long)i * (long)ctx.p->CMAX;
    device int* DIR = DIR_PTR + (long)i * (long)ctx.p->DMAX;
    device const idx_t* PR = PR_PTR + (long)i * (long)ctx.p->NSITE;
    device const idx_t* CX = CX_PTR + base_m;
    device const idx_t* CS = CS_PTR + base_m;
    device idx_t* LF = LF_PTR + base_m;

    int j0 = J_PTR_PTR[r];
    int nj = J_PTR_PTR[r + 1] - j0;
    for (int e = 0; e < nj; ++e) {
        int q = j0 + e;
        int ss = SEL[J_SLOT_PTR[q]];
        if (J_END_PTR[q] == 1) {
            ss = (int)PR[ss];
        }
        JS[e] = ss;
    }

    int nt = 0;
    for (int e = 0; e < nj; ++e) {
        int m = div_nc(ctx, JS[e]);
        int dup = 0;
        for (int q = 0; q < nt; ++q) {
            if (DIR[q] == m) { dup = 1; break; }
        }
        if (dup == 0) {
            DIR[nt] = m;
            nt += 1;
        }
    }
    int nd = dirty_mols(ctx, i, nt);
    int act = R_ACT_PTR[r];

    if (act == 1) {
        int bo = O_PTR_PTR[r] + R_BOP_PTR[r];
        int ma = div_nc(ctx, JS[O_A_PTR[bo]]);
        int mb = div_nc(ctx, JS[O_B_PTR[bo]]);
        int ca = cxof(ctx, i, ma);
        int cb = cxof(ctx, i, mb);
        if (ca != cb) {
            if (UF == 1) {
                merge_uf(ctx, i, ca, cb);
            } else {
                int small = ca;
                int big = cb;
                if ((int)CS[ca] > (int)CS[cb] || ((int)CS[ca] == (int)CS[cb] && ca < cb)) {
                    small = cb;
                    big = ca;
                }
                int m0 = ((int)CX[ma] == small) ? ma : mb;
                if ((int)CS[small] > BUD) {
                    return {C_PARK, 1, nd, nt, m0, small, big};
                }
                STM_PTR[i] += 2L;
                int nsm = collect_bfs(ctx, i, m0, (mks_t)STM_PTR[i], 0);
                relabel_piece(ctx, i, 0, nsm, big);
                NLF_PTR[i] += 1;
                LF[NLF_PTR[i] - 1] = (idx_t)small;
            }
        }
    }

    apply_ops(ctx, i, r);

    if (act == 2) {
        int bo = O_PTR_PTR[r] + R_BOP_PTR[r];
        int ma = div_nc(ctx, JS[O_A_PTR[bo]]);
        int mb = div_nc(ctx, JS[O_B_PTR[bo]]);
        STM_PTR[i] += 2L;
        SplitOut sp = split_bfs_b(ctx, i, ma, mb, (mks_t)STM_PTR[i]);
        if (sp.second == 1) {
            return {C_PARK, 2, nd, nt, ma, mb, 0};
        }
        if (sp.w == 0) {
            if (unsplit_null(ctx, i, r) == 1) {
                return {C_NULL, 0, nd, nt, 0, 0, 0};
            }
        } else {
            split_relabel(ctx, i, sp.w);
        }
    }

    if (tail_update(ctx, i, r, nd, nt) != 0) {
        return {OVERFLOW_FLAG, 0, nd, nt, 0, 0, 0};
    }
    return {C_EV, 0, nd, nt, 0, 0, 0};
}

inline long resume_one(Ctx ctx, int i, int kind, int r, int nd, int nt, int w) {
    if (kind == 1) {
        apply_ops(ctx, i, r);
    } else if (w == 0) {
        if (unsplit_null(ctx, i, r) == 1) {
            return C_NULL;
        }
    }
    if (tail_update(ctx, i, r, nd, nt) != 0) {
        return OVERFLOW_FLAG;
    }
    return C_EV;
}

#if LANES > 1
// Multi-lane cooperative walk kernel (LANES in {2, 4, 8}; 32/LANES walkers/simdgroup):
//  - LANESx more simdgroups/GPU-core for latency hiding + LANESx less warp divergence
//  - LANES-wide bit-exact parallel JMAX rejection sampling
//  - 32-lane cooperative pair_exact and 32-lane cooperative BFS/relabel
inline SelectOut step_select_head(Ctx ctx, int i, ulong s, ulong t) {
    int P = GET_P();
    int R = GET_R();
    int NB = GET_NB();
    int TOT = R + NB;
    float invs = ctx.p->invs;
    ulong tau_bits = ctx.p->tau_bits;
    int tau_neg = ctx.p->tau_neg;

    device const ulong* CUM = CUM_PTR + (long)i * (long)ctx.p->CUM_STRIDE;
    device const idx_t* IMG = IMG_PTR + (long)i * (long)ctx.p->NIMGS_ALLOC;
    device const int* NIMG = NIMG_PTR + (long)i * (long)P;
    device int* SEL = SEL_PTR + (long)i * 2L;

    ulong tot = CUM[TOT];
    if (tot >= LIMIT_RATE) {
        return {OVERFLOW_FLAG, s, t, 0UL, 0L, 0, 0, 0};
    }
    if (tot == 0UL) {
        return {C_DONE, s, t, tot, 0L, 0, 0, 0};
    }
    s = s + GAMMA;
    ulong z1 = mix64(s);
    float dt = wait_dt(ctx, z1, tot);
    t = f64_add_pos_f32(t, dt);
    if (tau_neg != 0 || t > tau_bits) {
        return {C_DONE, s, t, tot, 0L, 0, 0, 0};
    }

    s = s + GAMMA;
    ulong rr = mulhi(mix64(s), tot);
    int b = 0;
    while (b < NB - 1) {
        ulong v = CUM[R + b];
        if (rr < v) break;
        rr -= v;
        b += 1;
    }
    int r = b * BLK;
    int rl = r + BLK - 1;
    if (rl > R - 1) rl = R - 1;
    while (r < rl) {
        ulong v = CUM[r];
        if (rr < v) break;
        rr -= v;
        r += 1;
    }

#if HAS_TV
    {
        int th = thin_accept(ctx, i, r, t, s);
        if (th < 0) return {BADSEL_FLAG, s, t, tot, 0L, 0, 0, 0};
        if (th == 0) return {C_THIN, s, t, tot, 0L, 0, 0, 0};
    }
#endif

    if (R_KIND_PTR[r] == 1) {
        int p = R_PAT_PTR[r * 2];
        ulong n = (ulong)(long)NIMG[p];
        ulong u = 0UL;
        if (n > 1UL) {
            s = s + GAMMA;
            u = mulhi(mix64(s), n);
        }
        SEL[0] = (int)IMG[(int)P_OFF_PTR[p] + (int)u];
        return {C_CONT, s, t, tot, 1L, r, 0, 0};
    }
    int p1 = R_PAT_PTR[r * 2];
    int p2 = R_PAT_PTR[r * 2 + 1];
    return {C_CONT_PAIR, s, t, tot, 0L, r, p1, p2};
}

kernel void k_walk(
    device uchar* state [[buffer(0)]],
    constant uchar* tbl [[buffer(1)]],
    constant GStoreParams& prm [[buffer(2)]],
#if HAS_PARAMS
    const device uchar* ptbl [[buffer(3)]],
#endif
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
#if HAS_PARAMS
    Ctx ctx = {state, tbl, &prm, ptbl};
#else
    Ctx ctx = {state, tbl, &prm};
#endif
    int i = (int)(gid >> LANES_SH);
    uint g = lane & (uint)LANES_M;
    ushort wbase = (ushort)(lane & ~(uint)LANES_M);
    int live = 0;
    ulong s = 0UL;
    if (i < prm.nwalkers) {
        if (g == 0u) {
            s = S_PTR[i];
            if (EV_PTR[i] >= 0L) live = 1;
        }
        live = simd_shuffle(live, wbase);
    }
    ulong t = 0UL;
    long ev = 0L;
    ulong mx = 0UL;
    long nu = 0L;
    long dr = 0L;
    long fl = 0L;

    int P = GET_P();
    device const idx_t* IMG_i = (i < prm.nwalkers) ? (IMG_PTR + (long)i * (long)prm.NIMGS_ALLOC) : IMG_PTR;
    device const int* NIMG_i = (i < prm.nwalkers) ? (NIMG_PTR + (long)i * (long)P) : NIMG_PTR;

    while (true) {
        int do_apply = 0;
        int do_pair = 0;
        int park_pair = 0;
        int r = 0;
        int p1 = 0;
        int p2 = 0;
        if (live == 1 && g == 0u) {
            SelectOut sel = step_select_head(ctx, i, s, t);
            s = sel.s;
            t = sel.t;
            dr += sel.draws;
            if (sel.tot > mx) mx = sel.tot;
            if (sel.code == C_DONE) {
                live = 0;
            } else if (sel.code < 0L) {
                fl = sel.code;
                live = 0;
#if HAS_TV
            } else if (sel.code == C_THIN) {
                nu += 1L;
#endif
            } else if (sel.code == C_CONT_PAIR) {
                do_pair = 1;
                do_apply = 1;
                r = sel.r;
                p1 = sel.p1;
                p2 = sel.p2;
            } else {
                do_apply = 1;
                r = sel.r;
            }
        }
        live = simd_shuffle(live, wbase);
        do_pair = simd_shuffle(do_pair, wbase);

        // 4-lane parallel bit-exact JMAX rejection sampling
        if (wballot(do_pair == 1) != 0u) {
            ulong s_pair = wshfl_u64(s, wbase);
            int p1_b = simd_shuffle(p1, wbase);
            int p2_b = simd_shuffle(p2, wbase);
            ulong n1 = 0UL, n2 = 0UL;
            int o1 = 0, o2 = 0;
            if (do_pair == 1) {
                n1 = (ulong)(long)NIMG_i[p1_b];
                n2 = (ulong)(long)NIMG_i[p2_b];
                o1 = (int)P_OFF_PTR[p1_b];
                o2 = (int)P_OFF_PTR[p2_b];
            }
            bool in_pair = (do_pair == 1);
            long j0 = 0L;
            while (j0 < JMAX && wballot(in_pair) != 0u) {
                bool ok = false;
                int a_g = -1;
                int b_g = -1;
                if (in_pair) {
                    long j = j0 + (long)g;
                    if (j < JMAX) {
                        ulong sa = s_pair + (ulong)(2L * j + 1L) * GAMMA;
                        ulong sb = sa + GAMMA;
                        a_g = (int)IMG_i[o1 + (int)mulhi(mix64(sa), n1)];
                        b_g = (int)IMG_i[o2 + (int)mulhi(mix64(sb), n2)];
                        ok = (cxof_ro(ctx, i, div_nc(ctx, a_g)) != cxof_ro(ctx, i, div_nc(ctx, b_g)));
                    }
                }
                uint hit4 = (wballot(ok) >> (uint)wbase) & LANES_BM;
                if (in_pair && hit4 != 0u) {
                    uint f = ctz(hit4);
                    int aw = simd_shuffle(a_g, (ushort)(wbase + f));
                    int bw = simd_shuffle(b_g, (ushort)(wbase + f));
                    long jw = j0 + (long)f + 1L;
                    if (g == 0u) {
                        if (UF == 1) {
                            cxof(ctx, i, div_nc(ctx, aw));
                            cxof(ctx, i, div_nc(ctx, bw));
                        }
                        s = s_pair + (ulong)(2L * jw) * GAMMA;
                        dr += 2L * jw;
                        device int* SEL = SEL_PTR + (long)i * 2L;
                        SEL[0] = aw;
                        SEL[1] = bw;
                    }
                    in_pair = false;
                }
                j0 += (long)LANES;
            }
            if (in_pair && g == 0u) {
                s = s_pair + (ulong)(2L * JMAX) * GAMMA;
                dr += 2L * JMAX;
                park_pair = 1;
            }
        }

        uint ppm = wballot(g == 0u && park_pair == 1);
        while (ppm != 0u) {
            ushort L = (ushort)ctz(ppm);
            ppm &= (ppm - 1u);
            int jj = simd_shuffle(i, L);
            ulong sj = wshfl_u64(s, L);
            int rj = simd_shuffle(r, L);
            int p1j = simd_shuffle(p1, L);
            int p2j = simd_shuffle(p2, L);
            PairOut po = coop_pair_exact(ctx, jj, (int)lane, sj, rj, p1j, p2j);
            if (lane == (uint)L) {
                s = po.s;
                dr += 2L;
                device int* SEL = SEL_PTR + (long)i * 2L;
                SEL[0] = po.a;
                SEL[1] = po.bb;
            }
        }

        int park = 0;
        int kind = 0;
        int nd = 0;
        int nt = 0;
        int a1 = 0;
        int a2 = 0;
        int a3 = 0;
        if (g == 0u && do_apply == 1) {
            ApplyOut ao = step_apply(ctx, i, r);
            if (ao.code < 0L) {
                fl = ao.code;
                live = 0;
            } else if (ao.code == C_PARK) {
                park = 1;
                kind = ao.kind;
                nd = ao.nd;
                nt = ao.nt;
                a1 = ao.a1;
                a2 = ao.a2;
                a3 = ao.a3;
            } else {
                ev += 1L;
                if (ao.code == C_NULL) nu += 1L;
            }
        }

        uint pm = wballot(g == 0u && park == 1);
        int wres = 0;
        while (pm != 0u) {
            ushort L = (ushort)ctz(pm);
            pm &= (pm - 1u);
            int jj = simd_shuffle(i, L);
            int kj = simd_shuffle(kind, L);
            int b1 = simd_shuffle(a1, L);
            int b2 = simd_shuffle(a2, L);
            int b3 = simd_shuffle(a3, L);
            int w = coop_finish(ctx, jj, (int)lane, kj, b1, b2, b3);
            if (lane == (uint)L) {
                wres = w;
            }
        }
        if (g == 0u && park == 1) {
            long code = resume_one(ctx, i, kind, r, nd, nt, wres);
            if (code < 0L) {
                fl = code;
                live = 0;
            } else {
                ev += 1L;
                if (code == C_NULL) nu += 1L;
            }
        }
        live = simd_shuffle(live, wbase);
        if (wballot(live == 1) == 0u) break;
    }

    if (g == 0u && i < prm.nwalkers) {
        S_PTR[i] = s;
        if (fl < 0L) {
            EV_PTR[i] = fl;
        } else if (EV_PTR[i] >= 0L) {
            EV_PTR[i] += ev;
        }
        if (mx > MX_PTR[i]) MX_PTR[i] = mx;
        NUL_PTR[i] += nu;
        DRW_PTR[i] += dr;
    }
}
#else
kernel void k_walk(
    device uchar* state [[buffer(0)]],
    constant uchar* tbl [[buffer(1)]],
    constant GStoreParams& prm [[buffer(2)]],
#if HAS_PARAMS
    const device uchar* ptbl [[buffer(3)]],
#endif
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
#if HAS_PARAMS
    Ctx ctx = {state, tbl, &prm, ptbl};
#else
    Ctx ctx = {state, tbl, &prm};
#endif
    int i = (int)gid;
    int live = 0;
    ulong s = 0UL;
    if (i < prm.nwalkers) {
        s = S_PTR[i];
        if (EV_PTR[i] >= 0L) live = 1;
    }
    ulong t = 0UL;
    long ev = 0L;
    ulong mx = 0UL;
    long nu = 0L;
    long dr = 0L;
    long fl = 0L;

    while (true) {
        int do_apply = 0;
        int park_pair = 0;
        int r = 0;
        int p1 = 0;
        int p2 = 0;
        if (live == 1) {
            SelectOut sel = step_select(ctx, i, s, t);
            s = sel.s;
            t = sel.t;
            dr += sel.draws;
            if (sel.tot > mx) mx = sel.tot;
            if (sel.code == C_DONE) {
                live = 0;
            } else if (sel.code < 0L) {
                fl = sel.code;
                live = 0;
#if HAS_TV
            } else if (sel.code == C_THIN) {
                nu += 1L;
#endif
            } else if (sel.code == C_PARK_PAIR) {
                park_pair = 1;
                do_apply = 1;
                r = sel.r;
                p1 = sel.p1;
                p2 = sel.p2;
            } else {
                do_apply = 1;
                r = sel.r;
            }
        }
        uint ppm = wballot(park_pair == 1);
        while (ppm != 0u) {
            ushort L = (ushort)ctz(ppm);
            ppm &= (ppm - 1u);
            int jj = simd_shuffle(i, L);
            ulong sj = wshfl_u64(s, L);
            int rj = simd_shuffle(r, L);
            int p1j = simd_shuffle(p1, L);
            int p2j = simd_shuffle(p2, L);
            PairOut po = coop_pair_exact(ctx, jj, (int)lane, sj, rj, p1j, p2j);
            if (lane == (uint)L) {
                s = po.s;
                dr += 2L;
                device int* SEL = SEL_PTR + (long)i * 2L;
                SEL[0] = po.a;
                SEL[1] = po.bb;
            }
        }

        int park = 0;
        int kind = 0;
        int nd = 0;
        int nt = 0;
        int a1 = 0;
        int a2 = 0;
        int a3 = 0;
        if (do_apply == 1) {
            ApplyOut ao = step_apply(ctx, i, r);
            if (ao.code < 0L) {
                fl = ao.code;
                live = 0;
            } else if (ao.code == C_PARK) {
                park = 1;
                kind = ao.kind;
                nd = ao.nd;
                nt = ao.nt;
                a1 = ao.a1;
                a2 = ao.a2;
                a3 = ao.a3;
            } else {
                ev += 1L;
                if (ao.code == C_NULL) nu += 1L;
            }
        }

        uint pm = wballot(park == 1);
        int wres = 0;
        while (pm != 0u) {
            ushort L = (ushort)ctz(pm);
            pm &= (pm - 1u);
            int jj = simd_shuffle(i, L);
            int kj = simd_shuffle(kind, L);
            int b1 = simd_shuffle(a1, L);
            int b2 = simd_shuffle(a2, L);
            int b3 = simd_shuffle(a3, L);
            int w = coop_finish(ctx, jj, (int)lane, kj, b1, b2, b3);
            if (lane == (uint)L) {
                wres = w;
            }
        }
        if (park == 1) {
            long code = resume_one(ctx, i, kind, r, nd, nt, wres);
            if (code < 0L) {
                fl = code;
                live = 0;
            } else {
                ev += 1L;
                if (code == C_NULL) nu += 1L;
            }
        }
        if (wballot(live == 1) == 0u) break;
    }

    if (i < prm.nwalkers) {
        S_PTR[i] = s;
        if (fl < 0L) {
            EV_PTR[i] = fl;
        } else if (EV_PTR[i] >= 0L) {
            EV_PTR[i] += ev;
        }
        if (mx > MX_PTR[i]) MX_PTR[i] = mx;
        NUL_PTR[i] += nu;
        DRW_PTR[i] += dr;
    }
}
#endif
#endif

#if HAS_PARAMS
kernel void k_recalc(
    device uchar* state [[buffer(0)]],
    constant uchar* tbl [[buffer(1)]],
    constant GStoreParams& prm [[buffer(2)]],
    const device uchar* ptbl [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    int i = (int)gid;
    if (i >= prm.nwalkers) return;
    Ctx ctx = {state, tbl, &prm, ptbl};
    if (EV_PTR[i] < 0L) return;
    if (set_rates(ctx, i) != 0) {
        EV_PTR[i] = OVERFLOW_FLAG;
    }
}
#endif
"""

_INIT_SIG = [
    ("state",  "array", "uchar", "B"),
    ("tbl",    "array", "uchar", "B"),
    ("prm",    "array", "uchar", "B"),
    ("hstate", "array", "uchar", "B"),
]

_INIT_PARAMS_SIG = [
    ("state",  "array", "uchar", "B"),
    ("tbl",    "array", "uchar", "B"),
    ("prm",    "array", "uchar", "B"),
    ("ptbl",   "array", "uchar", "B"),
    ("hstate", "array", "uchar", "B"),
]

_WALK_SIG = [
    ("state", "array", "uchar", "B"),
    ("tbl",   "array", "uchar", "B"),
    ("prm",   "array", "uchar", "B"),
]

_WALK_PARAMS_SIG = [
    ("state", "array", "uchar", "B"),
    ("tbl",   "array", "uchar", "B"),
    ("prm",   "array", "uchar", "B"),
    ("ptbl",  "array", "uchar", "B"),
]

_EXPORT_SIG = [
    ("cstate", "array", "uchar", "B"),
    ("hstate", "array", "uchar", "B"),
    ("prm",    "array", "uchar", "B"),
]

_METAL_KERNELS: dict = {}
_METAL_SPEC_CACHE: dict = {}
_METAL_LOCK = threading.Lock()


def choose_lanes(flags: tuple[int, int, int, int, int], n: int, nm: int = 0, hip: bool = False) -> int:
    """Select lanes-per-walker for gstore Metal walk kernel (1, 2, 4, 8, or 16).

    Targets ~8192 active GPU threads (256 simdgroups = 16 simdgroups/core on Apple M5 Pro)
    for large-graph memory-latency hiding, reduced warp divergence, and parallel JMAX
    rejection; targets ~2048 threads for small L2-resident graphs (NM < 200).
    hip: measured on an RX 9070 XT. ~32768 threads fill the card; above ~1.6 million molecules in all (~200 MB of state,
    far more than its caches hold) fewer walkers at a time are faster. A heuristic: 57 measured points average 98 % of the
    best lane count's speed, the lowest 83 %; on models left out of the fit the lowest was 67 %. Any choice gives the same walkers.
    """
    if not int(flags[4]):
        return 1
    env = os.environ.get("EZG_GSTORE_LANES", "auto").strip().lower()
    if env in ("1", "2", "4", "8", "16", "32"):
        return int(env)
    n_i = int(n)
    if n_i <= 0:
        return 1
    target = 32768 if hip else 8192
    lanes = 1
    if hip and n_i * int(nm) > 1_600_000:
        lanes = 16 if nm >= 500 else 8
    while lanes < 16 and n_i * (lanes * 2) <= target:
        lanes *= 2
    return lanes


def metal_kernels(flags: tuple[int, int, int, int, int], bud: int, jmax: int,
                  compact: int = 0, gm=None, lanes: int = 1, has_params: int = 0, has_tv: int = 0):
    """Compile and cache gstore Metal kernels.

    When `has_params=0` (default): returns `(k_init, k_walk)` or `(k_init, k_walk, k_export)`.
    When `has_params=1`: returns `(k_init, k_walk, k_recalc, k_export)` (`k_export` is None if `compact=0`).
    """
    eff_lanes = int(lanes) if int(flags[4]) else 1
    hp = int(bool(has_params))
    htv = int(bool(has_tv))
    base_key = (tuple(int(x) for x in flags), int(bud), int(jmax), int(bool(compact)), eff_lanes, hp, htv)
    base = _METAL_KERNELS.get(base_key)
    if base is None:
        with _METAL_LOCK:
            base = _METAL_KERNELS.get(base_key)
            if base is None:
                src = emit_msl(
                    base_key[0], base_key[1], base_key[2],
                    compact=base_key[3], lanes=base_key[4],
                    has_params=hp, has_tv=htv,
                )
                k_init = _metal.MetalKernel(src, "k_init", _INIT_PARAMS_SIG if hp else _INIT_SIG)
                k_walk = _metal.MetalKernel(src, "k_walk", _WALK_PARAMS_SIG if hp else _WALK_SIG)
                k_recalc = _metal.MetalKernel(src, "k_recalc", _WALK_PARAMS_SIG) if hp else None
                k_export = _metal.MetalKernel(src, "k_export", _EXPORT_SIG) if base_key[3] else None
                base = (k_init, k_walk, k_recalc, k_export)
                _METAL_KERNELS[base_key] = base

    k_init_b, k_walk_b, k_recalc_b, k_export = base
    if gm is None:
        fc = ((0, 0), (1, 0), (2, 0), (3, 0), (4, 1))
    else:
        fc_nc = int(gm.NC) if 1 <= int(gm.NC) <= 8 else 0
        fc_p = int(gm.P) if 1 <= int(gm.P) <= 8 else 0
        fc_r = int(gm.R) if 1 <= int(gm.R) <= 8 else 0
        fc_nb = int(gm.NB) if 1 <= int(gm.NB) <= 4 else 0
        fc_ctx = 1 if int(gm.tab["x_ptr"][-1]) > 0 else 0
        fc = ((0, fc_nc), (1, fc_p), (2, fc_r), (3, fc_nb), (4, fc_ctx))

    spec_key = (base_key, fc)
    spec = _METAL_SPEC_CACHE.get(spec_key)
    if spec is None:
        with _METAL_LOCK:
            spec = _METAL_SPEC_CACHE.get(spec_key)
            if spec is None:
                ki = k_init_b.specialize(fc)
                kw = k_walk_b.specialize(fc)
                kr = k_recalc_b.specialize(fc) if k_recalc_b is not None else None
                spec = (ki, kw, kr, k_export)
                _METAL_SPEC_CACHE[spec_key] = spec

    if hp:
        return spec
    if compact:
        return spec[0], spec[1], spec[3]
    return spec[0], spec[1]
