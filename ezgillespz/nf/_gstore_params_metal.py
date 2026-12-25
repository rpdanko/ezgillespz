"""Apple Metal parameter-table and schedule packing helpers for ezgillespz.nf.gstore_params.

All MSL kernels (`k_init`, `k_walk`, `k_recalc`, `k_export`) are emitted natively by
`ezgillespz.nf._gstore_metal.metal_kernels(..., has_params=1, has_tv=...)` with zero
source string-patching.
"""

from __future__ import annotations

import struct

import numpy as np

from ezgillespz import _metal
from ezgillespz.nf import _gstore_metal as _gm

# Reuse canonical/compact state & static table packing directly from _gstore_metal
can_use_compact = _gm.can_use_compact
alloc_packed_state = _gm.alloc_packed_state
alloc_compact_private_state = _gm.alloc_compact_private_state
pack_static_tables = _gm.pack_static_tables
choose_lanes = _gm.choose_lanes

_PTBL_NAMES = _gm._PTBL_NAMES
_PARAM_FIELDS = list(_gm._PARAM_FIELDS) + list(_gm._PARAM_EXTRA_FIELDS)
_PARAM_STRUCT_FMT = "<" + "".join(fmt for _, _, fmt in _PARAM_FIELDS)
_PARAM_STRUCT_BYTES = struct.calcsize(_PARAM_STRUCT_FMT)

_BASE_BYTES = _gm._PARAM_STRUCT_BYTES
assert _BASE_BYTES % 8 == 0, "base GStoreParams must be 8-byte aligned"

_TAU_BITS_OFF = _gm._TAU_BITS_OFF
_TAU_NEG_OFF = _gm._TAU_NEG_OFF
_PTBL_OFFS_START = _BASE_BYTES
_T0_BITS_OFF = _BASE_BYTES + len(_PTBL_NAMES) * 8
_K_SETS_OFF = _T0_BITS_OFF + 8
_M_SEGS_OFF = _K_SETS_OFF + 4


def _f64_to_u64(val: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(val)))[0]


def pack_param_tables(
    PI: np.ndarray,
    K_TAB: np.ndarray,
    SH_TAB: np.ndarray,
    L_TAB: np.ndarray,
    T_BREAK: np.ndarray,
    THIN_THR: np.ndarray,
):
    """Pack dynamic parameter & time-varying thinning tables into one 8-byte-aligned MetalArray."""
    pi_arr = np.ascontiguousarray(PI, np.int32)
    if pi_arr.size == 0:
        pi_arr = np.zeros(1, np.int32)
    tbr_u64 = np.ascontiguousarray(T_BREAK, np.float64).view(np.uint64)
    arrays = {
        "PI": pi_arr,
        "K_TAB": np.ascontiguousarray(K_TAB, np.uint64),
        "SH_TAB": np.ascontiguousarray(SH_TAB, np.int32),
        "L_TAB": np.ascontiguousarray(L_TAB, np.uint64),
        "T_BREAK": tbr_u64,
        "THIN_THR": np.ascontiguousarray(THIN_THR, np.uint64),
    }
    blob = bytearray()
    offsets = {}
    for nm in _PTBL_NAMES:
        while len(blob) % 8:
            blob.append(0)
        offsets[nm] = len(blob)
        blob += arrays[nm].tobytes()
    while len(blob) % 8:
        blob.append(0)
    buf = _metal.to_device(np.frombuffer(bytes(blob), np.uint8))
    return buf, offsets


def pack_params(
    state_offs: dict,
    table_offs: dict,
    ptbl_offs: dict,
    gm,
    n: int,
    tau: float,
    t0: float,
    bits: int,
    invs: np.float32,
    K_sets: int,
    M_segs: int,
    host_offs: dict | None = None,
) -> bytes:
    """Pack GStoreParams (with HAS_PARAMS tail) matching `_gstore_metal.emit_msl(..., has_params=1)`."""
    tau_f64 = float(tau)
    tau_neg = 1 if tau_f64 < 0.0 else 0
    tau_bits = 0 if tau_f64 <= 0.0 else _f64_to_u64(tau_f64)
    nc_mul, nc_sh = _gm._magic_u32_div(int(gm.NC))
    h_offs = state_offs if host_offs is None else host_offs

    vals = [state_offs[nm] for nm, _, _ in _gm._STATE_SPECS]
    vals += [h_offs[nm] for nm, _, _ in _gm._STATE_SPECS]
    vals += [table_offs[nm] for nm in _gm._STATIC_NAMES]

    invs_f = float(np.float32(invs))
    if -30 <= int(bits) <= 120 and invs_f == float(np.float32(2.0 ** (-int(bits)))):
        invs_eff = float(np.float32(2.0 ** (int(bits) - 30)))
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
    vals += [ptbl_offs[nm] for nm in _PTBL_NAMES]
    vals += [_f64_to_u64(t0), int(K_sets), int(M_segs)]
    return struct.pack(_PARAM_STRUCT_FMT, *vals)


def update_params_tau_t0(prm_view: np.ndarray, tau: float, t0: float) -> None:
    """Patch tau_bits, tau_neg, and t0_bits in place inside the mapped GStoreParams buffer."""
    tau_f64 = float(tau)
    tau_neg = 1 if tau_f64 < 0.0 else 0
    tau_bits = 0 if tau_f64 <= 0.0 else _f64_to_u64(tau_f64)
    struct.pack_into("<Q", prm_view, _TAU_BITS_OFF, tau_bits)
    struct.pack_into("<i", prm_view, _TAU_NEG_OFF, tau_neg)
    struct.pack_into("<Q", prm_view, _T0_BITS_OFF, _f64_to_u64(t0))


def update_params_ptbl(prm_view: np.ndarray, ptbl_offs: dict, K_sets: int, M_segs: int) -> None:
    """Patch ptbl offsets and (K_SETS, M_SEGS) in place inside the mapped GStoreParams buffer."""
    struct.pack_into(
        "<6Q",
        prm_view,
        _PTBL_OFFS_START,
        *(ptbl_offs[nm] for nm in _PTBL_NAMES),
    )
    struct.pack_into("<ii", prm_view, _K_SETS_OFF, int(K_sets), int(M_segs))


def metal_kernels(
    flags: tuple[int, int, int, int, int],
    bud: int,
    jmax: int,
    compact: int = 0,
    gm=None,
    lanes: int = 1,
    has_tv: int = 0,
):
    """Compile and cache `(k_init, k_walk, k_recalc, k_export)` directly from `_gstore_metal`."""
    return _gm.metal_kernels(
        flags, bud, jmax, compact=compact, gm=gm, lanes=lanes, has_params=1, has_tv=int(bool(has_tv)),
    )
