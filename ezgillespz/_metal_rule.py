"""Metal-specialized MSL emitter and launcher for GpuEngineR (rule-level population kernel).

Preserves 100.00% walker-for-walker identity with CpuEngineR while exploiting Apple Silicon hardware:
  - Track 8 AGX bit-exact math (`_nlog_rawE` 32-bit int + `_u35_to_f32`, `_u64_to_f32_lt62`,
    `clkscale_eff = float32(clkscale * 2^-30 / invs)`, `_f32_clock_ticks`)
  - Single-slab AoSoA-32 tiled layout (`tb = SLAB + (gid >> 5) * TILE_STRIDE`): ONE single 64-bit
    pointer register for all per-walker scratch, 128B cache-line aligned sections, shift-only
    `(k << 5u) + lane` indexing, 100% SIMD-32 coalescing + contiguous per-SIMD L1/L2 locality
  - Register-cached sparse diagonal corrections (`D` has only 0-2 active rules in egfr/bcr/fceri!):
    eliminates 95-100% of `D` device memory reads/writes inside the event loop
  - Narrow internal scratch: `uchar SLOT` when `C <= 254`, `ushort SID32` when `ns <= 65535`
  - Program-scope `constant RuleInfo RULES[R]` in Apple GPU uniform constant cache
  - Single-cache-line 16-byte `HashEntry { ulong key; int e0_or_rx; uint tot; }` with direct `j`
    bypass when `tot == 1` (eliminates up to 3 random L2/DRAM misses per event!)
  - Transposed `uchar mm_T[pat, species]` with zero-match fast skip before loading `XC`
  - Packed compact CSR tables (`sisv` uint32, `dm_pv`/`dd_rv`/`sig_pm` uint16, `dr_rule` uint8)
  - `W == 1` specialized bitmap path (zero word-shift/branch overhead for C <= 64)
  - `[[function_constant(0)]]` for `DO_COUNT`, `setBytes` inline `RkScalars`, single-CB multi-chunk walk
"""

from __future__ import annotations

import hashlib
import os
import struct
import threading
import numpy as np

from . import species_kernel as sk


def _align(val: int, boundary: int) -> int:
    return ((val + boundary - 1) // boundary) * boundary


def _align8(buf: bytearray) -> int:
    while len(buf) % 8:
        buf.append(0)
    return len(buf)


def _align16(buf: bytearray) -> int:
    while len(buf) % 16:
        buf.append(0)
    return len(buf)


def _diag_rules_of(rm) -> list[int]:
    """Sorted list of rule indices that can ever have nonzero diagonal correction D[r]."""
    st = rm._fixed if getattr(rm, "_fixed", None) is not None else rm._static_fixed()
    dg_ptr, dg_rule = st[7], st[8]
    n = int(dg_ptr[-1])
    if n <= 0:
        return []
    return sorted({int(r) for r in dg_rule[:n]})


def _hash32_np(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint32, copy=True)
    x ^= (x >> np.uint32(16))
    x = (x * np.uint32(0x45D9F3B))
    x ^= (x >> np.uint32(16))
    x = (x * np.uint32(0x45D9F3B))
    x ^= (x >> np.uint32(16))
    return x


def _pack_static_tables(rm, rules_mode: str, diag_rules: list[int]):
    """Pack rule model static tables into one compact aligned byte blob."""
    import math
    from . import rule_kernel as rk
    m = rm.net
    R, P, ns, nr = int(rm.R), int(rm.P), int(m.ns), int(m.nr)
    has_diag = len(diag_rules) > 0
    diag_map = {r: idx for idx, r in enumerate(diag_rules)}
    st = rm.static()
    sig_ptr, sig_pat, sig_m = st[6], st[7], st[8]
    dg_ptr, dg_rule, dg_w = st[9], st[10], st[11]
    H_key, H_e0, H_tot, e_cum, e_rx = st[12], st[13], st[14], st[15], st[16]
    sp, si, sv = st[17], st[18], st[19]
    dm_ptr, dm_pat, dm_val = st[20], st[21], st[22]
    dd_ptr, dd_rule, dd_val = st[23], st[24], st[25]
    dr_ptr, dr_rule = rm.affected_rules()

    # 1. Compact 8-byte H32 hash table (key32 + packed val32) when dimensions fit in 32 bits,
    #    else 16-byte HashEntry with direct reaction bypass when H_tot == 1.
    valid_mask = H_key != np.uint64(0xFFFFFFFFFFFFFFFF)
    n_ent = int(valid_mask.sum())
    n_multi = int((H_tot[valid_mask] > 1).sum()) if n_ent else 0
    has_multi_h = n_multi > 0
    sp_bits = max(1, int(ns + 1).bit_length())
    r_bits = max(1, int(R).bit_length())
    max_e0 = int(H_e0[valid_mask].max()) if n_ent else 0
    max_tot = int(H_tot[valid_mask].max()) if n_ent else 0
    want_h32 = os.environ.get("EZG_METAL_RK_H32", "1") != "0"
    use_h32 = (
        want_h32
        and (r_bits + 2 * sp_bits <= 32)
        and (max_e0 < (1 << 19))
        and (max_tot < (1 << 12))
        and (nr < (1 << 31))
    )
    h32_len = 0
    if use_h32:
        keys = H_key[valid_mask]
        e0s = H_e0[valid_mask].astype(np.uint32)
        tots = H_tot[valid_mask].astype(np.uint32)
        r_arr = (keys >> np.uint64(rk.KEY_RULE)).astype(np.uint32)
        sa_arr = ((keys >> np.uint64(rk.KEY_SP)) & np.uint64(rk.NONE)).astype(np.uint32)
        sb_raw = (keys & np.uint64(rk.NONE)).astype(np.uint32)
        sb_arr = np.where(sb_raw == np.uint32(rk.NONE), np.uint32(ns), sb_raw)
        k32 = (r_arr << np.uint32(2 * sp_bits)) | (sa_arr << np.uint32(sp_bits)) | sb_arr
        if n_ent > 0 and int(k32.max()) == 0xFFFFFFFF:
            use_h32 = False
        else:
            v32 = np.where(
                tots == np.uint32(1),
                e_rx[e0s].astype(np.uint32),
                np.uint32(0x80000000) | (e0s << np.uint32(12)) | tots,
            )
            h32_len = 1 << max(4, int(math.ceil(math.log2(max(n_ent * 2, 16)))))
            h32_mask = h32_len - 1
            h32_k = np.full(h32_len, np.uint32(0xFFFFFFFF), dtype=np.uint32)
            h32_v = np.zeros(h32_len, dtype=np.uint32)
            if n_ent > 0:
                hs = (_hash32_np(k32) & np.uint32(h32_mask)).tolist()
                k_list = k32.tolist()
                v_list = v32.tolist()
                occ = [False] * h32_len
                for idx_i in range(n_ent):
                    pos = hs[idx_i]
                    while occ[pos]:
                        pos = (pos + 1) & h32_mask
                    occ[pos] = True
                    h32_k[pos] = k_list[idx_i]
                    h32_v[pos] = v_list[idx_i]
            h_arr = np.empty((h32_len, 2), dtype=np.uint32)
            h_arr[:, 0] = h32_k
            h_arr[:, 1] = h32_v
    if not use_h32:
        h_dtype = np.dtype([("key", "<u8"), ("e0_or_rx", "<i4"), ("tot", "<u4")])
        h_arr = np.empty(len(H_key), dtype=h_dtype)
        h_arr["key"] = H_key
        h_arr["tot"] = H_tot
        e0_or_rx = H_e0.astype(np.int32).copy()
        direct_mask = valid_mask & (H_tot == 1)
        if np.any(direct_mask):
            e0_or_rx[direct_mask] = e_rx[H_e0[direct_mask]]
        h_arr["e0_or_rx"] = e0_or_rx

    # 2. Transposed mm_T[pat, species]: uchar if max <= 255 else ushort
    mm_max = int(rm.mm.max()) if rm.mm.size else 0
    mm_u8 = mm_max <= 255
    mm_T = np.ascontiguousarray(rm.mm.T, dtype=np.uint8 if mm_u8 else np.uint16)

    # 3. Compact CSR arrays (remap dg_rule / dd_rule to compact diag_idx when reg_diag is used)
    pack_sisv = (ns <= 65535 and (len(sv) == 0 or (-32768 <= int(sv.min()) and int(sv.max()) <= 32767)))
    pack_dm16 = (P <= 255 and (len(dm_val) == 0 or (-128 <= int(dm_val.min()) and int(dm_val.max()) <= 127)))
    pack_dd16 = (R <= 255 and (len(dd_val) == 0 or (-128 <= int(dd_val.min()) and int(dd_val.max()) <= 127)))
    pack_sig16 = (P <= 255 and (len(sig_m) == 0 or (0 <= int(sig_m.min()) and int(sig_m.max()) <= 255)))
    dr_u8 = R <= 255

    # Compact diag indices (0..len(diag_rules)-1)
    if has_diag:
        dg_didx = np.array([diag_map.get(int(r), 0) for r in dg_rule], dtype=np.int32)
        dd_didx = np.array([diag_map.get(int(r), 0) for r in dd_rule], dtype=np.int32)
    else:
        dg_didx = dg_rule
        dd_didx = dd_rule

    # 4. Unified contiguous per-reaction record stream (`rx_data`, uint32 words):
    #    Merges sp/sisv, dm_ptr/dm_pv, dd_ptr/dd_rv, dr_ptr/dr_rule into ONE cache-line fetch per event,
    #    and stores direct word offsets in H32 / HashEntry / e_cr (eliminating the rx_off indirection too!).
    sp_i32 = sp.astype(np.int32)
    dm_ptr_i32 = dm_ptr.astype(np.int32)
    dd_ptr_i32 = dd_ptr.astype(np.int32)
    dr_ptr_i32 = dr_ptr.astype(np.int32)
    want_rx_pack = os.environ.get("EZG_METAL_RK_RXPACK", "1") != "0"
    sp_lens = np.diff(sp_i32) if nr > 0 else np.zeros(0, np.int32)
    dm_lens = np.diff(dm_ptr_i32) if nr > 0 else np.zeros(0, np.int32)
    dd_lens = np.diff(dd_ptr_i32) if (has_diag and nr > 0) else np.zeros(0, np.int32)
    dr_lens = np.diff(dr_ptr_i32) if (rules_mode == "incr" and nr > 0) else np.zeros(0, np.int32)
    can_rx_pack = (
        want_rx_pack
        and pack_sisv
        and pack_dm16
        and ((not has_diag) or pack_dd16)
        and (rules_mode != "incr" or dr_u8)
        and (nr == 0 or (
            int(sp_lens.max()) <= 255
            and int(dm_lens.max()) <= 255
            and ((not has_diag) or int(dd_lens.max()) <= 255)
            and (rules_mode != "incr" or int(dr_lens.max()) <= 255)
        ))
    )
    rx_data_u32 = None
    rx_off_u32 = None
    if can_rx_pack:
        sisv_u32 = ((sv.astype(np.int16).view(np.uint16).astype(np.uint32) << 16)
                    | si.astype(np.uint16).astype(np.uint32))
        dm_pv_u16 = ((dm_val.astype(np.int8).view(np.uint8).astype(np.uint16) << 8)
                     | dm_pat.astype(np.uint8).astype(np.uint16))
        dd_rv_u16 = (
            ((dd_val.astype(np.int8).view(np.uint8).astype(np.uint16) << 8)
             | dd_didx.astype(np.uint8).astype(np.uint16))
            if has_diag else np.zeros(0, np.uint16)
        )
        dr_u8_arr = dr_rule.astype(np.uint8) if rules_mode == "incr" else np.zeros(0, np.uint8)
        # Word count per reaction: hdr(1) + j(1) + n_si + ceil(n_dm/2) + ceil(n_dd/2) + ceil(n_dr/4)
        w_dm = (dm_lens + 1) >> 1
        w_dd = ((dd_lens + 1) >> 1) if has_diag else np.zeros(nr, np.int32)
        w_dr = ((dr_lens + 3) >> 2) if rules_mode == "incr" else np.zeros(nr, np.int32)
        rec_words = (2 + sp_lens + w_dm + w_dd + w_dr).astype(np.int64)
        total_words = int(rec_words.sum()) if nr > 0 else 4
        if total_words >= (1 << 31):
            can_rx_pack = False
        else:
            rx_off_i64 = np.zeros(nr, dtype=np.int64)
            if nr > 1:
                np.cumsum(rec_words[:-1], out=rx_off_i64[1:])
            rx_off_u32 = rx_off_i64.astype(np.uint32)
            rx_data_u32 = np.zeros(max(total_words, 4), dtype=np.uint32)
            rx_u16 = rx_data_u32.view(np.uint16)
            rx_u8 = rx_data_u32.view(np.uint8)
            sp_l = sp_i32.tolist()
            dm_l = dm_ptr_i32.tolist()
            dd_l = dd_ptr_i32.tolist() if has_diag else None
            dr_l = dr_ptr_i32.tolist() if rules_mode == "incr" else None
            off_l = rx_off_u32.tolist()
            for j in range(nr):
                o = off_l[j]
                s0, s1 = sp_l[j], sp_l[j + 1]
                d0, d1 = dm_l[j], dm_l[j + 1]
                dd0, dd1 = (dd_l[j], dd_l[j + 1]) if has_diag else (0, 0)
                r0, r1 = (dr_l[j], dr_l[j + 1]) if rules_mode == "incr" else (0, 0)
                nsi = s1 - s0
                ndm = d1 - d0
                ndd = dd1 - dd0
                ndr = r1 - r0
                rx_data_u32[o] = (nsi | (ndm << 8) | (ndd << 16) | (ndr << 24))
                rx_data_u32[o + 1] = j
                pos = o + 2
                if nsi:
                    rx_data_u32[pos:pos + nsi] = sisv_u32[s0:s1]
                    pos += nsi
                if ndm:
                    rx_u16[pos * 2:pos * 2 + ndm] = dm_pv_u16[d0:d1]
                    pos += (ndm + 1) >> 1
                if ndd:
                    rx_u16[pos * 2:pos * 2 + ndd] = dd_rv_u16[dd0:dd1]
                    pos += (ndd + 1) >> 1
                if ndr:
                    rx_u8[pos * 4:pos * 4 + ndr] = dr_u8_arr[r0:r1]

    # Patch H / e_rx to store direct rx_off when can_rx_pack is active
    e_cr = None
    if can_rx_pack and nr > 0:
        if use_h32:
            v32_vals = h_arr[:, 1]
            valid_h = h_arr[:, 0] != np.uint32(0xFFFFFFFF)
            single_h = valid_h & ((v32_vals & np.uint32(0x80000000)) == 0)
            if np.any(single_h):
                h_arr[single_h, 1] = rx_off_u32[v32_vals[single_h]]
        else:
            direct_mask = valid_mask & (H_tot == 1)
            if np.any(direct_mask):
                h_arr["e0_or_rx"][direct_mask] = rx_off_u32[e_rx[H_e0[direct_mask]]].astype(np.int32)
        if has_multi_h:
            e_cr = np.empty((len(e_cum), 2), dtype=np.uint32)
            e_cr[:, 0] = e_cum.astype(np.uint32)
            e_cr[:, 1] = rx_off_u32[e_rx]
    elif has_multi_h:
        e_cr = np.empty((len(e_cum), 2), dtype=np.uint32)
        e_cr[:, 0] = e_cum.astype(np.uint32)
        e_cr[:, 1] = e_rx.astype(np.uint32)

    blob = bytearray()
    t_off: dict[str, int] = {}

    def put(name: str, arr: np.ndarray, align16: bool = False):
        t_off[name] = _align16(blob) if align16 else _align8(blob)
        blob.extend(np.ascontiguousarray(arr).tobytes())

    put("H", h_arr, align16=True)
    if has_multi_h:
        put("e_cr", e_cr)
    put("mm_T", mm_T)
    if can_rx_pack:
        put("rx_data", rx_data_u32)
    else:
        put("sp", sp_i32)
        if pack_sisv:
            sisv = ((sv.astype(np.int16).view(np.uint16).astype(np.uint32) << 16)
                    | si.astype(np.uint16).astype(np.uint32))
            put("sisv", sisv)
        else:
            put("si", si.astype(np.int32))
            put("sv", sv.astype(np.int32))
        put("dm_ptr", dm_ptr_i32)
        if pack_dm16:
            dm_pv = ((dm_val.astype(np.int8).view(np.uint8).astype(np.uint16) << 8)
                     | dm_pat.astype(np.uint8).astype(np.uint16))
            put("dm_pv", dm_pv)
        else:
            put("dm_pat", dm_pat.astype(np.int32))
            put("dm_val", dm_val.astype(np.int32))
        if has_diag:
            put("dd_ptr", dd_ptr_i32)
            if pack_dd16:
                dd_rv = ((dd_val.astype(np.int8).view(np.uint8).astype(np.uint16) << 8)
                         | dd_didx.astype(np.uint8).astype(np.uint16))
                put("dd_rv", dd_rv)
            else:
                put("dd_rule", dd_didx)
                put("dd_val", dd_val.astype(np.int32))
        if rules_mode == "incr":
            put("dr_ptr", dr_ptr_i32)
            put("dr_rule", dr_rule.astype(np.uint8 if dr_u8 else np.int32))
    put("sig_ptr", sig_ptr.astype(np.int32))
    if pack_sig16:
        sig_pm = (sig_m.astype(np.uint8).astype(np.uint16) << 8) | sig_pat.astype(np.uint8).astype(np.uint16)
        put("sig_pm", sig_pm)
    else:
        put("sig_pat", sig_pat.astype(np.int32))
        put("sig_m", sig_m.astype(np.int32))
    if has_diag:
        put("dg_ptr", dg_ptr.astype(np.int32))
        put("dg_rule", dg_didx)
        put("dg_w", dg_w.astype(np.int32))

    meta = {
        "mm_u8": mm_u8, "pack_sisv": pack_sisv, "pack_dm16": pack_dm16,
        "pack_dd16": pack_dd16, "pack_sig16": pack_sig16, "dr_u8": dr_u8,
        "use_rx_pack": can_rx_pack,
        "t_off": t_off, "diag_map": diag_map,
        "use_h32": use_h32, "h32_len": h32_len, "sp_bits": sp_bits,
        "has_multi_h": has_multi_h,
    }
    return bytes(blob), meta


def _emit_metal_rk_msl(rm, C: int, hc: int, W: int, rules_mode: str, species: str,
                       layout: str, tpb: int, diag_rules: list[int], no_shift: bool, meta: dict,
                       prefer_aosoa: bool = False):
    """Emit Metal-specialized MSL for GpuEngineR (k_init + k_walk)."""
    max_cols = [0]                                         # the widest per-walker row a 32-bit offset indexes
    from . import rule_kernel as rk
    m = rm.net
    R, P, ns, nr = int(rm.R), int(rm.P), int(m.ns), int(m.nr)
    n_diag = len(diag_rules)
    has_diag = n_diag > 0
    reg_diag = 1 <= n_diag <= 4
    diag_map = meta["diag_map"]
    use_h32 = bool(meta["use_h32"])
    has_multi_h = bool(meta["has_multi_h"])
    hmask = (int(meta["h32_len"]) - 1) if use_h32 else (len(rm.H_key) - 1)
    sp_bits = int(meta["sp_bits"])
    use_bm = 1 if species == "bitmap" else 0
    use_rx_pack = bool(meta["use_rx_pack"])
    # For 32 < C <= 64, store 1 ulong per pattern (single 64-bit load + branchless bm_set/clr/move)
    # and unpack to (uint lo, uint hi) for native 32-bit ctz(uint) in pick_code.
    bm_u64_single = (use_bm == 1) and (32 < C <= 64)
    W32 = (C + 31) >> 5
    bm_elem_t = "ulong" if bm_u64_single else "uint"
    bm_elem_sz = 8 if bm_u64_single else 4
    bm_elem_dt = np.uint64 if bm_u64_single else np.uint32
    bm_word_major = (
        (use_bm == 1) and (not bm_u64_single) and (W32 >= 8) and (P * W32 >= 500)
        and (os.environ.get("EZG_METAL_RK_BMW", "1") != "0")
    )
    tr = set(rk.LAYOUTS[layout])
    bits_hc = hc.bit_length() - 1
    ishift32 = 32 - bits_hc
    imask = hc - 1
    bm_cols = (P if bm_u64_single else P * W32) if use_bm else 1
    t_off = meta["t_off"]

    # Ablation env knobs
    tpb_env = os.environ.get("EZG_METAL_RK_TPB", "").strip()
    eff_tpb = int(tpb_env) if tpb_env else int(tpb)
    aosoa_env = os.environ.get("EZG_METAL_RK_AOSOA", "auto").strip().lower()
    if aosoa_env == "auto":
        # Single-slab AoSoA-32 wins on large-capacity / large-R / generated models (fceri_1, fceri_100, bcr_0.1)
        # and enables zero-copy row-major I/O for WeightedEnsemble (prefer_aosoa=True),
        # while pure SoA keeps peak kernel rate on standalone compact hot-subset incr models (egfr_1).
        use_aosoa = (layout == "soa") and (prefer_aosoa or C > 64 or rules_mode == "generated" or R >= 50)
    else:
        use_aosoa = (aosoa_env != "0") and (layout == "soa")
    b_env = os.environ.get("EZG_METAL_RK_INCR_B", "auto").strip().lower()
    if b_env == "auto":
        # With single-pointer AoSoA, B=8 halves the inner CUM scan when nb stays <=4 (16 < R <= 32)
        # or on large-C memory-latency-bound tiles (C >= 200, R <= 64).
        incr_b = 8 if (use_aosoa and ((16 < R <= 32) or (C >= 200 and 16 < R <= 64))) else 16
    else:
        incr_b = int(b_env)
    incr_b_sh = incr_b.bit_length() - 1
    nb = (R + incr_b - 1) // incr_b
    reg_bs = (rules_mode == "incr" and nb <= 8)
    ncum = max((R if reg_bs else (R + nb)) if rules_mode == "incr" else rk.cum_columns(rules_mode, R), 1)
    use_bypass = os.environ.get("EZG_METAL_RK_BYPASS", "0") == "1"
    if C > 65535:     # slot_t below is at most ushort: SLOT[species] = slot + 1 would wrap silently
        raise ValueError(f"Metal rule kernel: capacity C = {C:,} slots per walker exceeds 65,535 (16-bit slot "
                         "index); use the compact kernel (kind='compact'), whose slot index widens to 32 bits")
    use_u8_slot = (os.environ.get("EZG_METAL_RK_U8SLOT", "1") != "0") and (C <= 254)
    use_u16_sid = use_aosoa and (ns <= 65535)
    tbl_as_env = os.environ.get("EZG_METAL_RK_TBL_AS", "const_device").strip().lower()
    tbl_as = "constant" if tbl_as_env == "constant" else "const device"
    tgm_env = os.environ.get("EZG_METAL_RK_TGM", "0").strip().lower()
    use_tgm = (tgm_env == "1") and (P * eff_tpb * 8 <= 28672)

    slot_t = "uchar" if use_u8_slot else "ushort"
    slot_sz = 1 if use_u8_slot else 2
    sid_int_t = "ushort" if use_u16_sid else "int"
    sid_int_sz = 2 if use_u16_sid else 4

    # Single-slab per-SIMD-32-tile offsets (128B aligned!)
    tile_off: dict[str, int] = {}
    tile_stride = 0
    if use_aosoa:
        def alloc_sec(name: str, count: int, elem_sz: int):
            nonlocal tile_stride
            tile_stride = _align(tile_stride, 128)
            tile_off[name] = tile_stride
            tile_stride += count * 32 * elem_sz

        alloc_sec("SID", C, sid_int_sz)
        alloc_sec("XC", C, 4)
        alloc_sec("SLOT", hc, slot_sz)
        alloc_sec("M", P, 8)
        if has_diag:
            alloc_sec("D", n_diag, 8)
        if rules_mode == "incr":
            alloc_sec("CUM", ncum, 8)
        if use_bm:
            alloc_sec("BM", bm_cols, bm_elem_sz)
        tile_stride = _align(max(tile_stride, 128), 128)

    # Program-scope constant RuleInfo array (with compact diag_idx = 255 if no diagonal!)
    rule_inits = []
    for r in range(R):
        Kr = int(rm.K[r]) & 0xFFFFFFFFFFFFFFFF
        Lv = int(rm.L[r])
        Llim = ((Lv >> 2) if rules_mode == "incr" else Lv) & 0xFFFFFFFFFFFFFFFF
        didx = diag_map[r] if r in diag_map else 255
        rule_inits.append(
            f"    {{0x{Kr:016X}UL, 0x{Llim:016X}UL, {int(rm.p1[r])}, {int(rm.p2[r])}, "
            f"{int(rm.half[r] & 1)}u, {int(rm.shift[r])}u, {didx}u, 0u}}"
        )
    rules_const_def = f"constant RuleInfo RULES[{max(R, 1)}] = {{\n" + ",\n".join(rule_inits) + "\n};\n"

    # Array accessors
    if use_aosoa:
        _type_of = {
            "SID": sid_int_t, "XC": "uint", "SLOT": slot_t,
            "M": "long", "D": "long", "CUM": "ulong", "BM": bm_elem_t,
        }

        def acc(name: str, item_expr: str, cols: int) -> str:
            max_cols[0] = max(max_cols[0], int(cols))
            mt = _type_of[name]
            off_b = tile_off[name]
            return f"((device {mt}*)(tb + {off_b}u))[((uint)({item_expr}) << 5u) + lane]"
    else:
        def acc(name: str, item_expr: str, cols: int) -> str:
            max_cols[0] = max(max_cols[0], int(cols))       # 32-bit offsets: GpuEngineR refuses n * cols >= 2^32 (M5)
            if name in tr:
                return f"{name}[(uint)({item_expr}) * nw + gid]"
            return f"{name}[gid * {cols}u + (uint)({item_expr})]"

    def m_acc(pat_expr: str) -> str:
        if use_tgm:
            return f"tgM[(uint)({pat_expr}) * {eff_tpb}u + lid]"
        return acc("M", pat_expr, P)

    tgm_decl = f"    threadgroup long tgM[{P * eff_tpb}];\n" if use_tgm else ""
    tgm_lid = ",\n    uint lid [[thread_position_in_threadgroup]]" if use_tgm else ""
    tgm_load = (
        f"    for (uint p0 = 0u; p0 < {P}u; ++p0) tgM[p0 * {eff_tpb}u + lid] = {acc('M', 'p0', P)};\n"
        if use_tgm else ""
    )
    tgm_store = (
        f"    for (uint p0 = 0u; p0 < {P}u; ++p0) {acc('M', 'p0', P)} = tgM[p0 * {eff_tpb}u + lid];\n"
        if use_tgm else ""
    )

    # Register-cached D helpers
    if reg_diag:
        d_load = "    " + " ".join(f"long d_reg{k} = {acc('D', f'{k}u', n_diag)};" for k in range(n_diag)) + "\n"
        d_store = "    " + " ".join(f"{acc('D', f'{k}u', n_diag)} = d_reg{k};" for k in range(n_diag)) + "\n"

        def d_read(didx_expr: str) -> str:
            if n_diag == 1:
                return "((ulong)d_reg0)"
            expr = f"((ulong)d_reg{n_diag - 1})"
            for k in range(n_diag - 2, -1, -1):
                expr = f"(({didx_expr} == {k}u) ? (ulong)d_reg{k} : {expr})"
            return expr

        def d_add_stmt(didx_expr: str, dv_expr: str, indent: str) -> str:
            if n_diag == 1:
                return f"{indent}d_reg0 += {dv_expr};\n"
            lines = []
            for k in range(n_diag):
                kw = "if" if k == 0 else "else if"
                lines.append(f"{indent}{kw} ({didx_expr} == {k}u) d_reg{k} += {dv_expr};")
            return "\n".join(lines) + "\n"
    elif has_diag:
        d_load = ""
        d_store = ""

        def d_read(didx_expr: str) -> str:
            return f"((ulong){acc('D', didx_expr, n_diag)})"

        def d_add_stmt(didx_expr: str, dv_expr: str, indent: str) -> str:
            return f"{indent}{acc('D', didx_expr, n_diag)} += {dv_expr};\n"
    else:
        d_load = ""
        d_store = ""
        d_read = lambda didx_expr: "0UL"
        d_add_stmt = lambda didx_expr, dv_expr, indent: ""

    mm_t = "uchar" if meta["mm_u8"] else "ushort"
    dr_t = "uchar" if meta["dr_u8"] else "int"

    # Track 8 bit-exact AGX math constants
    c32 = ", ".join(str(int(v)) for v in sk.NLOG_C)
    n32 = ", ".join(str(int(v)) for v in sk.NLOG_N)
    ln2 = int(sk.NLOG_LN2)
    a3 = int(sk.NLOG_A3)

    def tbl_ptrs(for_init: bool) -> str:
        L = []
        if not for_init:
            if use_h32:
                L.append(f"    {tbl_as} uint2* H32 = ({tbl_as} uint2*)(tbl + {t_off['H']}UL);")
            else:
                L.append(f"    {tbl_as} HashEntry* H = ({tbl_as} HashEntry*)(tbl + {t_off['H']}UL);")
            if has_multi_h:
                L.append(f"    {tbl_as} uint2* e_cr = ({tbl_as} uint2*)(tbl + {t_off['e_cr']}UL);")
            L.append(f"    {tbl_as} {mm_t}* mm_T = ({tbl_as} {mm_t}*)(tbl + {t_off['mm_T']}UL);")
            if use_rx_pack:
                L.append(f"    {tbl_as} uint* rx_data = ({tbl_as} uint*)(tbl + {t_off['rx_data']}UL);")
            else:
                L.append(f"    {tbl_as} int* sp = ({tbl_as} int*)(tbl + {t_off['sp']}UL);")
                if meta["pack_sisv"]:
                    L.append(f"    {tbl_as} uint* sisv = ({tbl_as} uint*)(tbl + {t_off['sisv']}UL);")
                else:
                    L.append(f"    {tbl_as} int* si = ({tbl_as} int*)(tbl + {t_off['si']}UL);")
                    L.append(f"    {tbl_as} int* sv = ({tbl_as} int*)(tbl + {t_off['sv']}UL);")
                L.append(f"    {tbl_as} int* dm_ptr = ({tbl_as} int*)(tbl + {t_off['dm_ptr']}UL);")
                if meta["pack_dm16"]:
                    L.append(f"    {tbl_as} ushort* dm_pv = ({tbl_as} ushort*)(tbl + {t_off['dm_pv']}UL);")
                else:
                    L.append(f"    {tbl_as} int* dm_pat = ({tbl_as} int*)(tbl + {t_off['dm_pat']}UL);")
                    L.append(f"    {tbl_as} int* dm_val = ({tbl_as} int*)(tbl + {t_off['dm_val']}UL);")
                if has_diag:
                    L.append(f"    {tbl_as} int* dd_ptr = ({tbl_as} int*)(tbl + {t_off['dd_ptr']}UL);")
                    if meta["pack_dd16"]:
                        L.append(f"    {tbl_as} ushort* dd_rv = ({tbl_as} ushort*)(tbl + {t_off['dd_rv']}UL);")
                    else:
                        L.append(f"    {tbl_as} int* dd_rule = ({tbl_as} int*)(tbl + {t_off['dd_rule']}UL);")
                        L.append(f"    {tbl_as} int* dd_val = ({tbl_as} int*)(tbl + {t_off['dd_val']}UL);")
                if rules_mode == "incr":
                    L.append(f"    {tbl_as} int* dr_ptr = ({tbl_as} int*)(tbl + {t_off['dr_ptr']}UL);")
                    L.append(f"    {tbl_as} {dr_t}* dr_rule = ({tbl_as} {dr_t}*)(tbl + {t_off['dr_rule']}UL);")
        if for_init or use_bm:
            L.append(f"    {tbl_as} int* sig_ptr = ({tbl_as} int*)(tbl + {t_off['sig_ptr']}UL);")
            if meta["pack_sig16"]:
                L.append(f"    {tbl_as} ushort* sig_pm = ({tbl_as} ushort*)(tbl + {t_off['sig_pm']}UL);")
            else:
                L.append(f"    {tbl_as} int* sig_pat = ({tbl_as} int*)(tbl + {t_off['sig_pat']}UL);")
                L.append(f"    {tbl_as} int* sig_m = ({tbl_as} int*)(tbl + {t_off['sig_m']}UL);")
        if for_init and has_diag:
            L.append(f"    {tbl_as} int* dg_ptr = ({tbl_as} int*)(tbl + {t_off['dg_ptr']}UL);")
            L.append(f"    {tbl_as} int* dg_rule = ({tbl_as} int*)(tbl + {t_off['dg_rule']}UL);")
            L.append(f"    {tbl_as} int* dg_w = ({tbl_as} int*)(tbl + {t_off['dg_w']}UL);")
        return "\n".join(L)

    # Init kernel pieces
    init_sig_body = (
        "            uint pm = (uint)sig_pm[e];\n"
        "            uint pat = pm & 0xFFu;\n"
        "            long sm = (long)(pm >> 8u);\n"
        if meta["pack_sig16"] else
        "            uint pat = (uint)sig_pat[e];\n"
        "            long sm = (long)sig_m[e];\n"
    )
    init_bm_line = ""
    if use_bm:
        if bm_u64_single:
            init_bm_line = f"            {acc('BM', 'pat', bm_cols)} |= (1UL << (s & 63u));\n"
        elif W32 == 1:
            init_bm_line = f"            {acc('BM', 'pat', bm_cols)} |= (1u << (s & 31u));\n"
        elif bm_word_major:
            init_bm_line = f"            {acc('BM', f'(s >> 5u) * {P}u + pat', bm_cols)} |= (1u << (s & 31u));\n"
        else:
            init_bm_line = f"            {acc('BM', f'pat * {W32}u + (s >> 5u)', bm_cols)} |= (1u << (s & 31u));\n"
    init_diag_zero = f"    for (uint r = 0u; r < {n_diag}u; ++r) {acc('D', 'r', n_diag)} = 0L;\n" if has_diag else ""
    init_diag_loop = (
        "        for (int e = dg_ptr[c], e1 = dg_ptr[c + 1]; e < e1; ++e) {\n"
        f"            {acc('D', '(uint)dg_rule[e]', n_diag)} += x * (long)dg_w[e];\n"
        "        }\n"
    ) if has_diag else ""
    init_bm_zero = f"    for (uint b = 0u; b < {bm_cols}u; ++b) {acc('BM', 'b', bm_cols)} = {'0UL' if bm_u64_single else '0u'};\n" if use_bm else ""

    if use_aosoa:
        slab_ptr_line = f"    uint lane = gid & 31u;\n    device uchar* tb = SLAB + (ulong)(gid >> 5u) * {tile_stride}UL;\n"
        init_copy_slots = (
            f"    device const int* sid_in = SID_io + (ulong)gid * {C}UL;\n"
            f"    device const uint* xc_in = XC_io + (ulong)gid * {C}UL;\n"
        )
        init_load_c = (
            f"        uint c = (uint)sid_in[s];\n"
            f"        uint x_u = xc_in[s];\n"
            f"        {acc('SID', 's', C)} = ({sid_int_t})c;\n"
            f"        {acc('XC', 's', C)} = x_u;\n"
        )
        init_load_x = "        long x = (long)x_u;\n"
        walk_n_hi_decl = "    uint n_hi = n;\n"
        walk_n_hi_upd = "                if (n > n_hi) n_hi = n;\n"
        walk_store_slots = (
            f"    device int* sid_out = SID_io + (ulong)gid * {C}UL;\n"
            f"    device uint* xc_out = XC_io + (ulong)gid * {C}UL;\n"
            "    for (uint s0 = 0u; s0 < n_hi; ++s0) {\n"
            f"        sid_out[s0] = (int){acc('SID', 's0', C)};\n"
            f"        xc_out[s0] = {acc('XC', 's0', C)};\n"
            "    }\n"
        )
        init_io_params = (
            "    device int* SID_io [[buffer(0)]],\n"
            "    device uint* XC_io [[buffer(1)]],\n"
            "    device uchar* SLAB [[buffer(2)]],\n"
            "    device int* N [[buffer(3)]],\n"
            f"    {tbl_as} uchar* tbl [[buffer(4)]],\n"
            "    constant RkScalars& scl [[buffer(5)]],\n"
            "    uint gid [[thread_position_in_grid]]"
        )
        walk_io_params = (
            "    device int* SID_io [[buffer(0)]],\n"
            "    device uint* XC_io [[buffer(1)]],\n"
            "    device uchar* SLAB [[buffer(2)]],\n"
            "    device int* N [[buffer(3)]],\n"
            "    device ulong* S [[buffer(4)]],\n"
            "    device long* EV [[buffer(5)]],\n"
            "    device ulong* MX [[buffer(6)]],\n"
            "    device int* CNT [[buffer(7)]],\n"
            f"    {tbl_as} uchar* tbl [[buffer(8)]],\n"
            "    constant RkScalars& scl [[buffer(9)]],\n"
            f"    uint gid [[thread_position_in_grid]]{tgm_lid}"
        )
        unused_voids = ""
    else:
        slab_ptr_line = ""
        init_copy_slots = ""
        init_load_c = f"        uint c = (uint){acc('SID', 's', C)};\n"
        init_load_x = f"        long x = (long){acc('XC', 's', C)};\n"
        walk_n_hi_decl = ""
        walk_n_hi_upd = ""
        walk_store_slots = ""
        init_io_params = (
            "    device int* SID [[buffer(0)]],\n"
            "    device uint* XC [[buffer(1)]],\n"
            f"    device {slot_t}* SLOT [[buffer(2)]],\n"
            "    device long* M [[buffer(3)]],\n"
            "    device long* D [[buffer(4)]],\n"
            f"    device {bm_elem_t}* BM [[buffer(5)]],\n"
            "    device int* N [[buffer(6)]],\n"
            f"    {tbl_as} uchar* tbl [[buffer(7)]],\n"
            "    constant RkScalars& scl [[buffer(8)]],\n"
            "    uint gid [[thread_position_in_grid]]"
        )
        walk_io_params = (
            "    device int* SID [[buffer(0)]],\n"
            "    device uint* XC [[buffer(1)]],\n"
            f"    device {slot_t}* SLOT [[buffer(2)]],\n"
            "    device long* M [[buffer(3)]],\n"
            "    device long* D [[buffer(4)]],\n"
            "    device ulong* CUM [[buffer(5)]],\n"
            f"    device {bm_elem_t}* BM [[buffer(6)]],\n"
            "    device int* N [[buffer(7)]],\n"
            "    device ulong* S [[buffer(8)]],\n"
            "    device long* EV [[buffer(9)]],\n"
            "    device ulong* MX [[buffer(10)]],\n"
            "    device int* CNT [[buffer(11)]],\n"
            f"    {tbl_as} uchar* tbl [[buffer(12)]],\n"
            "    constant RkScalars& scl [[buffer(13)]],\n"
            f"    uint gid [[thread_position_in_grid]]{tgm_lid}"
        )
        unused_voids = "    (void)D; (void)BM;\n"

    # Bitmap update helpers (single 64-bit word for 32<C<=64; word-major 32-bit words [W32, P] for C>64)
    def bm_set(sp_expr: str, sl_expr: str) -> str:
        if not use_bm:
            return ""
        pat_expr = "(uint)(sig_pm[e2] & 0xFFu)" if meta["pack_sig16"] else "(uint)sig_pat[e2]"
        if bm_u64_single:
            return (
                f"                ulong bmask = 1UL << ({sl_expr} & 63u);\n"
                f"                for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
                f"                    {acc('BM', pat_expr, bm_cols)} |= bmask;\n"
                "                }\n"
            )
        if W32 == 1:
            return (
                f"                uint bmask = 1u << ({sl_expr} & 31u);\n"
                f"                for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
                f"                    {acc('BM', pat_expr, bm_cols)} |= bmask;\n"
                "                }\n"
            )
        if bm_word_major:
            return (
                f"                uint bbase = ({sl_expr} >> 5u) * {P}u;\n"
                f"                uint bmask = 1u << ({sl_expr} & 31u);\n"
                f"                for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
                f"                    {acc('BM', f'bbase + {pat_expr}', bm_cols)} |= bmask;\n"
                "                }\n"
            )
        return (
            f"                uint bw = {sl_expr} >> 5u;\n"
            f"                uint bmask = 1u << ({sl_expr} & 31u);\n"
            f"                for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
            f"                    {acc('BM', f'{pat_expr} * {W32}u + bw', bm_cols)} |= bmask;\n"
            "                }\n"
        )

    def bm_clr(sp_expr: str, sl_expr: str) -> str:
        if not use_bm:
            return ""
        pat_expr = "(uint)(sig_pm[e2] & 0xFFu)" if meta["pack_sig16"] else "(uint)sig_pat[e2]"
        if bm_u64_single:
            return (
                f"                ulong bmask = ~(1UL << ({sl_expr} & 63u));\n"
                f"                for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
                f"                    {acc('BM', pat_expr, bm_cols)} &= bmask;\n"
                "                }\n"
            )
        if W32 == 1:
            return (
                f"                uint bmask = ~(1u << ({sl_expr} & 31u));\n"
                f"                for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
                f"                    {acc('BM', pat_expr, bm_cols)} &= bmask;\n"
                "                }\n"
            )
        if bm_word_major:
            return (
                f"                uint bbase = ({sl_expr} >> 5u) * {P}u;\n"
                f"                uint bmask = ~(1u << ({sl_expr} & 31u));\n"
                f"                for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
                f"                    {acc('BM', f'bbase + {pat_expr}', bm_cols)} &= bmask;\n"
                "                }\n"
            )
        return (
            f"                uint bw = {sl_expr} >> 5u;\n"
            f"                uint bmask = ~(1u << ({sl_expr} & 31u));\n"
            f"                for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
            f"                    {acc('BM', f'{pat_expr} * {W32}u + bw', bm_cols)} &= bmask;\n"
            "                }\n"
        )

    def bm_move(sp_expr: str, src_expr: str, dst_expr: str) -> str:
        if not use_bm:
            return ""
        pat_expr = "(uint)(sig_pm[e2] & 0xFFu)" if meta["pack_sig16"] else "(uint)sig_pat[e2]"
        if bm_u64_single:
            return (
                f"                    ulong bm_m0 = ~(1UL << ({src_expr} & 63u));\n"
                f"                    ulong bm_m1 = 1UL << ({dst_expr} & 63u);\n"
                f"                    for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
                f"                        uint pat = {pat_expr};\n"
                f"                        {acc('BM', 'pat', bm_cols)} = ({acc('BM', 'pat', bm_cols)} & bm_m0) | bm_m1;\n"
                "                    }\n"
            )
        if W32 == 1:
            return (
                f"                    uint bm_m0 = ~(1u << ({src_expr} & 31u));\n"
                f"                    uint bm_m1 = 1u << ({dst_expr} & 31u);\n"
                f"                    for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
                f"                        uint pat = {pat_expr};\n"
                f"                        {acc('BM', 'pat', bm_cols)} = ({acc('BM', 'pat', bm_cols)} & bm_m0) | bm_m1;\n"
                "                    }\n"
            )
        if bm_word_major:
            return (
                f"                    uint bm_w0 = {src_expr} >> 5u, bm_w1 = {dst_expr} >> 5u;\n"
                f"                    uint bm_m0 = ~(1u << ({src_expr} & 31u));\n"
                f"                    uint bm_m1 = 1u << ({dst_expr} & 31u);\n"
                "                    if (bm_w0 == bm_w1) {\n"
                f"                        uint bbase = bm_w0 * {P}u;\n"
                f"                        for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
                f"                            uint idx = bbase + {pat_expr};\n"
                f"                            {acc('BM', 'idx', bm_cols)} = ({acc('BM', 'idx', bm_cols)} & bm_m0) | bm_m1;\n"
                "                        }\n"
                "                    } else {\n"
                f"                        uint bb0 = bm_w0 * {P}u, bb1 = bm_w1 * {P}u;\n"
                f"                        for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
                f"                            uint pat = {pat_expr};\n"
                f"                            {acc('BM', 'bb0 + pat', bm_cols)} &= bm_m0;\n"
                f"                            {acc('BM', 'bb1 + pat', bm_cols)} |= bm_m1;\n"
                "                        }\n"
                "                    }\n"
            )
        return (
            f"                    uint bm_w0 = {src_expr} >> 5u, bm_w1 = {dst_expr} >> 5u;\n"
            f"                    uint bm_m0 = ~(1u << ({src_expr} & 31u));\n"
            f"                    uint bm_m1 = 1u << ({dst_expr} & 31u);\n"
            "                    if (bm_w0 == bm_w1) {\n"
            f"                        for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
            f"                            uint idx = {pat_expr} * {W32}u + bm_w0;\n"
            f"                            {acc('BM', 'idx', bm_cols)} = ({acc('BM', 'idx', bm_cols)} & bm_m0) | bm_m1;\n"
            "                        }\n"
            "                    } else {\n"
            f"                        for (int e2 = sig_ptr[{sp_expr}], e2h = sig_ptr[{sp_expr} + 1]; e2 < e2h; ++e2) {{\n"
            f"                            uint bbase = {pat_expr} * {W32}u;\n"
            f"                            {acc('BM', 'bbase + bm_w0', bm_cols)} &= bm_m0;\n"
            f"                            {acc('BM', 'bbase + bm_w1', bm_cols)} |= bm_m1;\n"
            "                        }\n"
            "                    }\n"
        )

    # Species picker generator (native 32-bit ctz on AGX)
    def pick_code(var: str, pat_expr: str) -> str:
        if species == "scan":
            return (
                "            s += 0x9E3779B97F4A7C15UL;\n"
                f"            ulong w_{var} = mulhi(splitmix64(s), (ulong){m_acc(pat_expr)});\n"
                f"            {tbl_as} {mm_t}* mm_{var} = mm_T + (uint)({pat_expr}) * {ns}u;\n"
                f"            uint {var}_u = 0u;\n"
                f"            while ({var}_u < n) {{\n"
                f"                uint mv = (uint)mm_{var}[(uint){acc('SID', f'{var}_u', C)}];\n"
                "                if (mv != 0u) {\n"
                f"                    ulong v = (ulong){acc('XC', f'{var}_u', C)} * (ulong)mv;\n"
                f"                    if (w_{var} < v) break;\n"
                f"                    w_{var} -= v;\n"
                "                }\n"
                f"                {var}_u += 1u;\n"
                "            }\n"
                f"            if ({var}_u >= n) {{ bad = 1; break; }}\n"
                f"            {var} = (int){var}_u;\n"
            )
        if bm_u64_single:
            return (
                "            s += 0x9E3779B97F4A7C15UL;\n"
                f"            ulong w_{var} = mulhi(splitmix64(s), (ulong){m_acc(pat_expr)});\n"
                f"            {tbl_as} {mm_t}* mm_{var} = mm_T + (uint)({pat_expr}) * {ns}u;\n"
                f"            {var} = -1;\n"
                f"            uint2 bm2_{var} = as_type<uint2>({acc('BM', pat_expr, bm_cols)});\n"
                f"            uint bits_{var} = bm2_{var}.x;\n"
                f"            while (bits_{var} != 0u) {{\n"
                f"                uint sl0 = (uint)ctz(bits_{var});\n"
                f"                ulong v = (ulong){acc('XC', 'sl0', C)} * (ulong)mm_{var}[(uint){acc('SID', 'sl0', C)}];\n"
                f"                if (w_{var} < v) {{ {var} = (int)sl0; break; }}\n"
                f"                w_{var} -= v;\n"
                f"                bits_{var} &= bits_{var} - 1u;\n"
                "            }\n"
                f"            if ({var} < 0) {{\n"
                f"                bits_{var} = bm2_{var}.y;\n"
                f"                while (bits_{var} != 0u) {{\n"
                f"                    uint sl0 = 32u + (uint)ctz(bits_{var});\n"
                f"                    ulong v = (ulong){acc('XC', 'sl0', C)} * (ulong)mm_{var}[(uint){acc('SID', 'sl0', C)}];\n"
                f"                    if (w_{var} < v) {{ {var} = (int)sl0; break; }}\n"
                f"                    w_{var} -= v;\n"
                f"                    bits_{var} &= bits_{var} - 1u;\n"
                "                }\n"
                "            }\n"
                f"            if ({var} < 0) {{ bad = 1; break; }}\n"
            )
        if W32 == 1:
            return (
                "            s += 0x9E3779B97F4A7C15UL;\n"
                f"            ulong w_{var} = mulhi(splitmix64(s), (ulong){m_acc(pat_expr)});\n"
                f"            {tbl_as} {mm_t}* mm_{var} = mm_T + (uint)({pat_expr}) * {ns}u;\n"
                f"            {var} = -1;\n"
                f"            uint bits_{var} = {acc('BM', pat_expr, bm_cols)};\n"
                f"            while (bits_{var} != 0u) {{\n"
                f"                uint sl0 = (uint)ctz(bits_{var});\n"
                f"                ulong v = (ulong){acc('XC', 'sl0', C)} * (ulong)mm_{var}[(uint){acc('SID', 'sl0', C)}];\n"
                f"                if (w_{var} < v) {{ {var} = (int)sl0; break; }}\n"
                f"                w_{var} -= v;\n"
                f"                bits_{var} &= bits_{var} - 1u;\n"
                "            }\n"
                f"            if ({var} < 0) {{ bad = 1; break; }}\n"
            )
        if bm_word_major:
            return (
                "            s += 0x9E3779B97F4A7C15UL;\n"
                f"            ulong w_{var} = mulhi(splitmix64(s), (ulong){m_acc(pat_expr)});\n"
                f"            {tbl_as} {mm_t}* mm_{var} = mm_T + (uint)({pat_expr}) * {ns}u;\n"
                f"            {var} = -1;\n"
                f"            uint bmidx_{var} = (uint)({pat_expr});\n"
                f"            for (uint wd = 0u; wd < {W32}u && {var} < 0; ++wd, bmidx_{var} += {P}u) {{\n"
                f"                uint bits = {acc('BM', f'bmidx_{var}', bm_cols)};\n"
                "                while (bits != 0u) {\n"
                "                    uint sl0 = (wd << 5u) + (uint)ctz(bits);\n"
                f"                    ulong v = (ulong){acc('XC', 'sl0', C)} * (ulong)mm_{var}[(uint){acc('SID', 'sl0', C)}];\n"
                f"                    if (w_{var} < v) {{ {var} = (int)sl0; break; }}\n"
                f"                    w_{var} -= v;\n"
                "                    bits &= bits - 1u;\n"
                "                }\n"
                "            }\n"
                f"            if ({var} < 0) {{ bad = 1; break; }}\n"
            )
        return (
            "            s += 0x9E3779B97F4A7C15UL;\n"
            f"            ulong w_{var} = mulhi(splitmix64(s), (ulong){m_acc(pat_expr)});\n"
            f"            {tbl_as} {mm_t}* mm_{var} = mm_T + (uint)({pat_expr}) * {ns}u;\n"
            f"            {var} = -1;\n"
            f"            uint bmb_{var} = (uint)({pat_expr}) * {W32}u;\n"
            f"            for (uint wd = 0u; wd < {W32}u && {var} < 0; ++wd) {{\n"
            f"                uint bits = {acc('BM', f'bmb_{var} + wd', bm_cols)};\n"
            "                while (bits != 0u) {\n"
            "                    uint sl0 = (wd << 5u) + (uint)ctz(bits);\n"
            f"                    ulong v = (ulong){acc('XC', 'sl0', C)} * (ulong)mm_{var}[(uint){acc('SID', 'sl0', C)}];\n"
            f"                    if (w_{var} < v) {{ {var} = (int)sl0; break; }}\n"
            f"                    w_{var} -= v;\n"
            "                    bits &= bits - 1u;\n"
            "                }\n"
            "            }\n"
            f"            if ({var} < 0) {{ bad = 1; break; }}\n"
        )

    # Rate evaluation + rule selection + incremental update
    def bs_add(bq_expr: str, delta_expr: str, indent: str) -> str:
        if nb == 1:
            return f"{indent}bs0 += ({delta_expr});\n"
        L = [f"{indent}uint bq = {bq_expr}; ulong bd = {delta_expr};"]
        for b in range(nb):
            L.append(f"{indent}bs{b} += (bq == {b}u) ? bd : 0UL;")
        return "\n".join(L) + "\n"

    def incr_compute_an(rq_expr: str, indent: str) -> str:
        sub_d = f" if (ri.diag_idx != 255u) a -= {d_read('(uint)ri.diag_idx')};" if has_diag else ""
        rate_expr = (
            "(a * ri.K)" if no_shift else
            "((ri.shift == 0u) ? (a * ri.K) : krate_shift(a, ri.K, ri.shift))"
        )
        return (
            f"{indent}RuleInfo ri = RULES[{rq_expr}];\n"
            f"{indent}ulong a = (ulong){m_acc('(uint)ri.p1')};\n"
            f"{indent}if (ri.p2 >= 0) {{\n"
            f"{indent}    ulong m2 = (ulong){m_acc('(uint)ri.p2')};\n"
            f"{indent}    ovf |= 2 * (int)(mulhi(a, m2) != 0UL);\n"   # m1 m2 >= 2^64: flag "count" (sweep 1 Dec F6)
            f"{indent}    a = a * m2;{sub_d}\n"
            f"{indent}    if (ri.half_flag != 0u) a >>= 1UL;\n"
            f"{indent}}}\n"
            f"{indent}if (a > ri.L_lim) {{ ovf |= 1; a = 0UL; }}\n"
            f"{indent}ulong an = {rate_expr};\n"
        )

    if rules_mode == "incr":
        if use_rx_pack:
            dr_w_expr = "n_si + ((n_dm + 1u) >> 1u)" + (" + ((n_dd + 1u) >> 1u)" if has_diag else "")
            dr_loop_hdr = (
                f"        {tbl_as} uchar* rx_dr = ({tbl_as} uchar*)(rx_si + ({dr_w_expr}));\n"
                "        for (uint e2 = 0u; e2 < n_dr; ++e2) {\n"
                "            uint rq = (uint)rx_dr[e2];\n"
            )
        else:
            dr_loop_hdr = (
                "        for (int e2 = dr_ptr[j], e2h = dr_ptr[j + 1]; e2 < e2h; ++e2) {\n"
                "            uint rq = (uint)dr_rule[e2];\n"
            )
        if reg_bs:
            bs_decls = "    " + " ".join(f"ulong bs{b} = 0UL;" for b in range(nb)) + "\n"
            rates_init = (
                "    int ovf = 0;\n" + bs_decls
                + f"    for (uint rq = 0u; rq < {R}u; ++rq) {{\n"
                + incr_compute_an("rq", "        ")
                + f"        {acc('CUM', 'rq', ncum)} = an;\n"
                + bs_add(f"rq >> {incr_b_sh}u", "an", "        ")
                + "    }\n"
            )
            tot_lines = ["        ulong tot = bs0;"]
            for b in range(1, nb):
                tot_lines.append(f"        {{ ulong c = tot + bs{b}; ovf |= (int)(c < tot); tot = c; }}")
            rates_loop = "\n".join(tot_lines) + "\n"
            sel_lines = ["        uint b = 0u;"]
            for q in range(nb - 1):
                sel_lines.append(f"        if (b == {q}u && rr >= bs{q}) {{ rr -= bs{q}; b = {q + 1}u; }}")
            sel_lines += [
                f"        uint r = b << {incr_b_sh}u;",
                f"        uint rl = min(r + {incr_b - 1}u, {R - 1}u);",
                "        while (r < rl) {",
                f"            ulong v = {acc('CUM', 'r', ncum)};",
                "            if (rr < v) break;",
                "            rr -= v; r += 1u;",
                "        }",
            ]
            rule_select = "\n".join(sel_lines) + "\n"
            incr_update = (
                dr_loop_hdr
                + incr_compute_an("rq", "            ")
                + f"            ulong ao = {acc('CUM', 'rq', ncum)};\n"
                + "            if (an != ao) {\n"
                + f"                {acc('CUM', 'rq', ncum)} = an;\n"
                + bs_add(f"rq >> {incr_b_sh}u", "an - ao", "                ")
                + "            }\n"
                + "        }\n"
            )
        else:
            rates_init = (
                "    int ovf = 0;\n"
                f"    for (uint b = 0u; b < {nb}u; ++b) {acc('CUM', f'{R}u + b', ncum)} = 0UL;\n"
                f"    for (uint rq = 0u; rq < {R}u; ++rq) {{\n"
                + incr_compute_an("rq", "        ")
                + f"        {acc('CUM', 'rq', ncum)} = an;\n"
                + f"        {acc('CUM', f'{R}u + (rq >> {incr_b_sh}u)', ncum)} += an;\n"
                + "    }\n"
            )
            rates_loop = (
                "        ulong tot = 0UL;\n"
                f"        for (uint b = 0u; b < {nb}u; ++b) {{\n"
                f"            ulong c = tot + {acc('CUM', f'{R}u + b', ncum)};\n"
                "            ovf |= (int)(c < tot); tot = c;\n"
                "        }\n"
            )
            rule_select = (
                "        uint b = 0u;\n"
                f"        while (b < {nb - 1}u) {{\n"
                f"            ulong v = {acc('CUM', f'{R}u + b', ncum)};\n"
                "            if (rr < v) break;\n"
                "            rr -= v; b += 1u;\n"
                "        }\n"
                f"        uint r = b << {incr_b_sh}u;\n"
                f"        uint rl = min(r + {incr_b - 1}u, {R - 1}u);\n"
                "        while (r < rl) {\n"
                f"            ulong v = {acc('CUM', 'r', ncum)};\n"
                "            if (rr < v) break;\n"
                "            rr -= v; r += 1u;\n"
                "        }\n"
            )
            incr_update = (
                dr_loop_hdr
                + incr_compute_an("rq", "            ")
                + f"            ulong ao = {acc('CUM', 'rq', ncum)};\n"
                + "            if (an != ao) {\n"
                + f"                {acc('CUM', 'rq', ncum)} = an;\n"
                + f"                uint bq = {R}u + (rq >> {incr_b_sh}u);\n"
                + f"                {acc('CUM', 'bq', ncum)} = {acc('CUM', 'bq', ncum)} - ao + an;\n"
                + "            }\n"
                + "        }\n"
            )
    else:
        rates_init = ""
        rl = ["        int ovf = 0;"]
        used_pats = sorted({int(rm.p1[r]) for r in range(R)} | {int(rm.p2[r]) for r in range(R) if int(rm.p2[r]) >= 0})
        for p_idx in used_pats:
            rl.append(f"        ulong m_{p_idx} = (ulong){m_acc(str(p_idx))};")
        for r in range(R):
            p1r, p2r = int(rm.p1[r]), int(rm.p2[r])
            Kr = int(rm.K[r]) & 0xFFFFFFFFFFFFFFFF
            Lr = int(rm.L[r]) & 0xFFFFFFFFFFFFFFFF
            sh = int(rm.shift[r])
            if p2r < 0:
                a_expr = f"m_{p1r}"
            else:
                d_sub = f" - {d_read(f'{diag_map[r]}u')}" if r in diag_map else ""
                a_expr = f"m_{p1r} * m_{p2r}{d_sub}"
                rl.append(f"        ovf |= 2 * (int)(mulhi(m_{p1r}, m_{p2r}) != 0UL);")   # sweep 1 Dec F6: flag "count"
                if rm.half[r]:
                    a_expr = f"(({a_expr}) >> 1UL)"
            rl.append(f"        ulong a{r} = {a_expr};")
            rt = f"(a{r} * 0x{Kr:016X}UL)" if sh == 0 else f"krate_shift(a{r}, 0x{Kr:016X}UL, {sh}u)"
            if r == 0:
                rl.append(f"        ulong c0 = {rt};")
                rl.append(f"        ovf |= (int)(a0 > 0x{Lr:016X}UL);")
            else:
                rl.append(f"        ulong c{r} = c{r - 1} + {rt};")
                rl.append(f"        ovf |= (int)(a{r} > 0x{Lr:016X}UL) | (int)(c{r} < c{r - 1});")
        rl.append(f"        ulong tot = c{R - 1};")
        rates_loop = "\n".join(rl) + "\n"
        sel_terms = [f"(uint)(rr >= c{q})" for q in range(R - 1)]
        if sel_terms:
            sel_lines = ["        uint r = 0u;"]
            for idx in range(0, len(sel_terms), 8):
                sel_lines.append("        r += " + " + ".join(sel_terms[idx:idx + 8]) + ";")
            rule_select = "\n".join(sel_lines) + "\n"
        else:
            rule_select = "        uint r = 0u;\n"
        incr_update = ""

    # Species update loop (state == "lean", update == "net")
    if use_rx_pack:
        rx_unpack_hdr = (
            f"        {tbl_as} uint* rx_p = rx_data + rx_off;\n"
            "        uint rx_hdr = rx_p[0];\n"
            "        uint n_si = rx_hdr & 0xFFu;\n"
            "        uint n_dm = (rx_hdr >> 8u) & 0xFFu;\n"
            + ("        uint n_dd = (rx_hdr >> 16u) & 0xFFu;\n" if has_diag else "")
            + ("        uint n_dr = rx_hdr >> 24u;\n" if rules_mode == "incr" else "")
            + f"        {tbl_as} uint* rx_si = rx_p + 2u;\n"
        )
        sp_loop_hdr = "        for (uint p = 0u; p < n_si; ++p) {"
        si_sv_load = (
            "            uint svp = rx_si[p];\n"
            "            int c = (int)(svp & 0xFFFFu);\n"
            "            int dv = (int)((int)svp >> 16);\n"
        )
        dm_loop = (
            f"        {tbl_as} ushort* rx_dm = ({tbl_as} ushort*)(rx_si + n_si);\n"
            "        for (uint e2 = 0u; e2 < n_dm; ++e2) {\n"
            "            uint pv = (uint)rx_dm[e2];\n"
            f"            {m_acc('pv & 0xFFu')} += (long)(int)(char)(pv >> 8u);\n"
            "        }\n"
        )
        dd_loop = (
            f"        {tbl_as} ushort* rx_dd = ({tbl_as} ushort*)(rx_si + n_si + ((n_dm + 1u) >> 1u));\n"
            "        for (uint e2 = 0u; e2 < n_dd; ++e2) {\n"
            "            uint rv = (uint)rx_dd[e2];\n"
            "            uint didx = rv & 0xFFu;\n"
            "            long ddv = (long)(int)(char)(rv >> 8u);\n"
            + d_add_stmt("didx", "ddv", "            ")
            + "        }\n"
        ) if has_diag else ""
        cnt_idx_expr = "(ulong)rx_p[1]"
    else:
        rx_unpack_hdr = ""
        sp_loop_hdr = "        for (int p = sp[j], ph = sp[j + 1]; p < ph; ++p) {"
        si_sv_load = (
            "            uint svp = sisv[p];\n"
            "            int c = (int)(svp & 0xFFFFu);\n"
            "            int dv = (int)((int)svp >> 16);\n"
            if meta["pack_sisv"] else
            "            int c = si[p];\n"
            "            int dv = sv[p];\n"
        )
        dm_loop = (
            "        for (int e2 = dm_ptr[j], e2h = dm_ptr[j + 1]; e2 < e2h; ++e2) {\n"
            "            uint pv = (uint)dm_pv[e2];\n"
            f"            {m_acc('pv & 0xFFu')} += (long)(int)(char)(pv >> 8u);\n"
            "        }\n"
            if meta["pack_dm16"] else
            "        for (int e2 = dm_ptr[j], e2h = dm_ptr[j + 1]; e2 < e2h; ++e2) {\n"
            f"            {m_acc('(uint)dm_pat[e2]')} += (long)dm_val[e2];\n"
            "        }\n"
        )
        dd_loop = ""
        if has_diag:
            if meta["pack_dd16"]:
                dd_loop = (
                    "        for (int e2 = dd_ptr[j], e2h = dd_ptr[j + 1]; e2 < e2h; ++e2) {\n"
                    "            uint rv = (uint)dd_rv[e2];\n"
                    "            uint didx = rv & 0xFFu;\n"
                    "            long ddv = (long)(int)(char)(rv >> 8u);\n"
                    + d_add_stmt("didx", "ddv", "            ")
                    + "        }\n"
                )
            else:
                dd_loop = (
                    "        for (int e2 = dd_ptr[j], e2h = dd_ptr[j + 1]; e2 < e2h; ++e2) {\n"
                    "            uint didx = (uint)dd_rule[e2];\n"
                    "            long ddv = (long)dd_val[e2];\n"
                    + d_add_stmt("didx", "ddv", "            ")
                    + "        }\n"
                )
        cnt_idx_expr = "(ulong)(uint)j"

    if use_bypass:
        slot_lookup = (
            "            int sl = -1;\n"
            "            uint ih = 0u;\n"
            "            bool have_ih = false;\n"
            f"            if (c == sa_orig && (uint)a_sl < n && (int){acc('SID', '(uint)a_sl', C)} == c) {{\n"
            "                sl = a_sl;\n"
            f"            }} else if (c == sb_orig && (uint)b_sl < n && (int){acc('SID', '(uint)b_sl', C)} == c) {{\n"
            "                sl = b_sl;\n"
            "            } else {\n"
            f"                ih = ((uint)c * 0x9E3779B1u) >> {ishift32}u;\n"
            "                have_ih = true;\n"
            "                while (true) {\n"
            f"                    uint hv = (uint){acc('SLOT', 'ih', hc)};\n"
            "                    if (hv == 0u) break;\n"
            f"                    if ((int){acc('SID', 'hv - 1u', C)} == c) {{ sl = (int)(hv - 1u); break; }}\n"
            f"                    ih = (ih + 1u) & {imask}u;\n"
            "                }\n"
            "            }\n"
        )
        resolve_ih = (
            "                    if (!have_ih) {\n"
            f"                        ih = ((uint)c * 0x9E3779B1u) >> {ishift32}u;\n"
            f"                        while ((uint){acc('SLOT', 'ih', hc)} != (uint)sl + 1u) ih = (ih + 1u) & {imask}u;\n"
            "                    }\n"
        )
    else:
        slot_lookup = (
            f"            uint ih = ((uint)c * 0x9E3779B1u) >> {ishift32}u;\n"
            "            int sl = -1;\n"
            "            while (true) {\n"
            f"                uint hv = (uint){acc('SLOT', 'ih', hc)};\n"
            "                if (hv == 0u) break;\n"
            f"                if ((int){acc('SID', 'hv - 1u', C)} == c) {{ sl = (int)(hv - 1u); break; }}\n"
            f"                ih = (ih + 1u) & {imask}u;\n"
            "            }\n"
        )
        resolve_ih = ""

    walk_unused = "" if use_aosoa else "    (void)D; (void)CUM; (void)BM;\n"

    rx_var_decl = "uint rx_off;" if use_rx_pack else "int j;"
    rx_var_name = "rx_off" if use_rx_pack else "j"
    rx_cast = "(uint)" if use_rx_pack else "(int)"

    if use_h32:
        hash32_fn = (
            "static inline uint _hash32(uint x) {\n"
            "    x ^= x >> 16u;\n"
            "    x *= 0x45D9F3Bu;\n"
            "    x ^= x >> 16u;\n"
            "    x *= 0x45D9F3Bu;\n"
            "    return x ^ (x >> 16u);\n"
            "}\n"
        )
        sb_none_val = f"{ns}u"
        if has_multi_h:
            rx_decode = (
                f"        {rx_var_decl}\n"
                "        if ((int)he.y >= 0) {\n"
                f"            {rx_var_name} = {rx_cast}he.y;\n"
                "        } else {\n"
                "            uint htot = he.y & 0xFFFu;\n"
                "            int e = (int)((he.y >> 12u) & 0x7FFFFu);\n"
                "            s += 0x9E3779B97F4A7C15UL;\n"
                "            uint w = (uint)mulhi(splitmix64(s), (ulong)htot);\n"
                "            uint2 ecr = e_cr[e];\n"
                "            while (w >= ecr.x) { e += 1; ecr = e_cr[e]; }\n"
                f"            {rx_var_name} = {rx_cast}ecr.y;\n"
                "        }\n"
            )
        else:
            rx_decode = f"        {rx_var_decl[:-1]} = {rx_cast}he.y;\n"
        h_lookup_code = (
            f"        uint key32 = ((uint)r << {2 * sp_bits}u) | (sa << {sp_bits}u) | sb;\n"
            f"        uint h = _hash32(key32) & {hmask}u;\n"
            "        uint2 he;\n"
            "        while (true) {\n"
            "            he = H32[h];\n"
            "            if (he.x == key32 || he.x == 0xFFFFFFFFu) break;\n"
            f"            h = (h + 1u) & {hmask}u;\n"
            "        }\n"
            "        if (he.x != key32) {\n"
            "            ev = -8796093022208L;\n"
            "            break;\n"
            "        }\n"
            + rx_decode
            + rx_unpack_hdr
        )
    else:
        hash32_fn = ""
        sb_none_val = f"{rk.NONE}u"
        if has_multi_h:
            rx_decode = (
                f"        {rx_var_decl}\n"
                "        if (he.tot == 1u) {\n"
                f"            {rx_var_name} = {rx_cast}he.e0_or_rx;\n"
                "        } else {\n"
                "            s += 0x9E3779B97F4A7C15UL;\n"
                "            uint w = (uint)mulhi(splitmix64(s), (ulong)he.tot);\n"
                "            int e = he.e0_or_rx;\n"
                "            uint2 ecr = e_cr[e];\n"
                "            while (w >= ecr.x) { e += 1; ecr = e_cr[e]; }\n"
                f"            {rx_var_name} = {rx_cast}ecr.y;\n"
                "        }\n"
            )
        else:
            rx_decode = f"        {rx_var_decl[:-1]} = {rx_cast}he.e0_or_rx;\n"
        h_lookup_code = (
            f"        ulong key = ((ulong)r << {rk.KEY_RULE}UL) | ((ulong)sa << {rk.KEY_SP}UL) | (ulong)sb;\n"
            f"        uint h = (uint)(splitmix64(key) & {hmask}UL);\n"
            "        HashEntry he;\n"
            "        while (true) {\n"
            "            he = H[h];\n"
            "            if (he.key == key || he.key == 0xFFFFFFFFFFFFFFFFUL) break;\n"
            f"            h = (h + 1u) & {hmask}u;\n"
            "        }\n"
            "        if (he.key != key) {\n"
            "            ev = -8796093022208L;\n"
            "            break;\n"
            "        }\n"
            + rx_decode
            + rx_unpack_hdr
        )

    msl = f"""#include <metal_stdlib>
using namespace metal;

constant long _fc_do_count [[function_constant(0)]];

struct RuleInfo {{
    ulong K;
    ulong L_lim;
    short p1;
    short p2;
    uchar half_flag;
    uchar shift;
    uchar diag_idx;
    uchar _pad;
}};

struct HashEntry {{
    ulong key;
    int e0_or_rx;
    uint tot;
}};

struct RkScalars {{
    long nwalkers;
    long tauticks;
    float clkscale_eff;
    uint _pad0;
}};

{rules_const_def}
constant int _NLOG_C32[64] = {{{c32}}};
constant int _NLOG_N32[64] = {{{n32}}};

{hash32_fn}static inline ulong splitmix64(ulong z) {{
    z = (z ^ (z >> 30UL)) * 0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27UL)) * 0x94D049BB133111EBUL;
    return z ^ (z >> 31UL);
}}

static inline float _u35_to_f32(ulong x) {{
    uint2 v = as_type<uint2>(x);
    uint shifted = (v.y << 29) | (v.x >> 3) | ((v.x & 7u) != 0u ? 1u : 0u);
    return (v.y == 0u) ? (float)v.x : ((float)shifted * 8.0f);
}}

static inline float _nlog_rawE(ulong k) {{
    uint x = ((uint)k << 1) | 1u;
    uint e = 31u - metal::clz(x);
    uint m = x << (30u - e);
    uint j = (m >> 24) & 63u;
    int mp = (int)(((ulong)m * (ulong)(uint)_NLOG_C32[j] + 536870912UL) >> 30);
    int t = mp - 1073741824;
    int q = {a3} + ((2 - t) >> 2);
    q = (-536870912) + (int)(((long)t * (long)q + 536870912L) >> 30);
    q = 1073741824 + (int)(((long)t * (long)q + 536870912L) >> 30);
    int lnm = (int)(((long)t * (long)q + 536870912L) >> 30) + _NLOG_N32[j];
    long E = (((long)(25u - e) * {ln2}L + 512L) >> 10) - (long)lnm;
    if (E < 1L) E = 1L;
    return _u35_to_f32((ulong)E);
}}

static inline float _u64_to_f32_lt62(ulong x) {{
    uint2 v = as_type<uint2>(x);
    if (v.y == 0u) return (float)v.x;
    uint lz = metal::clz(v.y);
    uint sh = 32u - lz;
    uint hi32 = (v.y << lz) | (v.x >> sh);
    uint sticky = ((v.x << lz) != 0u) ? 1u : 0u;
    float f = (float)(hi32 | sticky);
    return as_type<float>(as_type<uint>(f) + (sh << 23));
}}

static inline long _f32_clock_ticks(float _clkt) {{
    float f = ((_clkt < 4611686018427387904.0f) ? _clkt : 4611686018427387904.0f) + 0.5f;
    uint bits = as_type<uint>(f);
    int sh = (int)(bits >> 23) - 150;
    uint mant = (bits & 0x7FFFFFu) | 0x800000u;
    if (sh >= 0) return (long)((ulong)mant << (uint)sh);
    return (long)((sh > -24) ? (mant >> (uint)(-sh)) : 0u);
}}

static inline ulong krate_shift(ulong a, ulong k, uint sh) {{
    if (a == 0UL) return 0UL;
    ulong lo = a * k;
    ulong hi = mulhi(a, k);
    ulong h = 1UL << (sh - 1u);
    ulong lo2 = lo + h;
    hi += (ulong)(lo2 < lo);
    ulong out = (hi << (64u - sh)) | (lo2 >> sh);
    out |= (ulong)(out == 0UL);
    return out;
}}

kernel void k_init(
{init_io_params})
{{
    uint nw = (uint)scl.nwalkers;
    if (gid >= nw) return;
{unused_voids}{slab_ptr_line}{tbl_ptrs(for_init=True)}
{init_copy_slots}    for (uint c = 0u; c < {hc}u; ++c) {acc('SLOT', 'c', hc)} = 0;
    for (uint p = 0u; p < {P}u; ++p) {acc('M', 'p', P)} = 0L;
{init_diag_zero}{init_bm_zero}    uint n = (uint)N[gid];
    for (uint s = 0u; s < n; ++s) {{
{init_load_c}        uint ih = (c * 0x9E3779B1u) >> {ishift32}u;
        while ({acc('SLOT', 'ih', hc)} != 0) ih = (ih + 1u) & {imask}u;
        {acc('SLOT', 'ih', hc)} = ({slot_t})(s + 1u);
{init_load_x}        for (int e = sig_ptr[c], e1 = sig_ptr[c + 1]; e < e1; ++e) {{
{init_sig_body}            {acc('M', 'pat', P)} += x * sm;
{init_bm_line}        }}
{init_diag_loop}    }}
}}

kernel void k_walk(
{walk_io_params})
{{
{tgm_decl}    uint nw = (uint)scl.nwalkers;
    if (gid >= nw) return;
    if (EV[gid] < 0L) return;
{walk_unused}{slab_ptr_line}{tbl_ptrs(for_init=False)}
    ulong s = S[gid];
    uint n = (uint)N[gid];
{walk_n_hi_decl}    long tauticks = scl.tauticks;
    float clkscale_eff = scl.clkscale_eff;
    long t = 0L;
    long ev = 0L;
    ulong mx = 0UL;
{tgm_load}{d_load}{rates_init}    while (true) {{
{rates_loop}        if (ovf >= 2) {{
            ev = -17592186044416L;
            break;
        }}
        if (ovf != 0 || tot >= 0x4000000000000000UL) {{
            ev = -1099511627776L;
            break;
        }}
        if (tot == 0UL) break;
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z1 = splitmix64(s);
        float _clkt = (_nlog_rawE(z1 >> 40UL) / _u64_to_f32_lt62(tot)) * clkscale_eff;
        t += _f32_clock_ticks(_clkt);
        if (t > tauticks) break;

        s += 0x9E3779B97F4A7C15UL;
        ulong rr = mulhi(splitmix64(s), tot);
{rule_select}        RuleInfo r_sel = RULES[r];
        int p1 = (int)r_sel.p1;
        int p2 = (int)r_sel.p2;

        int a_sl = -1, b_sl = -1, bad = 0;
        while (true) {{
{pick_code('a_sl', '(uint)p1')}            if (p2 < 0) break;
{pick_code('b_sl', '(uint)p2')}            if (a_sl != b_sl) break;
            s += 0x9E3779B97F4A7C15UL;
            if (mulhi(splitmix64(s), (ulong){acc('XC', '(uint)a_sl', C)}) != 0UL) break;
        }}
        if (bad != 0) {{
            ev = -2199023255552L;
            break;
        }}

        int sa_orig = (int){acc('SID', '(uint)a_sl', C)};
        int sb_orig = -1;
        uint sa = (uint)sa_orig;
        uint sb = {sb_none_val};
        if (p2 >= 0) {{
            sb_orig = (int){acc('SID', '(uint)b_sl', C)};
            sb = (uint)sb_orig;
            if (sb < sa) {{ uint tmp = sa; sa = sb; sb = tmp; }}
        }}
        (void)sa_orig; (void)sb_orig;
{h_lookup_code}
        int full = 0;
{sp_loop_hdr}
{si_sv_load}{slot_lookup}            if (sl < 0) {{
                if (n >= {C}u) {{ full = 1; break; }}
                {acc('SID', 'n', C)} = ({sid_int_t})c;
                {acc('XC', 'n', C)} = (uint)dv;
{bm_set('(uint)c', 'n')}                {acc('SLOT', 'ih', hc)} = ({slot_t})(n + 1u);
                n += 1u;
{walk_n_hi_upd}            }} else {{
                uint x = (uint)((int){acc('XC', '(uint)sl', C)} + dv);
                {acc('XC', '(uint)sl', C)} = x;
                if (x == 0u) {{
                    uint last = n - 1u;
{bm_clr('(uint)c', '(uint)sl')}                    if ((uint)sl != last) {{
                        int cl = (int){acc('SID', 'last', C)};
                        {acc('SID', '(uint)sl', C)} = ({sid_int_t})cl;
                        {acc('XC', '(uint)sl', C)} = {acc('XC', 'last', C)};
                        uint ih2 = ((uint)cl * 0x9E3779B1u) >> {ishift32}u;
                        while ((uint){acc('SLOT', 'ih2', hc)} != last + 1u) ih2 = (ih2 + 1u) & {imask}u;
                        {acc('SLOT', 'ih2', hc)} = ({slot_t})((uint)sl + 1u);
{bm_move('(uint)cl', 'last', '(uint)sl')}                    }}
{resolve_ih}                    uint ig = ih;
                    while (true) {{
                        ig = (ig + 1u) & {imask}u;
                        uint hv = (uint){acc('SLOT', 'ig', hc)};
                        if (hv == 0u) break;
                        uint kk = ((uint){acc('SID', 'hv - 1u', C)} * 0x9E3779B1u) >> {ishift32}u;
                        if (((ig - kk) & {imask}u) >= ((ig - ih) & {imask}u)) {{
                            {acc('SLOT', 'ih', hc)} = ({slot_t})hv;
                            ih = ig;
                        }}
                    }}
                    {acc('SLOT', 'ih', hc)} = 0;
                    n = last;
                }}
            }}
        }}
        if (full != 0) {{
            ev = -4398046511104L;
            break;
        }}
{dm_loop}{dd_loop}        if (_fc_do_count != 0L) {{
            CNT[(ulong)gid * {max(nr, 1)}UL + {cnt_idx_expr}] += 1;
        }}
{incr_update}        ev += 1L;
    }}
{tgm_store}{d_store}{walk_store_slots}    S[gid] = s;
    if (ev < 0L) EV[gid] = ev; else EV[gid] += ev;
    if (mx > MX[gid]) MX[gid] = mx;
    N[gid] = (int)n;
}}
"""
    cfg = {
        "eff_tpb": eff_tpb,
        "use_aosoa": use_aosoa,
        "tile_stride": tile_stride,
        "slot_dtype": np.uint8 if use_u8_slot else np.uint16,
        "bm_cols": bm_cols,
        "bm_dtype": bm_elem_dt,
        "n_diag": max(n_diag, 1),
        "max_cols": 0 if use_aosoa else max_cols[0],
    }
    return msl, cfg


class _MetalRkPair:
    """Specialized Metal GpuKernelPair for GpuEngineR."""

    def __init__(self, backend, msl: str, blob: bytes, cfg: dict):
        from ._metal import MetalKernel
        self.use_aosoa = bool(cfg["use_aosoa"])
        self.max_cols = int(cfg.get("max_cols", 0))
        self.tile_stride = int(cfg["tile_stride"])
        self.slot_dtype = cfg["slot_dtype"]
        self.bm_cols = int(cfg["bm_cols"])
        self.bm_dtype = cfg["bm_dtype"]
        self.n_diag = int(cfg["n_diag"])
        self._eff_tpb = int(cfg["eff_tpb"])
        self.k_init = MetalKernel(msl, "k_init", [])
        self.k_walk = MetalKernel(msl, "k_walk", [], fc=((0, 0),))
        self.tbl = backend.to_device(np.frombuffer(blob, np.uint8))
        self._pack = struct.pack
        self._launch_lock = threading.RLock()

    def _pack_scalars(self, scalars: dict) -> bytes:
        from ._py2msl import clock_scale, clock_threshold
        tau = float(scalars.get("tau", 1.0))
        cs = clock_scale(tau)
        invs = float(scalars["invs"])
        with np.errstate(over="ignore"):
            cs_eff = float(np.float32(float(cs) * (2.0 ** -30) / invs))
        return self._pack("<qqfI", int(scalars["nwalkers"]), clock_threshold(tau), cs_eff, 0)

    def _init_bufs(self, arrays: dict):
        if self.use_aosoa:
            return [arrays["SID"], arrays["XC"], arrays["SLAB"], arrays["N"], self.tbl]
        return [arrays["SID"], arrays["XC"], arrays["SLOT"], arrays["M"],
                arrays["D"], arrays["BM"], arrays["N"], self.tbl]

    def _walk_bufs(self, arrays: dict):
        if self.use_aosoa:
            return [arrays["SID"], arrays["XC"], arrays["SLAB"], arrays["N"],
                    arrays["S"], arrays["EV"], arrays["MX"], arrays["CNT"], self.tbl]
        return [arrays["SID"], arrays["XC"], arrays["SLOT"], arrays["M"],
                arrays["D"], arrays["CUM"], arrays["BM"], arrays["N"],
                arrays["S"], arrays["EV"], arrays["MX"], arrays["CNT"], self.tbl]

    def launch_init(self, blocks, tpb, arrays, scalars):
        eff_tpb = self._eff_tpb
        eff_blocks = (int(scalars["nwalkers"]) + eff_tpb - 1) // eff_tpb
        with self._launch_lock:
            sbytes = self._pack_scalars(scalars)
            bufs = self._init_bufs(arrays)
            self.k_init.dispatch_inline(eff_blocks, eff_tpb, bufs, sbytes, len(bufs))

    def launch_walk(self, blocks, tpb, arrays, scalars):
        eff_tpb = self._eff_tpb
        eff_blocks = (int(scalars["nwalkers"]) + eff_tpb - 1) // eff_tpb
        fc = ((0, 1 if int(scalars.get("do_count", 0)) != 0 else 0),)
        with self._launch_lock:
            sbytes = self._pack_scalars(scalars)
            bufs = self._walk_bufs(arrays)
            self.k_walk.dispatch_inline(eff_blocks, eff_tpb, bufs, sbytes, len(bufs), fc=fc)

    def launch_walk_chunks(self, blocks, tpb, arrays, scalars, chunks):
        from ._metal import dispatch_batch
        eff_tpb = self._eff_tpb
        eff_blocks = (int(scalars["nwalkers"]) + eff_tpb - 1) // eff_tpb
        fc = ((0, 1 if int(scalars.get("do_count", 0)) != 0 else 0),)
        with self._launch_lock:
            sbytes = self._pack_scalars(scalars)
            bufs = self._walk_bufs(arrays)
            dispatch_batch([{
                "pipe": self.k_walk.pipeline(fc=fc),
                "groups": eff_blocks,
                "tpb": eff_tpb,
                "arrays": bufs,
                "inline_bytes": sbytes,
                "inline_idx": len(bufs),
                "repeat": int(chunks),
            }], single_encoder=True)

    def launch_init_and_walk(self, blocks, tpb, init_arrays, walk_arrays, scalars, chunks=1):
        """Fuse k_init + chunks * k_walk into a single Metal command buffer."""
        from ._metal import dispatch_batch
        eff_tpb = self._eff_tpb
        eff_blocks = (int(scalars["nwalkers"]) + eff_tpb - 1) // eff_tpb
        fc = ((0, 1 if int(scalars.get("do_count", 0)) != 0 else 0),)
        with self._launch_lock:
            sbytes = self._pack_scalars(scalars)
            i_bufs = self._init_bufs(init_arrays)
            w_bufs = self._walk_bufs(walk_arrays)
            dispatch_batch([
                {
                    "pipe": self.k_init.pipeline(),
                    "groups": eff_blocks,
                    "tpb": eff_tpb,
                    "arrays": i_bufs,
                    "inline_bytes": sbytes,
                    "inline_idx": len(i_bufs),
                    "repeat": 1,
                },
                {
                    "pipe": self.k_walk.pipeline(fc=fc),
                    "groups": eff_blocks,
                    "tpb": eff_tpb,
                    "arrays": w_bufs,
                    "inline_bytes": sbytes,
                    "inline_idx": len(w_bufs),
                    "repeat": int(chunks),
                },
            ], single_encoder=True)


def build_metal_rk_pair(backend, rm, C: int, hc: int, W: int, rules_mode: str,
                        species: str, layout: str, tpb: int, prefer_aosoa: bool = False):
    from ._backend import _CACHE

    diag_rules = _diag_rules_of(rm)
    no_shift = int(rm.shift.max(initial=0)) == 0
    env_sig = tuple(os.environ.get(k, "") for k in (
        "EZG_METAL_RK_TPB", "EZG_METAL_RK_AOSOA", "EZG_METAL_RK_BYPASS",
        "EZG_METAL_RK_U8SLOT", "EZG_METAL_RK_TBL_AS", "EZG_METAL_RK_H32", "EZG_METAL_RK_TGM",
        "EZG_METAL_RK_RXPACK", "EZG_METAL_RK_BMW", "EZG_METAL_RK_INCR_B",
    ))
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{rm.R}|{rm.P}|{rm.net.ns}|{rm.net.nr}|{C}|{hc}|{W}|{rules_mode}|{species}|{layout}|{tpb}|{int(prefer_aosoa)}|".encode())
    for a in rm.static():
        h.update(np.ascontiguousarray(a).tobytes())
    for a in rm.affected_rules():
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(np.ascontiguousarray(rm.mm).tobytes())
    key = ("metal_rk_v6", rm.scale_bits, env_sig, h.hexdigest())
    pair = _CACHE.get(key)
    if pair is None:
        blob, meta = _pack_static_tables(rm, rules_mode, diag_rules)
        msl, cfg = _emit_metal_rk_msl(rm, C, hc, W, rules_mode, species, layout, tpb,
                                      diag_rules, no_shift, meta, prefer_aosoa=prefer_aosoa)
        pair = _MetalRkPair(backend, msl, blob, cfg)
        _CACHE[key] = pair
    return pair
