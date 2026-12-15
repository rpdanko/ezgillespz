"""Apple Silicon Metal specialized MSL emitter and kernel pair for GpuEngine3 (species-centred).

Produces 100.00% walker-for-walker CPU-identical trajectories while combining Apple Silicon
Metal-intrinsic optimizations:
  1. Apple AGX bit-exact arithmetic (Track 8):
     - 32-bit _nlog_rawE + _u35_to_f32 + _u64_to_f32_lt62 + _f32_clock_ticks (0 mismatches vs CPU)
     - Combined clkscale_eff = float32(clkscale * 2^-30 / invs) with uniform exactness fallback
     - Zero-extending (ulong)(uint) counts/magnitudes for native 64x32 AGX multiplies
  2. Metal memory spaces, function constants & compact tables (Track 3 + Track 18):
     - `constant` address space for pruned, narrowed, and packed-(si,sv) read-only tables
     - Inline `setBytes` `_SpeciesScalars` struct (zero scalar buffer allocations)
     - `[[function_constant(0)]]` specialization for `do_count` (dead-code elimination of CNT)
     - `MTLResourceStorageModePrivate` (uninitialized) for GPU-only scratch arrays (P, B, W, WT)
  3. Split-W/WT + SoA P/B memory layout (Track 4 `split_pb` + Track 10 128B/ulong4):
     - W split into Level-0 leaves (128B-aligned AoS + ulong4 descent) and compact WT internal tree
       (128B-aligned AoS + ulong4 descent, L2/SLC-resident)
     - P (presence bitmap) and B (owner partner sums) stored SoA (item, walker) with 128B row alignment
       for 32-wide coalesced simdgroup loads/stores
     - Optional register-resident B for tiny-owner models (e.g. multisite_phos, nb <= 2)
  4. SLC-friendly walker tiling + tiled Private scratch (Track 18):
     - Large walker batches tiled into SLC-resident sub-batches inside ONE single command buffer
       (`k_init(tile) + chunks * k_walk(tile)`), shrinking P/B/W/WT scratch memory by up to 8x-16x
       and eliminating the M5 Pro SLC cache cliff at 16k-32k walkers.
"""

from __future__ import annotations

import hashlib
import os
import struct
import threading
import time
import numpy as np

from . import _metal
from ._backend import GpuKernelPair
from ._py2msl import clock_scale, clock_threshold


_SPECIES_CACHE: dict = {}
_SPECIES_CACHE_LOCK = threading.Lock()

_BASE_OPTS = frozenset({"agx", "const", "narrow", "split_pb", "tile", "reg_b", "soa_x"})
_ALL_OPTS = _BASE_OPTS | frozenset({"opmask", "obmap", "gc_one", "fast_init", "nlog_cn"})


def species_opt_flags() -> frozenset[str]:
    """Active Track-18 Metal species-centred optimization flags from EZG_MS_OPT.

    Default: all verified optimizations enabled.
    Set EZG_MS_OPT=base for fa72803 baseline, or none / comma-separated subset for clean AB/BA ablation.
    """
    raw = os.environ.get("EZG_MS_OPT", "all").strip().lower()
    if raw in ("", "all", "1", "true", "on"):
        return _ALL_OPTS
    if raw == "base":
        return _BASE_OPTS
    if raw in ("none", "0", "false", "off"):
        return frozenset()
    return frozenset(tok.strip() for tok in raw.split(",") if tok.strip())


def metal_default_bshift(model) -> int:
    """Choose Apple Silicon cache-line-optimal sum-tree branching factor for Metal GpuEngine3.

    Preserves 100.00% bit-identical trajectories to bshift=6 (leaves keep exact species order).
    """
    env_b = os.environ.get("EZG_MS_BSHIFT", "").strip()
    if env_b:
        return int(env_b)
    ns = model.ns
    rfun = getattr(model, "rfun", np.full(model.nr, -1, np.int32))
    has_leaf = np.zeros(ns, bool)
    ngen = 0
    for q, rs in enumerate(model.reactants):
        if rfun[q] >= 0 or len(rs) > 2:
            ngen += 1
        elif len(rs) == 1:
            has_leaf[rs[0]] = True
        elif len(rs) == 2:
            has_leaf[rs[0]] = True
            has_leaf[rs[1]] = True
    nleaves = int(has_leaf.sum()) + 1 + ngen
    if nleaves <= 32:
        return 5          # nlev=1 (flat, zero internal levels)
    if nleaves <= 256:
        return 4          # nlev=2, 16-ary (128B cache line)
    if nleaves <= 2048:
        return 5          # nlev=2..3, 32-ary (wins on fceri_ji, egfr_net, multisite_phos)
    if nleaves <= 65536:
        return 4          # nlev=3..4, 16-ary (128B cache line, wins on fceri_gamma)
    return 6              # keeps nlev <= 4 up to 16.7M leaves


def _align32(n: int) -> int:
    """Round up to a multiple of 32 elements (128-byte aligned for int32, 256-byte aligned for uint64)."""
    return ((int(n) + 31) // 32) * 32


def _align16(n: int) -> int:
    """Round up to a multiple of 16 uint64s (128-byte Apple Silicon cache line)."""
    return ((int(n) + 15) // 16) * 16


def metal_w_stride(nnodes: int) -> int:
    """Pad W row stride to a multiple of 16 uint64s (128-byte Apple Silicon cache line)."""
    return _align16(nnodes)


def _choose_tile_n(n: int, bytes_per_walker_active: int, opts: frozenset[str]) -> int:
    """Choose SLC-friendly walker tile size (or n if tiling is disabled / unnecessary)."""
    if "tile" not in opts:
        return n
    raw = os.environ.get("EZG_MS_TILE", "auto").strip().lower()
    if raw in ("off", "0", "none", "false"):
        return n
    if raw != "auto" and raw != "":
        t = int(raw)
        return n if t <= 0 else min(n, t)
    # With split_pb, n=8192 keeps WT+P+B SLC-resident while saturating M5 Pro GPU cores.
    # Tile only when n > 8192 and untiled working set exceeds 256 MiB (e.g., multisite_phos
    # and fceri_gamma at 16k-32k+ walkers), recovering the SLC cliff and cutting scratch 2x-4x.
    if n <= 8192 or bytes_per_walker_active <= 0:
        return n
    if n * bytes_per_walker_active <= 256 * 1024 * 1024:
        return n
    return 8192


def _eager_b_enabled(L) -> bool:
    env_eb = os.environ.get("EZG_MS_EAGER_B", "").strip().lower()
    if env_eb in ("0", "false", "off"):
        return False
    if env_eb and env_eb not in ("auto", "default"):
        thresh = int(env_eb)
        return (L.nheavy == 0) and (0 < len(L.bo) <= thresh) and (L.nsw == 1)
    return (L.nheavy == 0) and (0 < len(L.bo) <= 4) and (L.nsw == 1)


def _narrow_array(nm: str, arr: np.ndarray, allow_unsigned: bool = True) -> tuple[np.ndarray, str]:
    """Narrow integer index array to ushort/short when exact range fits."""
    a = np.ascontiguousarray(arr)
    if a.size == 0 or a.dtype not in (np.int32, np.int64):
        return a, _metal.msl_type_of(a.dtype)
    mn = int(a.min())
    mx = int(a.max())
    if allow_unsigned and mn >= 0 and mx <= 65535:
        return np.ascontiguousarray(a, dtype=np.uint16), "ushort"
    if mn >= -32768 and mx <= 32767:
        return np.ascontiguousarray(a, dtype=np.int16), "short"
    if mn >= -(1 << 31) and mx <= (1 << 31) - 1:
        return np.ascontiguousarray(a, dtype=np.int32), "int"
    return a, _metal.msl_type_of(a.dtype)


def _build_gc_one(L) -> tuple[np.ndarray, bool]:
    """Single-reaction species fast-path table: reaction index if species group has exactly 1 reaction, else -1."""
    op = np.asarray(L.op, np.int64)
    prs = np.asarray(L.prs, np.int64)
    nsu = np.diff(np.asarray(L.su_ptr, np.int64))
    nsh = np.diff(np.asarray(L.sh_ptr, np.int64))
    per_k = np.diff(prs)
    cum = np.concatenate(([0], np.cumsum(per_k)))
    npair = cum[op[1:]] - cum[op[:-1]]
    gc_one = np.full(L.ns, -1, np.int32)
    hits = np.nonzero(nsu + nsh + npair == 1)[0]
    for c in hits:
        c = int(c)
        if nsu[c]:
            gc_one[c] = int(L.su_q[L.su_ptr[c]])
        elif nsh[c]:
            gc_one[c] = int(L.sh_q[L.sh_ptr[c]])
        else:
            k = int(op[c] + np.nonzero(per_k[op[c]:op[c + 1]])[0][0])
            gc_one[c] = int(L.rq[prs[k]])
    return gc_one, bool(len(hits) > 0)


def _build_opmask_tables(L) -> dict[str, np.ndarray] | None:
    """Build compact reaction-indexed Phase-2 tables (ru_ptr, ru_mask, ru_delta, rc_ptr, rc_ob, rc_delta, rc_odv,
    bo, bo_lf) for models with 1..64 owners and moderate ru_delta size (<= 262144 entries).
    """
    m = L.m
    ns, nr = int(L.ns), int(m.nr)
    nown = len(L.bo)
    if nown == 0 or nown > 64 or nr == 0:
        return None
    # Decode PRTB rows (owners of each partner species)
    b = np.ascontiguousarray(L.PRTB, dtype="<u8")
    bits = np.unpackbits(b.view(np.uint8).reshape(b.shape[0], -1), axis=1, bitorder="little")[:, :ns]
    rr, cc_own = np.nonzero(bits)
    tp = np.asarray(L.tp, np.int64)
    if len(cc_own) != int(tp[-1]):
        return None
    owner_flat = cc_own.astype(np.int64)

    # Net stoichiometry change per (reaction, species), aggregating any duplicate species entries
    sp = np.asarray(m.sp, np.int64)
    qq = np.repeat(np.arange(nr, dtype=np.int64), np.diff(sp))
    cc = np.asarray(m.si[:sp[-1]], np.int64)
    dd = np.asarray(m.sv[:sp[-1]], np.int64)
    if len(qq):
        key = qq * ns + cc
        ord_k = np.argsort(key, kind="stable")
        key, qq, cc, dd = key[ord_k], qq[ord_k], cc[ord_k], dd[ord_k]
        starts = np.concatenate(([0], np.nonzero(np.diff(key) != 0)[0] + 1))
        key = key[starts]
        qq = qq[starts]
        cc = cc[starts]
        dd = np.add.reduceat(dd, starts)
        nz = dd != 0
        key, qq, cc, dd = key[nz], qq[nz], cc[nz], dd[nz]
    else:
        key = qq = cc = dd = np.zeros(0, np.int64)

    cnt = tp[cc + 1] - tp[cc]
    tot_pos = int(cnt.sum())
    if tot_pos > 0:
        off_pos = np.repeat(np.cumsum(cnt) - cnt, cnt)
        pos = np.repeat(tp[cc], cnt) + (np.arange(tot_pos, dtype=np.int64) - off_pos)
        tq = np.repeat(qq, cnt)
        to = owner_flat[pos]
        tv = np.asarray(L.tK, np.uint64)[pos] * np.repeat(dd, cnt).astype(np.uint64)
        order = np.lexsort((to, tq))
        tq, to, tv = tq[order], to[order], tv[order]
        starts = np.concatenate(([0], np.nonzero((np.diff(tq) != 0) | (np.diff(to) != 0))[0] + 1))
        gq, go = tq[starts], to[starts]
        gd = np.add.reduceat(tv, starts)
        nz2 = gd != 0
        gq, go, gd = gq[nz2], go[nz2], gd[nz2]
    else:
        gq = go = np.zeros(0, np.int64)
        gd = np.zeros(0, np.uint64)

    if len(key) and len(gq):
        probe = gq * ns + go
        at = np.minimum(np.searchsorted(key, probe), len(key) - 1)
        od = np.where(key[at] == probe, dd[at], 0)
    else:
        od = np.zeros(len(gq), np.int64)

    ch = od != 0
    bs = np.asarray(L.bs, np.int32)
    ugq, ugo, ugd = gq[~ch], go[~ch], gd[~ch]
    if len(ugd) > 262144:
        return None
    uob = bs[ugo].astype(np.int64) if len(ugo) else np.zeros(0, np.int64)
    # Sort strictly by (ugq, uob) so popcount(rm & bel) indexes ru_delta exactly
    if len(ugq):
        uord = np.lexsort((uob, ugq))
        ugq, uob, ugd = ugq[uord], uob[uord], ugd[uord]
    ru_ptr = np.concatenate(([0], np.cumsum(np.bincount(ugq, minlength=nr)))).astype(np.int32)
    ru_mask = np.zeros(max(nr, 1), np.uint64)
    if len(uob):
        np.bitwise_or.at(ru_mask, ugq, np.uint64(1) << uob.astype(np.uint64))

    cgq, cgo, cgd, cod = gq[ch], go[ch], gd[ch], od[ch]
    cob = bs[cgo].astype(np.int32) if len(cgo) else np.zeros(0, np.int32)
    rc_ptr = np.concatenate(([0], np.cumsum(np.bincount(cgq, minlength=nr)))).astype(np.int32)

    bo = np.asarray(L.bo, np.int32)
    bo_lf = np.asarray(L.lf, np.int32)[bo]
    nonempty = lambda a, dt: np.ascontiguousarray(a, dt) if len(a) else np.zeros(1, dt)
    return {
        "bo": nonempty(bo, np.int32),
        "bo_lf": nonempty(bo_lf, np.int32),
        "ru_ptr": np.ascontiguousarray(ru_ptr, np.int32),
        "ru_mask": np.ascontiguousarray(ru_mask, np.uint64),
        "ru_delta": nonempty(ugd, np.uint64),
        "rc_ptr": np.ascontiguousarray(rc_ptr, np.int32),
        "rc_ob": nonempty(cob, np.int32),
        "rc_delta": nonempty(cgd, np.uint64),
        "rc_odv": nonempty(cod, np.int32),
    }


def _build_obmap_tables(L) -> dict[str, np.ndarray] | None:
    """Build species-indexed owner-bitmap tables (po_m, po_r, bo, bo_lf) for 1..256 owners.

    Eliminates 2-level ps_b/pw_m indirection and all global P[w] loads in Phase 2 by storing
    owner-indexed masks (n_omw = ceil(nown / 64) <= 4 uint64 words per species) intersected
    with register-resident present-owner bitmasks opm0..opm{n_omw-1}.
    """
    ns = int(L.ns)
    nown = len(L.bo)
    if nown == 0 or nown > 256 or ns == 0:
        return None
    n_omw = (nown + 63) >> 6
    b = np.ascontiguousarray(L.PRTB, dtype="<u8")
    bits = np.unpackbits(b.view(np.uint8).reshape(b.shape[0], -1), axis=1, bitorder="little")[:, :ns]
    rr, cc_own = np.nonzero(bits)
    tp = np.asarray(L.tp, np.int64)
    if len(cc_own) != int(tp[-1]):
        return None
    bs = np.asarray(L.bs, np.int32)
    ob_all = bs[cc_own].astype(np.int64)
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
    bo = np.asarray(L.bo, np.int32)
    bo_lf = np.asarray(L.lf, np.int32)[bo]
    nonempty = lambda a, dt: np.ascontiguousarray(a, dt) if len(a) else np.zeros(1, dt)
    return {
        "po_m": np.ascontiguousarray(po_m.ravel(), np.uint64),
        "po_r": np.ascontiguousarray(po_r.ravel(), np.int32),
        "bo": nonempty(bo, np.int32),
        "bo_lf": nonempty(bo_lf, np.int32),
    }


def _build_table_blob(L, static_names: list[str], opts: frozenset[str],
                      has_homo: bool, has_owners: bool, use_eager_b: bool) -> tuple[bytes, dict[str, int], dict[str, str], bool, bool, bool, bool]:
    """Pack read-only tables into an 8-byte-aligned blob.

    Returns (blob_bytes, t_off, tbl_types, pack_siv, use_opmask, use_obmap, use_gc_one).
    """
    raw = {nm: np.ascontiguousarray(a) for nm, a in zip(static_names, L.static3())}
    use_narrow = "narrow" in opts
    pack_siv = False
    use_opmask = False
    use_obmap = False
    use_gc_one = False

    extra_raw: dict[str, np.ndarray] = {}
    if ("opmask" in opts) and has_owners and (L.nheavy == 0) and (len(L.bo) <= 64):
        om = _build_opmask_tables(L)
        if om is not None:
            extra_raw.update(om)
            use_opmask = True

    if (not use_opmask) and ("obmap" in opts) and has_owners and (L.nheavy == 0) and (not use_eager_b) and (len(L.bo) <= 256):
        obm = _build_obmap_tables(L)
        if obm is not None:
            extra_raw.update(obm)
            use_obmap = True

    if ("gc_one" in opts) and L.ns > 0:
        gc_one_arr, has_one = _build_gc_one(L)
        if has_one and int((gc_one_arr >= 0).sum()) * 4 >= L.ns:
            extra_raw["gc_one"] = gc_one_arr
            use_gc_one = True

    if use_eager_b and ("fast_init" in opts) and has_owners and "bo" not in extra_raw:
        extra_raw["bo"] = np.ascontiguousarray(L.bo, np.int32)

    use_direct = False

    if use_narrow:
        needed: list[str] = ["Uc", "su_ptr", "su_q", "suC", "sp", "lf", "ls"]
        si = raw["si"]
        sv = raw["sv"]
        if (L.ns <= 65535 and si.size == sv.size
                and (sv.size == 0 or (int(sv.min()) >= -32768 and int(sv.max()) <= 32767))):
            pack_siv = True
        else:
            needed += ["si", "sv"]
        if has_homo:
            needed += ["Hc", "sh_ptr", "sh_q", "sh_K"]
        if has_owners:
            needed += ["bs", "pK", "prs", "rq", "rK", "os_b", "os_r", "ow_m", "ow_r"]
            if use_opmask:
                needed += ["bo", "bo_lf", "ru_ptr", "ru_mask", "ru_delta", "rc_ptr", "rc_ob", "rc_delta", "rc_odv"]
            elif use_obmap:
                needed += ["tK", "po_m", "po_r", "bo", "bo_lf"]
            else:
                needed += ["tK", "ps_b", "ps_r", "pw_m", "pw_r"]
                if use_eager_b and ("fast_init" in opts):
                    needed += ["bo"]
            if L.nheavy > 0:
                needed += ["op", "hb", "h1", "h2", "tq", "pkp"]
            elif use_direct:
                needed += ["op", "pkp"]
        if use_gc_one:
            needed += ["gc_one"]
        if L.nz > 0:
            needed += ["zq", "zC"]
        if L.ngen > 0:
            needed += ["gq", "sg_ptr", "sg_idx", "K", "rp", "ri"]
    else:
        needed = list(static_names) + list(extra_raw.keys())

    raw.update(extra_raw)

    narrow_unsigned = {
        "su_ptr", "su_q", "sh_ptr", "sh_q", "prs", "rq", "os_r", "ow_r",
        "ps_r", "pw_r", "po_r", "zq", "gq", "sg_ptr", "sg_idx", "ls", "pkp", "op", "rp", "ri",
        "bo", "bo_lf", "ru_ptr", "rc_ptr", "rc_ob",
    }
    narrow_signed = {"bs", "lf", "si", "sv", "rc_odv", "gc_one"}

    blob = bytearray()
    t_off: dict[str, int] = {}
    tbl_types: dict[str, str] = {}

    if pack_siv:
        si = raw["si"]
        sv = raw["sv"]
        siv_dt = np.dtype([("s", "<u2"), ("v", "<i2")])
        siv = np.empty(si.size, dtype=siv_dt)
        siv["s"] = si.astype(np.uint16)
        siv["v"] = sv.astype(np.int16)
        t_off["siv"] = 0
        tbl_types["siv"] = "_Stoich"
        blob += siv.tobytes()

    for nm in needed:
        a = raw[nm]
        if use_narrow and nm in narrow_unsigned:
            a, mtype = _narrow_array(nm, a, allow_unsigned=True)
        elif use_narrow and nm in narrow_signed:
            a, mtype = _narrow_array(nm, a, allow_unsigned=False)
        else:
            mtype = _metal.msl_type_of(a.dtype)
        while len(blob) % 8:
            blob.append(0)
        t_off[nm] = len(blob)
        tbl_types[nm] = mtype
        blob += a.tobytes()

    return bytes(blob), t_off, tbl_types, pack_siv, use_opmask, use_obmap, use_gc_one


def _emit_species_msl(L, t_off: dict[str, int], tbl_types: dict[str, str], pack_siv: bool,
                      w0_stride: int, wt_stride: int, eager_b: bool, clock_mode: str,
                      nlog_c: np.ndarray, nlog_n: np.ndarray, opts: frozenset[str],
                      invs_f32: float, zc_val: int,
                      use_opmask: bool = False, use_obmap: bool = False, use_gc_one: bool = False) -> str:
    m = L.m
    ns = L.ns
    nwords = L.nwords
    nsw = L.nsw
    nz = L.nz
    ngen = L.ngen
    nsl = L.nsl
    bshift = L.bshift
    nlev = L.nlev
    nb = L.nb
    nheavy = L.nheavy
    has_homo = bool(L.Hc.any())
    has_owners = len(L.bo) > 0
    nown = len(L.bo)
    off = [int(x) for x in L.off]
    sizes = [int(x) for x in L.sizes]
    o1 = off[1] if nlev >= 2 else 0
    nchild = 1 << bshift

    use_agx = "agx" in opts
    use_const = "const" in opts
    use_narrow = "narrow" in opts
    use_split_pb = ("split_pb" in opts)
    use_split_w = use_split_pb and (nlev >= 2)
    use_eager_b = bool(eager_b) and (nheavy == 0) and has_owners and (nsw == 1)
    use_soa_x = ("soa_x" in opts) and (
        ((not use_eager_b) and (nown > 4)) or (("soa_x_all" in opts) and (ns >= 128))
    )
    use_vec4_w = (bshift >= 2) and (w0_stride % 4 == 0)
    use_vec4_wt = (bshift >= 2) and (wt_stride % 4 == 0)
    use_psum_reg = (nsw == 1)
    use_reg_b = ("reg_b" in opts) and use_eager_b and (nb <= 2)
    use_bit32 = "bit32" in opts
    use_direct = ("direct" in opts) and has_owners and (nheavy == 0) and ("op" in t_off) and ("pkp" in t_off)
    use_fast_init = "fast_init" in opts
    use_nlog_cn = "nlog_cn" in opts

    tbl_qual = "constant" if ("const_tbl" in opts) else "const device"
    u_cast = "(ulong)(uint)" if use_agx else "(ulong)"

    max_chg = int(np.diff(m.sp).max()) if m.nr > 0 else 0
    uniq_chg = True
    for q in range(m.nr):
        s_slice = m.si[m.sp[q]:m.sp[q + 1]]
        if len(s_slice) != len(set(int(x) for x in s_slice)):
            uniq_chg = False
            break
    use_chg_cache = uniq_chg and (0 < max_chg <= 8)

    out: list[str] = []
    out.append("#include <metal_stdlib>\nusing namespace metal;\n")

    if pack_siv:
        out.append("struct _Stoich { ushort s; short v; };\n")

    out.append("""
struct _SpeciesScalars {
    long  tauticks;
    float clkscale;
    float clkscale_eff;
    uint  gid_base;
    uint  tile_n;
    uint  pb_stride;
    uint  do_count;
};
""")
    if use_const:
        out.append("constant long FC_DO_COUNT [[function_constant(0)]];\n")

    if clock_mode != "libm":
        if use_agx and use_nlog_cn:
            cn = ", ".join(f"int2({int(c)}, {int(n)})" for c, n in zip(nlog_c, nlog_n))
            out.append(f"constant int2 _NLOG_CN[64] = {{{cn}}};")
        elif use_agx:
            c32 = ", ".join(str(int(v)) for v in nlog_c)
            n32 = ", ".join(str(int(v)) for v in nlog_n)
            out.append(f"constant int _NLOG_C32[64] = {{{c32}}};")
            out.append(f"constant int _NLOG_N32[64] = {{{n32}}};")
        else:
            out.append("constant long NLOG_C[64] = {" + ", ".join(f"{int(x)}L" for x in nlog_c) + "};")
            out.append("constant long NLOG_N[64] = {" + ", ".join(f"{int(x)}L" for x in nlog_n) + "};")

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
    elif use_agx:
        if use_nlog_cn:
            nlog_body = """static inline float _nlog_rawE(uint k) {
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
}"""
        else:
            nlog_body = """static inline float _nlog_rawE(uint k) {
    uint x = (k << 1) | 1u;
    uint e = 31u - clz(x);
    uint m = x << (30u - e);
    uint j = (m >> 24) & 63u;
    int mp = (int)(((ulong)m * (ulong)(uint)_NLOG_C32[j] + 536870912UL) >> 30);
    int t = mp - 1073741824;
    int q = 357913941 + ((2 - t) >> 2);
    q = (-536870912) + (int)(((long)t * (long)q + 536870912L) >> 30);
    q = 1073741824 + (int)(((long)t * (long)q + 536870912L) >> 30);
    int lnm = (int)(((long)t * (long)q + 536870912L) >> 30) + _NLOG_N32[j];
    long E = (((long)(25u - e) * 762123384786L + 512L) >> 10) - (long)lnm;
    if (E < 1L) E = 1L;
    return _u35_to_f32((ulong)E);
}"""
        out.append(f"""
static inline float _u35_to_f32(ulong x) {{
    uint2 v = as_type<uint2>(x);
    uint shifted = (v.y << 29) | (v.x >> 3) | ((v.x & 7u) != 0u ? 1u : 0u);
    return (v.y == 0u) ? (float)v.x : ((float)shifted * 8.0f);
}}
{nlog_body}
static inline float _u64_to_f32_lt62(ulong x) {{
    uint2 v = as_type<uint2>(x);
    if (v.y == 0u) return (float)v.x;
    uint lz = clz(v.y);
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
    if (sh >= 0) {{
        return (long)((ulong)mant << (uint)sh);
    }}
    return (long)((sh > -24) ? (mant >> (uint)(-sh)) : 0u);
}}
""")
    else:
        out.append("""
static inline float nlog_fn(ulong k) {
    uint x = (uint)(k * 2UL + 1UL);
    long e = (long)(31u - clz(x));
    long m = (long)x << (ulong)(30L - e);
    long j = (m >> 24UL) & 63L;
    long mp = (m * NLOG_C[j] + 536870912L) >> 30UL;
    long t = mp - 1073741824L;
    long q = 357913941L + ((t * -268435456L + 536870912L) >> 30UL);
    q = -536870912L + ((t * q + 536870912L) >> 30UL);
    q = 1073741824L + ((t * q + 536870912L) >> 30UL);
    long lnm = ((t * q + 536870912L) >> 30UL) + NLOG_N[j];
    long E = (((25L - e) * 762123384786L + 512L) >> 10UL) - lnm;
    if (E < 1L) E = 1L;
    return ((float)E) * 9.313225746154785e-10f;
}
""")

    def bit_pop(var: str, bit_var: str, mask_var: str) -> str:
        return (
            f"uint {bit_var} = (uint)ctz({var});\n"
            f"ulong _t_{bit_var} = {var} - 1UL;\n"
            f"ulong {mask_var} = _t_{bit_var} & ~{var};\n"
            f"{var} &= _t_{bit_var};"
        )

    def X_at(s_expr: str) -> str:
        if use_soa_x:
            return f"XT[(ulong)(uint)({s_expr}) * (ulong)pb_stride + (ulong)li]"
        return f"Xi[{s_expr}]"

    def P_at(w_expr: str) -> str:
        if use_split_pb:
            return f"P[(ulong)(uint)({w_expr}) * (ulong)pb_stride + (ulong)li]"
        return f"Pi[{w_expr}]"

    def B_at(b_expr: str) -> str:
        if use_split_pb:
            return f"B[(ulong)(uint)({b_expr}) * (ulong)pb_stride + (ulong)li]"
        return f"Bi[{b_expr}]"

    x_fn_params = "device int* XT, uint pb_stride, uint li" if use_soa_x else "device int* Xi"
    x_fn_args = "XT, pb_stride, li" if use_soa_x else "Xi"

    if ngen > 0:
        rp_t = tbl_types["rp"]
        ri_t = tbl_types["ri"]
        out.append(f"""
static inline ulong prop_fn(int q, {x_fn_params}, {tbl_qual} ulong* K,
                            {tbl_qual} {rp_t}* rp, {tbl_qual} {ri_t}* ri) {{
    ulong a = K[q];
    int prev = -1;
    int mm = 0;
    for (int e = (int)rp[q]; e < (int)rp[q + 1]; e++) {{
        int s = (int)ri[e];
        if (s == prev) mm++;
        else {{ mm = 0; prev = s; }}
        int x = {X_at("s")} - mm;
        if (x <= 0) return 0UL;
        a *= {u_cast}x;
    }}
    return a;
}}
""")

    if has_owners:
        os_r_t = tbl_types["os_r"]
        ow_r_t = tbl_types["ow_r"]
        op_t = tbl_types.get("op", "int")
        pkp_t = tbl_types.get("pkp", "int")
        hb_t = tbl_types.get("hb", "long")
        h1_t = tbl_types.get("h1", "long")
        h2_t = tbl_types.get("h2", "long")

        if nheavy > 0:
            heavy_params = f", {tbl_qual} {op_t}* op, {tbl_qual} {hb_t}* hb, {tbl_qual} {h1_t}* h1, {tbl_qual} {h2_t}* h2"
            heavy_args = ", op, hb, h1, h2"
        elif use_direct:
            heavy_params = f", {tbl_qual} {op_t}* op, {tbl_qual} {pkp_t}* pkp"
            heavy_args = ", op, pkp"
        else:
            heavy_params = ""
            heavy_args = ""
        if use_soa_x and use_split_pb:
            xpb_params = "device int* XT, device ulong* P, device ulong* B, uint pb_stride, uint li"
            xpb_args = "XT, P, B, pb_stride, li"
        elif use_soa_x:
            xpb_params = "device int* XT, device ulong* Pi, device ulong* Bi, uint pb_stride, uint li"
            xpb_args = "XT, Pi, Bi, pb_stride, li"
        elif use_split_pb:
            xpb_params = "device int* Xi, device ulong* P, device ulong* B, uint pb_stride, uint li"
            xpb_args = "Xi, P, B, pb_stride, li"
        else:
            xpb_params = "device int* Xi, device ulong* Pi, device ulong* Bi"
            xpb_args = "Xi, Pi, Bi"
        heavy_init_code = ""
        heavy_upd_code = ""
        if nheavy > 0:
            heavy_init_code = f"""
    long hbase = (long)hb[c];
    if (hbase >= 0) {{
        int n0 = (int)op[c + 1] - (int)op[c];
        int n1 = (n0 + 63) >> 6;
        int ntot = n0 + n1;
        if ((long)h2[c] >= 0) ntot += (n1 + 63) >> 6;
        for (int e = 0; e < ntot; e++) {B_at("hbase + e")} = 0UL;
    }}"""
            heavy_upd_code = f"""
                if (hbase >= 0) {{
                    long qq = (long)k - (long)op[c];
                    {B_at("hbase + qq")} += v;
                    {B_at("hbase + (long)h1[c] + (qq >> 6)")} += v;
                    if ((long)h2[c] >= 0) {B_at("hbase + (long)h2[c] + (qq >> 12)")} += v;
                }}"""
        direct_scratch_code = ""
        if use_direct:
            direct_scratch_code = f"""
    int op0 = (int)op[c];
    int op1 = (int)op[c + 1];
    if (op1 - op0 <= 8) {{
        for (int k = op0; k < op1; k++) {{
            int xpt = {X_at("(int)pkp[k]")};
            if (xpt > 0) acc += pK[k] * {u_cast}xpt;
        }}
        return acc;
    }}"""

        if use_bit32:
            scratch_inner_m = f"""        uint m_lo = (uint)m;
        uint mk_lo = (uint)mk;
        while (m_lo != 0u) {{
            uint bit = ctz(m_lo);
            uint bel32 = (m_lo - 1u) & ~m_lo;
            m_lo &= (m_lo - 1u);
            int pt = (int)((w << 6) + bit);
            int k = ow_base + (int)popcount(mk_lo & bel32);
            ulong v = pK[k] * {u_cast}{X_at("pt")};
            acc += v;{heavy_upd_code}
        }}
        uint m_hi = (uint)(m >> 32);
        if (m_hi != 0u) {{
            int ow_base_hi = ow_base + (int)popcount(mk_lo);
            uint mk_hi = (uint)(mk >> 32);
            while (m_hi != 0u) {{
                uint bit = 32u + ctz(m_hi);
                uint bel32 = (m_hi - 1u) & ~m_hi;
                m_hi &= (m_hi - 1u);
                int pt = (int)((w << 6) + bit);
                int k = ow_base_hi + (int)popcount(mk_hi & bel32);
                ulong v = pK[k] * {u_cast}{X_at("pt")};
                acc += v;{heavy_upd_code}
            }}
        }}"""
        else:
            scratch_inner_m = f"""        while (m != 0UL) {{
            {bit_pop("m", "bit", "below")}
            int pt = (int)((w << 6) + bit);
            int k = ow_base + (int)popcount(mk & below);
            ulong v = pK[k] * {u_cast}{X_at("pt")};
            acc += v;{heavy_upd_code}
        }}"""

        if use_psum_reg:
            out.append(f"""
static inline ulong scratch_fn(int c, {xpb_params}, ulong psum,
                               {tbl_qual} ulong* pK, {tbl_qual} ulong* os_b, {tbl_qual} {os_r_t}* os_r,
                               {tbl_qual} ulong* ow_m, {tbl_qual} {ow_r_t}* ow_r{heavy_params}) {{
    ulong acc = 0UL;{heavy_init_code}{direct_scratch_code}
    ulong sb = os_b[c];
    ulong hs = sb & psum;
    int os_base = (int)os_r[c];
    while (hs != 0UL) {{
        {bit_pop("hs", "w", "bel")}
        int e = os_base + (int)popcount(sb & bel);
        ulong mk = ow_m[e];
        ulong m = mk & {P_at("w")};
        int ow_base = (int)ow_r[e];
{scratch_inner_m}
    }}
    return acc;
}}
""")
        else:
            out.append(f"""
static inline ulong scratch_fn(int c, {xpb_params},
                               {tbl_qual} ulong* pK, {tbl_qual} ulong* os_b, {tbl_qual} {os_r_t}* os_r,
                               {tbl_qual} ulong* ow_m, {tbl_qual} {ow_r_t}* ow_r{heavy_params}) {{
    ulong acc = 0UL;{heavy_init_code}{direct_scratch_code}
    for (int sw = 0; sw < {nsw}; sw++) {{
        ulong sb = os_b[c * {nsw} + sw];
        ulong hs = sb & {P_at(f"{nwords} + sw")};
        int os_base = (int)os_r[c * {nsw} + sw];
        while (hs != 0UL) {{
            {bit_pop("hs", "wb", "bel")}
            int w = (sw << 6) + (int)wb;
            int e = os_base + (int)popcount(sb & bel);
            ulong mk = ow_m[e];
            ulong m = mk & {P_at("w")};
            int ow_base = (int)ow_r[e];
{scratch_inner_m}
        }}
    }}
    return acc;
}}
""")

    # Specialized zero-struct-return tree-update helpers (split W/WT vs unified W)
    w_tree_ptr = "WTi" if use_split_w else "Wi"
    w_tree_param = "device ulong* Wi, device ulong* WTi" if use_split_w else "device ulong* Wi"
    w_tree_arg = "Wi, WTi" if use_split_w else "Wi"
    lv1_off = 0 if use_split_w else off[1]
    lv2_off = (off[2] - o1) if (use_split_w and nlev >= 3) else (off[2] if nlev >= 3 else 0)
    lv3_off = (off[3] - o1) if (use_split_w and nlev >= 4) else (off[3] if nlev >= 4 else 0)

    if nlev == 1:
        out.append("""
static inline void addleaf_fn(device ulong* Wi, int q, ulong d, thread ulong& droot) {
    if (d != 0UL) { Wi[q] += d; droot += d; }
}
static inline void setleaf_fn(device ulong* Wi, int q, ulong a, thread ulong& droot) {
    ulong old = Wi[q];
    if (a != old) { Wi[q] = a; droot += (a - old); }
}
""")
    elif nlev == 2:
        out.append(f"""
static inline void addleaf_fn({w_tree_param}, int q, ulong d, thread int& p1, thread ulong& a1, thread ulong& droot) {{
    if (d != 0UL) {{
        Wi[q] += d;
        droot += d;
        int n1 = q >> {bshift};
        if (n1 != p1) {{
            if (p1 >= 0) {w_tree_ptr}[{lv1_off} + p1] += a1;
            p1 = n1;
            a1 = 0UL;
        }}
        a1 += d;
    }}
}}
static inline void setleaf_fn({w_tree_param}, int q, ulong a, thread int& p1, thread ulong& a1, thread ulong& droot) {{
    ulong old = Wi[q];
    if (a != old) {{
        ulong d = a - old;
        Wi[q] = a;
        droot += d;
        int n1 = q >> {bshift};
        if (n1 != p1) {{
            if (p1 >= 0) {w_tree_ptr}[{lv1_off} + p1] += a1;
            p1 = n1;
            a1 = 0UL;
        }}
        a1 += d;
    }}
}}
""")
    elif nlev == 3:
        out.append(f"""
static inline void push1_fn(device ulong* {w_tree_ptr}, int p1, ulong a1, thread int& p2, thread ulong& a2) {{
    {w_tree_ptr}[{lv1_off} + p1] += a1;
    int n2 = p1 >> {bshift};
    if (n2 != p2) {{
        if (p2 >= 0) {w_tree_ptr}[{lv2_off} + p2] += a2;
        p2 = n2;
        a2 = 0UL;
    }}
    a2 += a1;
}}
static inline void addleaf_fn({w_tree_param}, int q, ulong d,
                              thread int& p1, thread ulong& a1, thread int& p2, thread ulong& a2, thread ulong& droot) {{
    if (d != 0UL) {{
        Wi[q] += d;
        droot += d;
        int n1 = q >> {bshift};
        if (n1 != p1) {{
            if (p1 >= 0) push1_fn({w_tree_ptr}, p1, a1, p2, a2);
            p1 = n1;
            a1 = 0UL;
        }}
        a1 += d;
    }}
}}
static inline void setleaf_fn({w_tree_param}, int q, ulong a,
                              thread int& p1, thread ulong& a1, thread int& p2, thread ulong& a2, thread ulong& droot) {{
    ulong old = Wi[q];
    if (a != old) {{
        ulong d = a - old;
        Wi[q] = a;
        droot += d;
        int n1 = q >> {bshift};
        if (n1 != p1) {{
            if (p1 >= 0) push1_fn({w_tree_ptr}, p1, a1, p2, a2);
            p1 = n1;
            a1 = 0UL;
        }}
        a1 += d;
    }}
}}
""")
    else:  # nlev == 4
        out.append(f"""
static inline void push2_fn(device ulong* {w_tree_ptr}, int p2, ulong a2, thread int& p3, thread ulong& a3) {{
    {w_tree_ptr}[{lv2_off} + p2] += a2;
    int n3 = p2 >> {bshift};
    if (n3 != p3) {{
        if (p3 >= 0) {w_tree_ptr}[{lv3_off} + p3] += a3;
        p3 = n3;
        a3 = 0UL;
    }}
    a3 += a2;
}}
static inline void push1_fn(device ulong* {w_tree_ptr}, int p1, ulong a1,
                            thread int& p2, thread ulong& a2, thread int& p3, thread ulong& a3) {{
    {w_tree_ptr}[{lv1_off} + p1] += a1;
    int n2 = p1 >> {bshift};
    if (n2 != p2) {{
        if (p2 >= 0) push2_fn({w_tree_ptr}, p2, a2, p3, a3);
        p2 = n2;
        a2 = 0UL;
    }}
    a2 += a1;
}}
static inline void addleaf_fn({w_tree_param}, int q, ulong d,
                              thread int& p1, thread ulong& a1, thread int& p2, thread ulong& a2,
                              thread int& p3, thread ulong& a3, thread ulong& droot) {{
    if (d != 0UL) {{
        Wi[q] += d;
        droot += d;
        int n1 = q >> {bshift};
        if (n1 != p1) {{
            if (p1 >= 0) push1_fn({w_tree_ptr}, p1, a1, p2, a2, p3, a3);
            p1 = n1;
            a1 = 0UL;
        }}
        a1 += d;
    }}
}}
static inline void setleaf_fn({w_tree_param}, int q, ulong a,
                              thread int& p1, thread ulong& a1, thread int& p2, thread ulong& a2,
                              thread int& p3, thread ulong& a3, thread ulong& droot) {{
    ulong old = Wi[q];
    if (a != old) {{
        ulong d = a - old;
        Wi[q] = a;
        droot += d;
        int n1 = q >> {bshift};
        if (n1 != p1) {{
            if (p1 >= 0) push1_fn({w_tree_ptr}, p1, a1, p2, a2, p3, a3);
            p1 = n1;
            a1 = 0UL;
        }}
        a1 += d;
    }}
}}
""")

    def table_decls() -> str:
        return "\n".join(
            f"    {tbl_qual} {tbl_types[nm]}* {nm} = ({tbl_qual} {tbl_types[nm]}*)(tbl + {off_b}UL);"
            for nm, off_b in t_off.items()
        )

    zc_lit = f"0x{int(zc_val) & 0xFFFFFFFFFFFFFFFF:016X}UL"
    invs_lit = float(np.float32(invs_f32)).hex() + "f"

    # --- k_init ---
    if has_owners:
        scratch_call = (
            f"scratch_fn(c, {xpb_args}, psum, pK, os_b, os_r, ow_m, ow_r{heavy_args})"
            if use_psum_reg else
            f"scratch_fn(c, {xpb_args}, pK, os_b, os_r, ow_m, ow_r{heavy_args})"
        )
        homo_init_term = f" + Hc[c] * {u_cast}(x - 1)" if has_homo else ""
        if use_eager_b:
            init_own_branch = f"""        int x = {X_at("c")};
        int sl = (int)bs[c];
        int lc = (int)lf[c];
        ulong b = 0UL;
        if (sl >= 0) {{
            b = {scratch_call};
            {B_at("sl")} = b;
        }}
        if (lc >= 0) {{
            Wi[lc] = (x > 0) ? ({u_cast}x * (Uc[c]{homo_init_term} + b)) : 0UL;
        }}"""
        else:
            init_own_branch = f"""        int x = {X_at("c")};
        int sl = (int)bs[c];
        int lc = (int)lf[c];
        if (x > 0) {{
            ulong b = 0UL;
            if (sl >= 0) {{
                b = {scratch_call};
                {B_at("sl")} = b;
            }}
            if (lc >= 0) Wi[lc] = {u_cast}x * (Uc[c]{homo_init_term} + b);
        }} else {{
            if (sl >= 0) {B_at("sl")} = 0UL;
            if (lc >= 0) Wi[lc] = 0UL;
        }}"""
    else:
        homo_init_term = f" + Hc[c] * {u_cast}(x - 1)" if has_homo else ""
        init_own_branch = f"""        int x = {X_at("c")};
        int lc = (int)lf[c];
        if (lc >= 0) {{
            Wi[lc] = (x > 0) ? ({u_cast}x * (Uc[c]{homo_init_term})) : 0UL;
        }}"""

    init_tree_lines = []
    padded0 = ((sizes[0] + nchild - 1) >> bshift) << bshift
    lv1_dst = 0 if use_split_w else off[1]
    padded1 = ((sizes[1] + nchild - 1) >> bshift) << bshift if nlev >= 2 else sizes[1]
    if not use_fast_init and padded0 > sizes[0]:
        init_tree_lines.append(f"    for (int idx = {sizes[0]}; idx < {padded0}; idx++) Wi[idx] = 0UL;")
    for lv in range(1, nlev):
        padded = ((sizes[lv] + nchild - 1) >> bshift) << bshift
        if padded > sizes[lv]:
            base_off = (off[lv] - o1) if use_split_w else off[lv]
            if not (use_fast_init and lv == 1):
                init_tree_lines.append(
                    f"    for (int idx = {sizes[lv]}; idx < {padded}; idx++) {w_tree_ptr}[{base_off} + idx] = 0UL;"
                )
    if nlev >= 1 and not use_fast_init:
        # Level 1 always sums from Level 0 (Wi)
        init_tree_lines.append(f"""    for (int g = 0; g < {sizes[1]}; g++) {{
        ulong acc = 0UL;
        int base = g << {bshift};
        for (int ci = 0; ci < {nchild}; ci++) acc += Wi[base + ci];
        {w_tree_ptr}[{lv1_dst} + g] = acc;
    }}""")
    for lv in range(2, nlev + 1):
        src_off = (off[lv - 1] - o1) if use_split_w else off[lv - 1]
        dst_off = (off[lv] - o1) if use_split_w else off[lv]
        if use_fast_init and (use_vec4_wt if use_split_w else use_vec4_w):
            init_tree_lines.append(f"""    for (int g = 0; g < {sizes[lv]}; g++) {{
        ulong acc = 0UL;
        int base = {src_off} + (g << {bshift});
        for (int ci = 0; ci < {nchild}; ci += 4) {{
            ulong4 v4 = *(const device ulong4*)({w_tree_ptr} + base + ci);
            acc += (v4.x + v4.y) + (v4.z + v4.w);
        }}
        {w_tree_ptr}[{dst_off} + g] = acc;
    }}""")
        else:
            init_tree_lines.append(f"""    for (int g = 0; g < {sizes[lv]}; g++) {{
        ulong acc = 0UL;
        int base = {src_off} + (g << {bshift});
        for (int ci = 0; ci < {nchild}; ci++) acc += {w_tree_ptr}[base + ci];
        {w_tree_ptr}[{dst_off} + g] = acc;
    }}""")

    next_init_idx = 4
    wt_init_param = ""
    if use_split_w:
        wt_init_param = f"    device ulong* WT [[buffer({next_init_idx})]],\n"
        next_init_idx += 1
    wt_init_tbl_idx = next_init_idx
    wt_init_scl_idx = next_init_idx + 1
    wt_init_ptr_decl = f"    device ulong* WTi = WT + (long)li * {wt_stride}L;\n" if use_split_w else ""
    pb_stride_decl = "    uint pb_stride = scl.pb_stride;\n" if (use_split_pb or use_soa_x) else ""
    pb_ptr_decl = (
        pb_stride_decl
        if use_split_pb else
        f"{pb_stride_decl}    device ulong* Pi = P + (long)li * {nwords + nsw}L;\n    device ulong* Bi = B + (long)li * {nb}L;\n"
    )
    scl_param_init = (
        f"    constant _SpeciesScalars& scl [[buffer({wt_init_scl_idx})]],\n"
        if use_const else
        f"    const device _SpeciesScalars& scl [[buffer({wt_init_scl_idx})]],\n"
    )
    x_init_param = "    device int* XT [[buffer(0)]]," if use_soa_x else "    device int* X [[buffer(0)]],"
    x_init_decl = "" if use_soa_x else f"    device int* Xi = X + gi * {ns}L;\n"
    init_p_line = f"        if ({X_at('c')} > 0) {P_at('c >> 6')} |= (1UL << (ulong)(c & 63));"

    if use_soa_x:
        scl_param_tr = "constant _SpeciesScalars& scl [[buffer(2)]]," if use_const else "const device _SpeciesScalars& scl [[buffer(2)]],"
        nb_x = (ns + 31) // 32
        out.append(f"""
kernel void k_load_x(
    const device int* X [[buffer(0)]],
    device int* XT [[buffer(1)]],
    {scl_param_tr}
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]])
{{
    threadgroup int tile[32][33];
    uint tx = tgid % {nb_x}u;
    uint ty = tgid / {nb_x}u;
    uint lx = lid & 31u;
    uint ly0 = lid >> 5;
    uint tile_n = scl.tile_n;
    uint gid_base = scl.gid_base;
    uint pb_stride = scl.pb_stride;
    uint s_in = (tx << 5) + lx;
    if (s_in < {ns}u) {{
        for (uint r = ly0; r < 32u; r += 8u) {{
            uint w = (ty << 5) + r;
            if (w < tile_n) tile[r][lx] = X[(long)(gid_base + w) * {ns}L + (long)s_in];
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint w_out = (ty << 5) + lx;
    if (w_out < tile_n) {{
        for (uint r = ly0; r < 32u; r += 8u) {{
            uint s = (tx << 5) + r;
            if (s < {ns}u) XT[(ulong)s * (ulong)pb_stride + (ulong)w_out] = tile[lx][r];
        }}
    }}
}}

kernel void k_store_x(
    device int* X [[buffer(0)]],
    const device int* XT [[buffer(1)]],
    {scl_param_tr}
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]])
{{
    threadgroup int tile[32][33];
    uint tx = tgid % {nb_x}u;
    uint ty = tgid / {nb_x}u;
    uint lx = lid & 31u;
    uint ly0 = lid >> 5;
    uint tile_n = scl.tile_n;
    uint gid_base = scl.gid_base;
    uint pb_stride = scl.pb_stride;
    uint w_in = (ty << 5) + lx;
    if (w_in < tile_n) {{
        for (uint r = ly0; r < 32u; r += 8u) {{
            uint s = (tx << 5) + r;
            if (s < {ns}u) tile[r][lx] = XT[(ulong)s * (ulong)pb_stride + (ulong)w_in];
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s_out = (tx << 5) + lx;
    if (s_out < {ns}u) {{
        for (uint r = ly0; r < 32u; r += 8u) {{
            uint w = (ty << 5) + r;
            if (w < tile_n) X[(long)(gid_base + w) * {ns}L + (long)s_out] = tile[lx][r];
        }}
    }}
}}
""")

    if use_fast_init:
        # Build P[0..nwords-1] in registers (1 global write per 64 species), zero W with ulong4,
        # and iterate only over set bits of P for B/W initialization!
        if use_psum_reg:
            p_build_code = f"""    ulong psum = 0UL;
    for (int w = 0; w < {nwords}; w++) {{
        int c0 = w << 6;
        int c1 = (c0 + 64 < {ns}) ? (c0 + 64) : {ns};
        ulong pw = 0UL;
        for (int c = c0; c < c1; c++) {{
            if ({X_at("c")} > 0) pw |= (1UL << (uint)(c & 63));
        }}
        {P_at("w")} = pw;
        if (pw != 0UL) psum |= (1UL << (uint)w);
    }}
    {P_at(str(nwords))} = psum;"""
        else:
            p_build_code = f"""    for (int sw = 0; sw < {nsw}; sw++) {P_at(f"{nwords} + sw")} = 0UL;
    for (int w = 0; w < {nwords}; w++) {{
        int c0 = w << 6;
        int c1 = (c0 + 64 < {ns}) ? (c0 + 64) : {ns};
        ulong pw = 0UL;
        for (int c = c0; c < c1; c++) {{
            if ({X_at("c")} > 0) pw |= (1UL << (uint)(c & 63));
        }}
        {P_at("w")} = pw;
        if (pw != 0UL) {P_at(f"{nwords} + (w >> 6)")} |= (1UL << (uint)(w & 63));
    }}"""
        if use_vec4_w:
            zero_w_code = f"    for (int idx = 0; idx < {padded0}; idx += 4) *(device ulong4*)(Wi + idx) = ulong4(0UL);"
        else:
            zero_w_code = f"    for (int idx = 0; idx < {padded0}; idx++) Wi[idx] = 0UL;"
        if nlev >= 1:
            if (use_vec4_wt if use_split_w else use_vec4_w) and (padded1 % 4 == 0):
                zero_w_code += f"\n    for (int idx = 0; idx < {padded1}; idx += 4) *(device ulong4*)({w_tree_ptr} + {lv1_dst} + idx) = ulong4(0UL);"
            else:
                zero_w_code += f"\n    for (int idx = 0; idx < {padded1}; idx++) {w_tree_ptr}[{lv1_dst} + idx] = 0UL;"
        lv1_acc_stmt = (
            f"{w_tree_ptr}[{lv1_dst} + (lc >> {bshift})] += _wval;"
            if nlev >= 1 else ""
        )
        if has_owners and use_eager_b:
            eager_b_init = f"""    for (int sl = 0; sl < {nown}; sl++) {{
        int c = (int)bo[sl];
        {B_at("sl")} = {scratch_call};
    }}"""
            sparse_body = f"""            int x = {X_at("c")};
            int sl = (int)bs[c];
            int lc = (int)lf[c];
            if (lc >= 0) {{
                ulong b = (sl >= 0) ? {B_at("sl")} : 0UL;
                ulong _wval = {u_cast}x * (Uc[c]{homo_init_term} + b);
                Wi[lc] = _wval;
                {lv1_acc_stmt}
            }}"""
        elif has_owners:
            eager_b_init = f"    for (int sl = 0; sl < {nb}; sl++) {B_at('sl')} = 0UL;"
            sparse_body = f"""            int x = {X_at("c")};
            int sl = (int)bs[c];
            int lc = (int)lf[c];
            ulong b = 0UL;
            if (sl >= 0) {{
                b = {scratch_call};
                {B_at("sl")} = b;
            }}
            if (lc >= 0) {{
                ulong _wval = {u_cast}x * (Uc[c]{homo_init_term} + b);
                Wi[lc] = _wval;
                {lv1_acc_stmt}
            }}"""
        else:
            eager_b_init = ""
            sparse_body = f"""            int x = {X_at("c")};
            int lc = (int)lf[c];
            if (lc >= 0) {{
                ulong _wval = {u_cast}x * (Uc[c]{homo_init_term});
                Wi[lc] = _wval;
                {lv1_acc_stmt}
            }}"""

        if use_psum_reg:
            sparse_init_loop = f"""    {{
        ulong hs_ = psum;
        while (hs_ != 0UL) {{
            uint w = (uint)ctz(hs_);
            hs_ &= (hs_ - 1UL);
            ulong pw = {P_at("w")};
            while (pw != 0UL) {{
                uint bit = (uint)ctz(pw);
                pw &= (pw - 1UL);
                int c = (int)((w << 6) + bit);
{sparse_body}
            }}
        }}
    }}"""
        else:
            sparse_init_loop = f"""    for (int sw = 0; sw < {nsw}; sw++) {{
        ulong hs_ = {P_at(f"{nwords} + sw")};
        while (hs_ != 0UL) {{
            uint wb = (uint)ctz(hs_);
            hs_ &= (hs_ - 1UL);
            int w = (sw << 6) + (int)wb;
            ulong pw = {P_at("w")};
            while (pw != 0UL) {{
                uint bit = (uint)ctz(pw);
                pw &= (pw - 1UL);
                int c = (w << 6) + (int)bit;
{sparse_body}
            }}
        }}
    }}"""
        init_core_code = f"{p_build_code}\n{zero_w_code}\n{eager_b_init}\n{sparse_init_loop}"
        init_zc_line = f"    Wi[{nsl}] = {zc_lit};" + (f"\n    {w_tree_ptr}[{lv1_dst} + ({nsl} >> {bshift})] += {zc_lit};" if (nlev >= 1 and zc_val != 0) else "")
        if ngen > 0:
            init_gen_line = (
                f"    for (int gi_ = 0; gi_ < {ngen}; gi_++) {{\n"
                f"        ulong _gv = prop_fn((int)gq[gi_], {x_fn_args}, K, rp, ri);\n"
                f"        Wi[{nsl + 1} + gi_] = _gv;\n"
                + (f"        {w_tree_ptr}[{lv1_dst} + (({nsl + 1} + gi_) >> {bshift})] += _gv;\n" if nlev >= 1 else "")
                + "    }"
            )
        else:
            init_gen_line = ""
    else:
        init_core_code = f"""    for (int w = 0; w < {nwords + nsw}; w++) {P_at("w")} = 0UL;
    for (int c = 0; c < {ns}; c++) {{
{init_p_line}
    }}
    ulong psum = 0UL;
    for (int w = 0; w < {nwords}; w++) {{
        if ({P_at("w")} != 0UL) {{
            {P_at(f"{nwords} + (w >> 6)")} |= (1UL << (ulong)(w & 63));
            psum |= (1UL << (ulong)(w & 63));
        }}
    }}
    (void)psum;
    for (int c = 0; c < {ns}; c++) {{
{init_own_branch}
    }}"""
        init_zc_line = f"    Wi[{nsl}] = {zc_lit};"
        init_gen_line = f"    for (int gi_ = 0; gi_ < {ngen}; gi_++) Wi[{nsl + 1} + gi_] = prop_fn((int)gq[gi_], {x_fn_args}, K, rp, ri);" if ngen > 0 else ""

    out.append(f"""
kernel void k_init(
{x_init_param}
    device ulong* P [[buffer(1)]],
    device ulong* B [[buffer(2)]],
    device ulong* W [[buffer(3)]],
{wt_init_param}    {tbl_qual} uchar* tbl [[buffer({wt_init_tbl_idx})]],
{scl_param_init}    uint gid [[thread_position_in_grid]])
{{
    if (gid >= scl.tile_n) return;
    uint li = gid;
    long gi = (long)(scl.gid_base + gid);
    (void)gi;
{table_decls()}
{x_init_decl}{pb_ptr_decl}    device ulong* Wi = W + (long)li * {w0_stride}L;
{wt_init_ptr_decl}{init_core_code}
{init_zc_line}
{init_gen_line}
{chr(10).join(init_tree_lines)}
}}
""")

    # --- k_walk ---
    desc_lines = ["        int g = 0;"]
    for lv in range(nlev, 0, -1):
        is_leaf_lv = (lv == 1)
        ptr_nm = "Wi" if (is_leaf_lv or not use_split_w) else "WTi"
        lv_base_off = 0 if is_leaf_lv else ((off[lv - 1] - o1) if use_split_w else off[lv - 1])
        v4_ok = use_vec4_w if (is_leaf_lv or not use_split_w) else use_vec4_wt
        if v4_ok:
            base_expr = f"(g << {bshift})" if lv_base_off == 0 else f"({lv_base_off} + (g << {bshift}))"
            desc_lines.append(f"""        {{
            int base = {base_expr};
            int c = 0;
            while (true) {{
                ulong4 v4 = *(const device ulong4*)({ptr_nm} + base + c);
                ulong s01 = v4.x + v4.y;
                ulong s4 = s01 + v4.z + v4.w;
                if (r >= s4) {{ r -= s4; c += 4; continue; }}
                if (r >= s01) {{
                    r -= s01; c += 2;
                    if (r >= v4.z) {{ r -= v4.z; c += 1; }}
                }} else {{
                    if (r >= v4.x) {{ r -= v4.x; c += 1; }}
                }}
                break;
            }}
            g = (g << {bshift}) + c;
        }}""")
        else:
            base_expr = f"(g << {bshift})" if lv_base_off == 0 else f"({lv_base_off} + (g << {bshift}))"
            desc_lines.append(f"""        {{
            int base = {base_expr};
            int c = 0;
            ulong v = {ptr_nm}[base];
            while (r >= v) {{
                r -= v;
                c++;
                v = {ptr_nm}[base + c];
            }}
            g = (g << {bshift}) + c;
        }}""")

    if use_narrow:
        uni_sel = """                int lo = (int)su_ptr[leaf];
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
    else:
        uni_sel = """                int lo = (int)su_ptr[leaf];
                int hi = (int)su_ptr[leaf + 1] - 1;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (r2 < suC[mid]) hi = mid;
                    else lo = mid + 1;
                }
                if (r2 < suC[lo]) j = (int)su_q[lo];"""

    if has_homo:
        hx_setup = f"""                int xs = {X_at("leaf")};
                ulong xm = {u_cast}(xs - 1);
                ulong hx = Hc[leaf] * xm;"""
        hx_add = " + hx"
        homo_check = """                    if (r2 < hx) {
                        for (int e = (int)sh_ptr[leaf]; e < (int)sh_ptr[leaf + 1]; e++) {
                            ulong wq = sh_K[e] * xm;
                            if (r2 < wq) { j = (int)sh_q[e]; break; }
                            r2 -= wq;
                        }
                    } else {"""
        homo_sub = "r2 -= hx;"
        homo_close = "                    }"
    else:
        hx_setup = ""
        hx_add = ""
        homo_check = ""
        homo_sub = ""
        homo_close = ""

    if use_narrow:
        pair_inner_sel = """                                    int e_s = (int)prs[k];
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
    else:
        pair_inner_sel = """                                    for (int e = (int)prs[k]; e < (int)prs[k + 1]; e++) {
                                        ulong wq = rK[e] * xp;
                                        if (r2 < wq) { j = (int)rq[e]; break; }
                                        r2 -= wq;
                                    }"""

    if has_owners:
        if use_bit32:
            het_inner_m = f"""                            uint m_lo = (uint)m;
                            uint mk_lo = (uint)mk;
                            while (m_lo != 0u) {{
                                uint bit = ctz(m_lo);
                                uint bel32 = (m_lo - 1u) & ~m_lo;
                                m_lo &= (m_lo - 1u);
                                int pt = (int)((w << 6) + bit);
                                int k = ow_base + (int)popcount(mk_lo & bel32);
                                ulong xp = {u_cast}{X_at("pt")};
                                ulong wgt = pK[k] * xp;
                                if (r2 < wgt) {{
{pair_inner_sel}
                                    done = 1;
                                    break;
                                }}
                                r2 -= wgt;
                            }}
                            if (done == 0) {{
                                uint m_hi = (uint)(m >> 32);
                                if (m_hi != 0u) {{
                                    int ow_base_hi = ow_base + (int)popcount(mk_lo);
                                    uint mk_hi = (uint)(mk >> 32);
                                    while (m_hi != 0u) {{
                                        uint bit = 32u + ctz(m_hi);
                                        uint bel32 = (m_hi - 1u) & ~m_hi;
                                        m_hi &= (m_hi - 1u);
                                        int pt = (int)((w << 6) + bit);
                                        int k = ow_base_hi + (int)popcount(mk_hi & bel32);
                                        ulong xp = {u_cast}{X_at("pt")};
                                        ulong wgt = pK[k] * xp;
                                        if (r2 < wgt) {{
{pair_inner_sel}
                                            done = 1;
                                            break;
                                        }}
                                        r2 -= wgt;
                                    }}
                                }}
                            }}"""
        else:
            het_inner_m = f"""                            while (m != 0UL) {{
                                {bit_pop("m", "bit", "below")}
                                int pt = (int)((w << 6) + bit);
                                int k = ow_base + (int)popcount(mk & below);
                                ulong xp = {u_cast}{X_at("pt")};
                                ulong wgt = pK[k] * xp;
                                if (r2 < wgt) {{
{pair_inner_sel}
                                    done = 1;
                                    break;
                                }}
                                r2 -= wgt;
                            }}"""

        if use_psum_reg:
            het_scan_bm = f"""                        int done = 0;
                        ulong sb = os_b[leaf];
                        ulong hs = sb & psum;
                        int os_base = (int)os_r[leaf];
                        while (hs != 0UL && done == 0) {{
                            {bit_pop("hs", "w", "bel")}
                            int e0 = os_base + (int)popcount(sb & bel);
                            ulong mk = ow_m[e0];
                            ulong m = mk & {P_at("w")};
                            int ow_base = (int)ow_r[e0];
{het_inner_m}
                        }}"""
        else:
            het_scan_bm = f"""                        int done = 0;
                        for (int sw = 0; sw < {nsw} && done == 0; sw++) {{
                            ulong sb = os_b[leaf * {nsw} + sw];
                            ulong hs = sb & {P_at(f"{nwords} + sw")};
                            int os_base = (int)os_r[leaf * {nsw} + sw];
                            while (hs != 0UL && done == 0) {{
                                {bit_pop("hs", "wb", "bel")}
                                int w = (sw << 6) + (int)wb;
                                int e0 = os_base + (int)popcount(sb & bel);
                                ulong mk = ow_m[e0];
                                ulong m = mk & {P_at("w")};
                                int ow_base = (int)ow_r[e0];
{het_inner_m}
                            }}
                        }}"""

        if use_direct:
            het_scan = f"""                        int op0 = (int)op[leaf];
                        int op1 = (int)op[leaf + 1];
                        if (op1 - op0 <= 8) {{
                            for (int k = op0; k < op1; k++) {{
                                int xpt = {X_at("(int)pkp[k]")};
                                if (xpt > 0) {{
                                    ulong xp = {u_cast}xpt;
                                    ulong wgt = pK[k] * xp;
                                    if (r2 < wgt) {{
{pair_inner_sel}
                                        break;
                                    }}
                                    r2 -= wgt;
                                }}
                            }}
                        }} else {{
{het_scan_bm}
                        }}"""
        else:
            het_scan = het_scan_bm

        if nheavy > 0:
            het_block = f"""                        {homo_sub}
                        long hbase = (long)hb[leaf];
                        if (hbase >= 0) {{
                            int n0 = (int)op[leaf + 1] - (int)op[leaf];
                            int n1 = (n0 + 63) >> 6;
                            long c1 = 0;
                            int ok = 1;
                            if ((long)h2[leaf] >= 0) {{
                                int n2 = (n1 + 63) >> 6;
                                long b2 = hbase + (long)h2[leaf];
                                long c2 = 0;
                                ulong v = {B_at("b2")};
                                while (r2 >= v) {{
                                    r2 -= v; c2++;
                                    if (c2 >= n2) {{ ok = 0; break; }}
                                    v = {B_at("b2 + c2")};
                                }}
                                c1 = c2 << 6;
                            }}
                            if (ok) {{
                                long b1 = hbase + (long)h1[leaf];
                                ulong v = {B_at("b1 + c1")};
                                while (r2 >= v) {{
                                    r2 -= v; c1++;
                                    if (c1 >= n1) {{ ok = 0; break; }}
                                    v = {B_at("b1 + c1")};
                                }}
                            }}
                            long q = 0;
                            if (ok) {{
                                q = c1 << 6;
                                ulong v = {B_at("hbase + q")};
                                while (r2 >= v) {{
                                    r2 -= v; q++;
                                    if (q >= n0) {{ ok = 0; break; }}
                                    v = {B_at("hbase + q")};
                                }}
                            }}
                            if (ok) {{
                                int k = (int)op[leaf] + (int)q;
                                ulong xp = {u_cast}{X_at("(int)pkp[k]")};
                                for (int e = (int)prs[k]; e < (int)prs[k + 1]; e++) {{
                                    ulong wq = rK[e] * xp;
                                    if (r2 < wq) {{ j = (int)rq[e]; break; }}
                                    r2 -= wq;
                                }}
                            }}
                        }} else {{
{het_scan}
                        }}"""
        else:
            het_block = f"                        {homo_sub}\n{het_scan}"
    else:
        het_block = ""

    def read_b_slot(slot_var: str) -> str:
        if use_reg_b:
            if nb == 1:
                return "b_reg0"
            return f"(({slot_var} == 0) ? b_reg0 : b_reg1)"
        return B_at(slot_var)

    if has_owners:
        bv_setup = f"            int bl = (int)bs[leaf];\n            ulong bv = (bl >= 0) ? {read_b_slot('bl')} : 0UL;"
    else:
        bv_setup = "            ulong bv = 0UL;"

    z3_expr = "mix64(s)" if use_gc_one else "z3"
    species_sel_rest = f"""{bv_setup}
{hx_setup}
            ulong uval = Uc[leaf];
            ulong r2 = mulhi({z3_expr}, uval{hx_add} + bv);
            if (r2 < uval) {{
{uni_sel}
            }} else {{
                r2 -= uval;
{homo_check}
{het_block}
{homo_close}
            }}"""

    if use_gc_one:
        species_sel_inner = f"""            int leaf = (int)ls[g];
            int one_j = (int)gc_one[leaf];
            if (one_j >= 0) {{
                j = one_j;
            }} else {{
{species_sel_rest}
            }}"""
    else:
        species_sel_inner = f"""            int leaf = (int)ls[g];
{species_sel_rest}"""

    if nz == 0 and ngen == 0:
        sel_block = f"        int j = -1;\n        {{\n{species_sel_inner}\n        }}"
    else:
        if nz == 1:
            zero_branch = f"""        }} else if (g == {nsl}) {{
            j = (int)zq[0];"""
        elif nz > 1:
            zero_branch = f"""        }} else if (g == {nsl}) {{
            ulong r2 = mulhi({z3_expr}, {zc_lit});
            int lo = 0;
            int hi = {nz} - 1;
            while (lo < hi) {{
                int mid = (lo + hi) >> 1;
                if (r2 < zC[mid]) hi = mid;
                else lo = mid + 1;
            }}
            if (r2 < zC[lo]) j = (int)zq[lo];"""
        else:
            zero_branch = ""
        gen_branch = f"        }} else {{\n            j = (int)gq[g - {nsl + 1}];" if ngen > 0 else ""
        sel_block = f"        int j = -1;\n        if (g < {nsl}) {{\n{species_sel_inner}\n{zero_branch}\n{gen_branch}\n        }}"

    if nlev == 1:
        acc_decl = "        ulong droot = 0UL;"
        acc_args = "droot"
        acc_flush = ""
    elif nlev == 2:
        acc_decl = "        int p1 = -1; ulong a1 = 0UL; ulong droot = 0UL;"
        acc_args = "p1, a1, droot"
        acc_flush = f"        if (p1 >= 0) {w_tree_ptr}[{lv1_off} + p1] += a1;"
    elif nlev == 3:
        acc_decl = "        int p1 = -1; ulong a1 = 0UL; int p2 = -1; ulong a2 = 0UL; ulong droot = 0UL;"
        acc_args = "p1, a1, p2, a2, droot"
        acc_flush = (
            f"        if (p1 >= 0) push1_fn({w_tree_ptr}, p1, a1, p2, a2);\n"
            f"        if (p2 >= 0) {w_tree_ptr}[{lv2_off} + p2] += a2;"
        )
    else:
        acc_decl = "        int p1 = -1; ulong a1 = 0UL; int p2 = -1; ulong a2 = 0UL; int p3 = -1; ulong a3 = 0UL; ulong droot = 0UL;"
        acc_args = "p1, a1, p2, a2, p3, a3, droot"
        acc_flush = (
            f"        if (p1 >= 0) push1_fn({w_tree_ptr}, p1, a1, p2, a2, p3, a3);\n"
            f"        if (p2 >= 0) push2_fn({w_tree_ptr}, p2, a2, p3, a3);\n"
            f"        if (p3 >= 0) {w_tree_ptr}[{lv3_off} + p3] += a3;"
        )

    psum_toggle = (
        "                    psum ^= (1UL << (ulong)(w & 63));"
        if use_psum_reg else
        f"                    {P_at(f'{nwords} + (w >> 6)')} ^= (1UL << (ulong)(w & 63));"
    )
    need_opmask_reg = use_opmask and (not use_eager_b)
    n_omw = ((nown + 63) >> 6) if use_obmap else 0
    if need_opmask_reg:
        opmask_toggle = "\n                int ob_f = (int)bs[c];\n                if (ob_f >= 0) opmask ^= (1UL << (uint)ob_f);"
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
        opmask_toggle = f"\n                int ob_f = (int)bs[c];\n                if (ob_f >= 0) {obm_sw}"
    else:
        opmask_toggle = ""

    if pack_siv:
        load_c_dv_u = "_Stoich st_ = siv[p];\n            int c = (int)st_.s;\n            int dv = (int)st_.v;"
        load_c_dv_p = "_Stoich st_ = siv[p];\n            int c = (int)st_.s;\n            int dv = (int)st_.v;"
        load_c_only_p = "int c = (int)siv[p].s;"
        check_si_p2 = "(int)siv[p2_].s"
        check_sv_p2 = "(int)siv[p2_].v"
        check_sv_p = "(int)siv[p].v"
    else:
        load_c_dv_u = "int c = (int)si[p];\n            int dv = (int)sv[p];"
        load_c_dv_p = "int c = (int)si[p];\n            int dv = (int)sv[p];"
        load_c_only_p = "int c = (int)si[p];"
        check_si_p2 = "(int)si[p2_]"
        check_sv_p2 = "(int)sv[p2_]"
        check_sv_p = "(int)sv[p]"

    if use_chg_cache:
        fire_block = f"""        int p_start = sp[j];
        int p_end = sp[j + 1];
        int nchg = p_end - p_start;
        int chg_c[{max_chg}];
        int chg_dv[{max_chg}];
        int chg_after[{max_chg}];
        uchar chg_app[{max_chg}];
        for (int u = 0; u < nchg; u++) {{
            int p = p_start + u;
            {load_c_dv_u}
            int before = {X_at("c")};
            int after = before + dv;
            {X_at("c")} = after;
            chg_c[u] = c;
            chg_dv[u] = dv;
            chg_after[u] = after;
            chg_app[u] = (before == 0 && after > 0) ? 1 : 0;
            if ((before == 0) != (after == 0)) {{{opmask_toggle}
                int w = c >> 6;
                ulong pold = {P_at("w")};
                ulong pnew = pold ^ (1UL << (ulong)(c & 63));
                {P_at("w")} = pnew;
                if ((pold == 0UL) != (pnew == 0UL)) {{
{psum_toggle}
                }}
            }}
        }}"""
        chg_loop_hdr = "        for (int u = 0; u < nchg; u++) {\n            int c = chg_c[u];\n            int dv = chg_dv[u];"
        chg_check = """                        int chg = 0;
                        int app = 0;
                        for (int u2 = 0; u2 < nchg; u2++) {
                            if (chg_c[u2] == o) {
                                chg = 1;
                                app = (int)chg_app[u2];
                                break;
                            }
                        }"""
        own_loop_hdr = "        for (int u = 0; u < nchg; u++) {\n            int c = chg_c[u];"
        own_new_expr = "chg_after[u]"
        own_app_expr = "chg_app[u]"
    else:
        fire_block = f"""        int p_start = sp[j];
        int p_end = sp[j + 1];
        for (int p = p_start; p < p_end; p++) {{
            {load_c_dv_p}
            int before = {X_at("c")};
            int after = before + dv;
            {X_at("c")} = after;
            if ((before == 0) != (after == 0)) {{{opmask_toggle}
                int w = c >> 6;
                ulong pold = {P_at("w")};
                ulong pnew = pold ^ (1UL << (ulong)(c & 63));
                {P_at("w")} = pnew;
                if ((pold == 0UL) != (pnew == 0UL)) {{
{psum_toggle}
                }}
            }}
        }}"""
        chg_loop_hdr = f"        for (int p = p_start; p < p_end; p++) {{\n            {load_c_dv_p}"
        chg_check = f"""                        int chg = 0;
                        int app = 0;
                        for (int p2_ = p_start; p2_ < p_end; p2_++) {{
                            if ({check_si_p2} == o) {{
                                chg = 1;
                                if (({X_at("o")} - {check_sv_p2}) == 0) app = 1;
                            }}
                        }}"""
        own_loop_hdr = f"        for (int p = p_start; p < p_end; p++) {{\n            {load_c_only_p}"
        own_new_expr = X_at("c")
        own_app_expr = f"(v_new - {check_sv_p}) == 0"

    heavy_prt_upd = ""
    if nheavy > 0:
        heavy_prt_upd = f"""                        long hbase = (long)hb[o];
                        if (hbase >= 0) {{
                            long q = (long)tq[k] - (long)op[o];
                            long q1 = hbase + (long)h1[o] + (q >> 6);
                            if (dv > 0) {{ {B_at("hbase + q")} += dB; {B_at("q1")} += dB; }}
                            else {{ {B_at("hbase + q")} -= dB; {B_at("q1")} -= dB; }}
                            if ((long)h2[o] >= 0) {{
                                long q2 = hbase + (long)h2[o] + (q >> 12);
                                if (dv > 0) {B_at("q2")} += dB;
                                else {B_at("q2")} -= dB;
                            }}
                        }}"""

    if use_reg_b:
        if nb == 1:
            reg_b_upd = "                    if (dv > 0) b_reg0 += dB; else b_reg0 -= dB;"
        else:
            reg_b_upd = (
                "                    if (ob == 0) { if (dv > 0) b_reg0 += dB; else b_reg0 -= dB; }\n"
                "                    else { if (dv > 0) b_reg1 += dB; else b_reg1 -= dB; }"
            )
    else:
        reg_b_upd = f"""                    if (dv > 0) {B_at("ob")} += dB;
                    else {B_at("ob")} -= dB;"""

    if has_owners:
        if use_opmask and use_eager_b:
            def eager_b_add(ob_expr: str, dB_expr: str) -> str:
                if use_reg_b:
                    if nb == 1:
                        return f"b_reg0 += {dB_expr};"
                    return f"if ({ob_expr} == 0u) b_reg0 += {dB_expr}; else b_reg1 += {dB_expr};"
                return f"{B_at(ob_expr)} += {dB_expr};"
            prt_loop = f"""        {{
            ulong rm = ru_mask[j];
            if (rm != 0UL) {{
                int de = (int)ru_ptr[j];
                while (rm != 0UL) {{
                    uint ob = (uint)ctz(rm);
                    rm &= (rm - 1UL);
                    ulong dB = ru_delta[de++];
                    {eager_b_add("ob", "dB")}
                    int o = (int)bo[ob];
                    int xo = {X_at("o")};
                    if (xo > 0) {{
                        int ol = (int)bo_lf[ob];
                        addleaf_fn({w_tree_arg}, ol, {u_cast}xo * dB, {acc_args});
                    }}
                }}
            }}
            for (int de = (int)rc_ptr[j]; de < (int)rc_ptr[j + 1]; de++) {{
                uint ob = (uint)rc_ob[de];
                ulong dB = rc_delta[de];
                {eager_b_add("ob", "dB")}
            }}
        }}"""
        elif use_opmask:
            if use_bit32:
                ru_hit_loop = f"""            int ru_base = (int)ru_ptr[j];
            uint h_lo = (uint)hit;
            uint rm_lo = (uint)rm;
            while (h_lo != 0u) {{
                uint ob = ctz(h_lo);
                uint bel32 = (h_lo - 1u) & ~h_lo;
                h_lo &= (h_lo - 1u);
                int de = ru_base + (int)popcount(rm_lo & bel32);
                ulong dB = ru_delta[de];
                {B_at("ob")} += dB;
                int o = (int)bo[ob];
                int ol = (int)bo_lf[ob];
                ulong dG = {u_cast}{X_at("o")} * dB;
                addleaf_fn({w_tree_arg}, ol, dG, {acc_args});
            }}
            uint h_hi = (uint)(hit >> 32);
            if (h_hi != 0u) {{
                int ru_base_hi = ru_base + (int)popcount(rm_lo);
                uint rm_hi = (uint)(rm >> 32);
                while (h_hi != 0u) {{
                    uint ob = 32u + ctz(h_hi);
                    uint bel32 = (h_hi - 1u) & ~h_hi;
                    h_hi &= (h_hi - 1u);
                    int de = ru_base_hi + (int)popcount(rm_hi & bel32);
                    ulong dB = ru_delta[de];
                    {B_at("ob")} += dB;
                    int o = (int)bo[ob];
                    int ol = (int)bo_lf[ob];
                    ulong dG = {u_cast}{X_at("o")} * dB;
                    addleaf_fn({w_tree_arg}, ol, dG, {acc_args});
                }}
            }}"""
            else:
                ru_hit_loop = f"""            int ru_base = (int)ru_ptr[j];
            while (hit != 0UL) {{
                {bit_pop("hit", "ob", "bel")}
                int de = ru_base + (int)popcount(rm & bel);
                ulong dB = ru_delta[de];
                {B_at("ob")} += dB;
                int o = (int)bo[ob];
                int ol = (int)bo_lf[ob];
                ulong dG = {u_cast}{X_at("o")} * dB;
                addleaf_fn({w_tree_arg}, ol, dG, {acc_args});
            }}"""
            prt_loop = f"""        {{
            ulong rm = ru_mask[j];
            ulong hit = rm & opmask;
            if (hit != 0UL) {{
{ru_hit_loop}
            }}
            for (int de = (int)rc_ptr[j]; de < (int)rc_ptr[j + 1]; de++) {{
                uint ob = (uint)rc_ob[de];
                if ((opmask & (1UL << ob)) == 0UL) continue;
                int o = (int)bo[ob];
                if ({X_at("o")} == (int)rc_odv[de]) continue;
                {B_at("ob")} += rc_delta[de];
            }}
        }}"""
        elif use_obmap:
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
{chg_check}
                        if (app) continue;
                        int k = po_base + (int)popcount(mk{ow} & bel{ow});
                        ulong dB = tK[k] * mag;
                        if (dv > 0) {B_at("ob")} += dB;
                        else {B_at("ob")} -= dB;
                        if (chg == 0) {{
                            int ol = (int)bo_lf[ob];
                            ulong dG = {u_cast}{X_at("o")} * dB;
                            ulong delta = (dv > 0) ? dG : (0UL - dG);
                            addleaf_fn({w_tree_arg}, ol, delta, {acc_args});
                        }}
                    }}
                }}""")
            prt_loop = f"""{chg_loop_hdr}
{mk_decls}
            if (({any_m}) != 0UL) {{
                ulong mag = (dv > 0) ? {u_cast}dv : {u_cast}(-dv);
{chr(10).join(ow_blocks)}
            }}
        }}"""
        elif use_eager_b:
            prt_loop = f"""{chg_loop_hdr}
            ulong mag = (dv > 0) ? {u_cast}dv : {u_cast}(-dv);
            ulong sb = ps_b[c];
            ulong hs = sb;
            int ps_base = (int)ps_r[c];
            while (hs != 0UL) {{
                {bit_pop("hs", "w", "bel")}
                int e0 = ps_base + (int)popcount(sb & bel);
                ulong mk = pw_m[e0];
                ulong m = mk;
                int pw_base = (int)pw_r[e0];
                while (m != 0UL) {{
                    {bit_pop("m", "bit", "below")}
                    int o = (int)((w << 6) + bit);
                    int k = pw_base + (int)popcount(mk & below);
                    ulong dB = tK[k] * mag;
                    int ob = (int)bs[o];
{reg_b_upd}
                    int xo = {X_at("o")};
                    if (xo > 0) {{
{chg_check}
                        if (chg == 0) {{
                            int ol = (int)lf[o];
                            ulong dG = {u_cast}xo * dB;
                            ulong delta = (dv > 0) ? dG : (0UL - dG);
                            addleaf_fn({w_tree_arg}, ol, delta, {acc_args});
                        }}
                    }}
                }}
            }}
        }}"""
        elif use_psum_reg:
            prt_loop = f"""{chg_loop_hdr}
            ulong sb = ps_b[c];
            ulong hs = sb & psum;
            if (hs != 0UL) {{
                ulong mag = (dv > 0) ? {u_cast}dv : {u_cast}(-dv);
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
{chg_check}
                            if (app) continue;
                            ulong dB = tK[k] * mag;
                            int ob = (int)bs[o];
                            if (dv > 0) {B_at("ob")} += dB;
                            else {B_at("ob")} -= dB;{heavy_prt_upd}
                            if (chg == 0) {{
                                int ol = (int)lf[o];
                                ulong dG = {u_cast}{X_at("o")} * dB;
                                ulong delta = (dv > 0) ? dG : (0UL - dG);
                                addleaf_fn({w_tree_arg}, ol, delta, {acc_args});
                            }}
                        }}
                    }}
                }}
            }}
        }}"""
        else:
            prt_loop = f"""{chg_loop_hdr}
            ulong mag = (dv > 0) ? {u_cast}dv : {u_cast}(-dv);
            for (int sw = 0; sw < {nsw}; sw++) {{
                ulong sb = ps_b[c * {nsw} + sw];
                ulong hs = sb & {P_at(f"{nwords} + sw")};
                int ps_base = (int)ps_r[c * {nsw} + sw];
                while (hs != 0UL) {{
                    {bit_pop("hs", "wb", "bel")}
                    int w = (sw << 6) + (int)wb;
                    int e0 = ps_base + (int)popcount(sb & bel);
                    ulong mk = pw_m[e0];
                    ulong m = mk & {P_at("w")};
                    int pw_base = (int)pw_r[e0];
                    while (m != 0UL) {{
                        {bit_pop("m", "bit", "below")}
                        int o = (w << 6) + (int)bit;
                        int k = pw_base + (int)popcount(mk & below);
{chg_check}
                        if (app) continue;
                        ulong dB = tK[k] * mag;
                        int ob = (int)bs[o];
                        if (dv > 0) {B_at("ob")} += dB;
                        else {B_at("ob")} -= dB;{heavy_prt_upd}
                        if (chg == 0) {{
                            int ol = (int)lf[o];
                            ulong dG = {u_cast}{X_at("o")} * dB;
                            ulong delta = (dv > 0) ? dG : (0UL - dG);
                            addleaf_fn({w_tree_arg}, ol, delta, {acc_args});
                        }}
                    }}
                }}
            }}
        }}"""
    else:
        prt_loop = ""

    if has_owners:
        if use_eager_b:
            own_bv = f"""                    int sl = (int)bs[c];
                    ulong bv = (sl >= 0) ? {read_b_slot('sl')} : 0UL;"""
        else:
            own_bv = f"""                    int sl = (int)bs[c];
                    ulong bv = 0UL;
                    if (sl >= 0) {{
                        if ({own_app_expr}) {{
                            bv = {scratch_call};
                            {B_at("sl")} = bv;
                        }} else {{
                            bv = {B_at("sl")};
                        }}
                    }}"""
    else:
        own_bv = "                    ulong bv = 0UL;"

    own_homo_term = f" + Hc[c] * {u_cast}(v_new - 1)" if has_homo else ""
    gen_upd = (
        f"""            for (int e = (int)sg_ptr[c]; e < (int)sg_ptr[c + 1]; e++) {{
                int gi_ = (int)sg_idx[e];
                ulong a = prop_fn((int)gq[gi_], {x_fn_args}, K, rp, ri);
                setleaf_fn({w_tree_arg}, {nsl + 1} + gi_, a, {acc_args});
            }}"""
        if ngen > 0 else ""
    )

    own_loop = f"""{own_loop_hdr}
            int lc = (int)lf[c];
            if (lc >= 0) {{
                int v_new = {own_new_expr};
                ulong a = 0UL;
                if (v_new > 0) {{
{own_bv}
                    a = {u_cast}v_new * (Uc[c]{own_homo_term} + bv);
                }}
                setleaf_fn({w_tree_arg}, lc, a, {acc_args});
            }}
{gen_upd}
        }}"""

    psum_load = f"    ulong psum = {P_at(str(nwords))};" if use_psum_reg else ""
    psum_store = f"    {P_at(str(nwords))} = psum;" if use_psum_reg else ""

    if use_reg_b:
        reg_b_load = f"    ulong b_reg0 = {B_at('0')};" + (f"\n    ulong b_reg1 = {B_at('1')};" if nb == 2 else "")
        reg_b_store = f"    {B_at('0')} = b_reg0;" + (f"\n    {B_at('1')} = b_reg1;" if nb == 2 else "")
    else:
        reg_b_load = ""
        reg_b_store = ""

    top_idx = (off[nlev] - o1) if use_split_w else off[nlev]

    if clock_mode != "libm" and use_agx:
        wait_step = f"""        float rawE = _nlog_rawE((uint)(z1 >> 40UL));
        float tot_f = _u64_to_f32_lt62(tot);
        float _clkt;
        if (scl.clkscale_eff > 0.0f) {{
            _clkt = (rawE / tot_f) * scl.clkscale_eff;
        }} else {{
            _clkt = ((rawE * 9.313225746154785e-10f) / (tot_f * {invs_lit})) * scl.clkscale;
        }}
        t += _f32_clock_ticks(_clkt);"""
    else:
        wait_step = f"""        float _clkt = ((nlog_fn(z1 >> 40UL) / (((float)tot) * {invs_lit})) * scl.clkscale);
        t += (long)(((_clkt < 4.611686018427388e+18f) ? _clkt : 4.611686018427388e+18f) + 0.5f);"""

    cnt_check = "if (FC_DO_COUNT != 0L)" if use_const else "if (scl.do_count != 0u)"

    wt_walk_param = "    device ulong* WT [[buffer(4)]],\n" if use_split_w else ""
    b_shift = 1 if use_split_w else 0
    scl_param_walk = (
        f"    constant _SpeciesScalars& scl [[buffer({9 + b_shift})]],\n"
        if use_const else
        f"    const device _SpeciesScalars& scl [[buffer({9 + b_shift})]],\n"
    )

    x_walk_param = "    device int* XT [[buffer(0)]]," if use_soa_x else "    device int* X [[buffer(0)]],"
    x_walk_decl = "" if use_soa_x else f"    device int* Xi = X + gi * {ns}L;\n"

    if need_opmask_reg:
        opmask_load = (
            f"    ulong opmask = 0UL;\n"
            f"    for (int _ob = 0; _ob < {nown}; _ob++) {{\n"
            f"        if ({X_at('(int)bo[_ob]')} > 0) opmask |= (1UL << (uint)_ob);\n"
            f"    }}"
        )
    elif use_obmap:
        ld_lines = [f"    ulong opm{ow} = 0UL;" for ow in range(n_omw)]
        for ow in range(n_omw):
            lo_b = ow * 64
            hi_b = min(nown, (ow + 1) * 64)
            ld_lines.append(
                f"    for (int _ob = {lo_b}; _ob < {hi_b}; _ob++) {{\n"
                f"        if ({X_at('(int)bo[_ob]')} > 0) opm{ow} |= (1UL << (uint)(_ob - {lo_b}));\n"
                f"    }}"
            )
        opmask_load = "\n".join(ld_lines)
    else:
        opmask_load = ""

    _walk_inner_step = f"""        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{
            ev = -1099511627776L;
            break;
        }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z1 = mix64(s);
{wait_step}
        if (t > tauticks) break;
        s += 0x9E3779B97F4A7C15UL;
        ulong r = mulhi(mix64(s), tot);
{chr(10).join(desc_lines)}
        s += 0x9E3779B97F4A7C15UL;
        {"ulong z3 = mix64(s);" if not use_gc_one else ""}
{sel_block}
        if (j < 0) {{
            ev = -2199023255552L;
            break;
        }}
{fire_block}
{acc_decl}
{prt_loop}
{own_loop}
{acc_flush}
        tot += droot;
        {cnt_check} CNT[gi * {max(m.nr, 1)}L + (long)j] += 1;
        ev++;"""

    out.append(f"""
kernel void k_walk(
{x_walk_param}
    device ulong* P [[buffer(1)]],
    device ulong* B [[buffer(2)]],
    device ulong* W [[buffer(3)]],
{wt_walk_param}    device ulong* S [[buffer({4 + b_shift})]],
    device long* EV [[buffer({5 + b_shift})]],
    device ulong* MX [[buffer({6 + b_shift})]],
    device int* CNT [[buffer({7 + b_shift})]],
    {tbl_qual} uchar* tbl [[buffer({8 + b_shift})]],
{scl_param_walk}    uint gid [[thread_position_in_grid]])
{{
    if (gid >= scl.tile_n) return;
    uint li = gid;
    long gi = (long)(scl.gid_base + gid);
    long tauticks = scl.tauticks;
{table_decls()}
{x_walk_decl}{pb_ptr_decl}    device ulong* Wi = W + (long)li * {w0_stride}L;
{wt_init_ptr_decl}    ulong s = S[gi];
    long t = 0L;
    long ev = 0L;
    ulong mx = 0UL;
    ulong tot = {w_tree_ptr}[{top_idx}];
{psum_load}
{reg_b_load}
{opmask_load}
    while (true) {{
{_walk_inner_step}
    }}
    {w_tree_ptr}[{top_idx}] = tot;
{psum_store}
{reg_b_store}
    S[gi] = s;
    EV[gi] += ev;
    if (mx > MX[gi]) MX[gi] = mx;
}}

kernel void k_walk_ord(
{x_walk_param}
    device ulong* P [[buffer(1)]],
    device ulong* B [[buffer(2)]],
    device ulong* W [[buffer(3)]],
{wt_walk_param}    device ulong* S [[buffer({4 + b_shift})]],
    device long* EV [[buffer({5 + b_shift})]],
    device ulong* MX [[buffer({6 + b_shift})]],
    device int* CNT [[buffer({7 + b_shift})]],
    {tbl_qual} uchar* tbl [[buffer({8 + b_shift})]],
{scl_param_walk}    const device uint* ORD [[buffer({10 + b_shift})]],
    uint gid [[thread_position_in_grid]])
{{
    if (gid >= scl.tile_n) return;
    uint li = ORD[gid];
    long gi = (long)(scl.gid_base + li);
    long tauticks = scl.tauticks;
{table_decls()}
{x_walk_decl}{pb_ptr_decl}    device ulong* Wi = W + (long)li * {w0_stride}L;
{wt_init_ptr_decl}    ulong s = S[gi];
    long t = 0L;
    long ev = 0L;
    ulong mx = 0UL;
    ulong tot = {w_tree_ptr}[{top_idx}];
{psum_load}
{reg_b_load}
{opmask_load}
    while (true) {{
{_walk_inner_step}
    }}
    {w_tree_ptr}[{top_idx}] = tot;
{psum_store}
{reg_b_store}
    S[gi] = s;
    EV[gi] += ev;
    if (mx > MX[gi]) MX[gi] = mx;
}}
""")

    # Persistent active-lane refill kernel (opt-in schedule="refill", with optional GPU sort ORD)
    rf_step = _walk_inner_step.replace("if (tot == 0UL) break;", "if (tot == 0UL) { _rf_done = true; break; }")
    rf_step = rf_step.replace("ev = -1099511627776L;\n            break;", "ev = -1099511627776L;\n            _rf_done = true; break;")
    rf_step = rf_step.replace("if (t > tauticks) break;", "if (t > tauticks) { _rf_done = true; break; }")
    rf_step = rf_step.replace("ev = -2199023255552L;\n            break;", "ev = -2199023255552L;\n            _rf_done = true; break;")
    rf_x_decl = "" if use_soa_x else "    device int* Xi = nullptr;\n"
    rf_x_set = "" if use_soa_x else f"                    Xi = X + gi * {ns}L;\n"
    rf_pb_decl = (
        pb_stride_decl
        if use_split_pb else
        f"{pb_stride_decl}    device ulong* Pi = nullptr;\n    device ulong* Bi = nullptr;\n"
    )
    rf_pb_set = (
        "" if use_split_pb else
        f"                    Pi = P + (long)li * {nwords + nsw}L;\n                    Bi = B + (long)li * {nb}L;\n"
    )
    rf_wt_decl = "    device ulong* WTi = nullptr;\n" if use_split_w else ""
    rf_wt_set = f"                    WTi = WT + (long)li * {wt_stride}L;\n" if use_split_w else ""
    rf_psum_decl = "    ulong psum = 0UL;\n" if use_psum_reg else ""
    rf_psum_set = f"                    psum = {P_at(str(nwords))};\n" if use_psum_reg else ""
    rf_reg_b_decl = (f"    ulong b_reg0 = 0UL;" + (" ulong b_reg1 = 0UL;" if nb == 2 else "") + "\n") if use_reg_b else ""
    rf_reg_b_set = (f"                    b_reg0 = {B_at('0')};\n" + (f"                    b_reg1 = {B_at('1')};\n" if nb == 2 else "")) if use_reg_b else ""
    if need_opmask_reg:
        rf_opmask_decl = "    ulong opmask = 0UL;\n"
        rf_opmask_set = (
            f"                    opmask = 0UL;\n"
            f"                    for (int _ob = 0; _ob < {nown}; _ob++) {{\n"
            f"                        if ({X_at('(int)bo[_ob]')} > 0) opmask |= (1UL << (uint)_ob);\n"
            f"                    }}\n"
        )
    elif use_obmap:
        rf_opmask_decl = "    " + " ".join(f"ulong opm{ow} = 0UL;" for ow in range(n_omw)) + "\n"
        st_lines = [f"                    opm{ow} = 0UL;" for ow in range(n_omw)]
        for ow in range(n_omw):
            lo_b = ow * 64
            hi_b = min(nown, (ow + 1) * 64)
            st_lines.append(
                f"                    for (int _ob = {lo_b}; _ob < {hi_b}; _ob++) {{\n"
                f"                        if ({X_at('(int)bo[_ob]')} > 0) opm{ow} |= (1UL << (uint)(_ob - {lo_b}));\n"
                f"                    }}"
            )
        rf_opmask_set = "\n".join(st_lines) + "\n"
    else:
        rf_opmask_decl = ""
        rf_opmask_set = ""

    out.append(f"""
kernel void k_walk_refill(
{x_walk_param}
    device ulong* P [[buffer(1)]],
    device ulong* B [[buffer(2)]],
    device ulong* W [[buffer(3)]],
{wt_walk_param}    device ulong* S [[buffer({4 + b_shift})]],
    device long* EV [[buffer({5 + b_shift})]],
    device ulong* MX [[buffer({6 + b_shift})]],
    device int* CNT [[buffer({7 + b_shift})]],
    {tbl_qual} uchar* tbl [[buffer({8 + b_shift})]],
{scl_param_walk}    device atomic_uint* CTR [[buffer({10 + b_shift})]],
    const device uint* ORD [[buffer({11 + b_shift})]],
    uint _lane [[thread_index_in_simdgroup]])
{{
    (void)_lane;
    uint tile_n = scl.tile_n;
    long tauticks = scl.tauticks;
    int rf_K = (int)atomic_load_explicit(CTR + 1, memory_order_relaxed);
    if (rf_K <= 0) rf_K = 64;
    uint use_ord = atomic_load_explicit(CTR + 2, memory_order_relaxed);
{table_decls()}
{rf_x_decl}{rf_pb_decl}    device ulong* Wi = nullptr;
{rf_wt_decl}{rf_psum_decl}{rf_reg_b_decl}{rf_opmask_decl}    uint li = 0u;
    long gi = 0L;
    ulong s = 0UL, mx = 0UL, tot = 0UL;
    long t = 0L, ev = 0L;
    bool _rf_active = false;
    bool _rf_exhausted = false;
    while (true) {{
        uint _need = (!_rf_active && !_rf_exhausted) ? 1u : 0u;
        uint _nneed = simd_sum(_need);
        if (_nneed > 0u) {{
            uint _off = simd_prefix_exclusive_sum(_need);
            uint _base = 0u;
            if (simd_is_first()) {{
                _base = atomic_fetch_add_explicit(CTR, _nneed, memory_order_relaxed);
            }}
            _base = simd_broadcast_first(_base);
            if (_need != 0u) {{
                uint _cand = _base + _off;
                if (_cand < tile_n) {{
                    li = use_ord ? ORD[_cand] : _cand;
                    gi = (long)(scl.gid_base + li);
{rf_x_set}{rf_pb_set}                    Wi = W + (long)li * {w0_stride}L;
{rf_wt_set}                    s = S[gi];
                    t = 0L; ev = 0L; mx = 0UL;
                    tot = {w_tree_ptr}[{top_idx}];
{rf_psum_set}{rf_reg_b_set}{rf_opmask_set}                    _rf_active = true;
                }} else {{
                    _rf_exhausted = true;
                }}
            }}
        }}
        if (!simd_any(_rf_active)) break;
        if (_rf_active) {{
            bool _rf_done = false;
            for (int _rf_s = 0; _rf_s < rf_K; ++_rf_s) {{
{rf_step}
            }}
            if (_rf_done) {{
                {w_tree_ptr}[{top_idx}] = tot;
{psum_store}
{reg_b_store}
                S[gi] = s;
                EV[gi] += ev;
                if (mx > MX[gi]) MX[gi] = mx;
                _rf_active = false;
            }}
        }}
    }}
}}
""")
    return "\n".join(out)


def _compute_clkscale_eff(clkscale: float, invs: float) -> float:
    """Compute exact power-of-2 combined float32 clkscale * 2^-30 / invs, or 0.0 if out of normal range."""
    with np.errstate(over="ignore", under="ignore"):
        val64 = float(clkscale) * (2.0 ** -30) / float(invs)
        val32 = float(np.float32(val64))
    tiny32 = float(np.finfo(np.float32).tiny)
    if np.isfinite(val32) and val32 >= tiny32 and val32 == val64:
        return val32
    return 0.0


class _MetalSpeciesPair(GpuKernelPair):
    """Specialized Metal kernel pair for GpuEngine3 with AGX math, split_pb, constant tbl, and SLC tiling."""

    _SCAL_PACK = struct.Struct("<qffIIII")

    def __init__(self, backend, L, static_names: list[str], w0_stride: int, wt_stride: int,
                 eager_b: bool, clock_mode: str, nlog_c: np.ndarray, nlog_n: np.ndarray,
                 opts: frozenset[str], scale_bits: int):
        self.opts = opts
        self.use_const = "const" in opts
        self.use_split_pb = "split_pb" in opts
        self.use_split_w = self.use_split_pb and (L.nlev >= 2)
        use_eager = bool(eager_b) and (L.nheavy == 0) and (len(L.bo) > 0) and (L.nsw == 1)
        self.use_soa_x = ("soa_x" in opts) and (
            ((not use_eager) and (len(L.bo) > 4)) or (("soa_x_all" in opts) and (L.ns >= 128))
        )
        self.w0_stride = w0_stride
        self.wt_stride = wt_stride
        self.w_stride = w0_stride  # compatibility attribute
        self.eager_b = eager_b
        self.invs = float(np.float32(2.0 ** -scale_bits))
        self.L = L

        has_homo = bool(L.Hc.any())
        has_owners = len(L.bo) > 0
        blob, self.t_off, tbl_types, pack_siv, use_opmask, use_obmap, use_gc_one = _build_table_blob(
            L, static_names, opts, has_homo, has_owners, use_eager
        )
        self.use_opmask = use_opmask
        self.use_obmap = use_obmap
        self.use_gc_one = use_gc_one
        self.tbl_bytes = len(blob)
        self.tbl = backend.to_device(np.frombuffer(blob, np.uint8))

        if not self.use_const:
            self.scal_buf = backend.to_device(np.zeros(self._SCAL_PACK.size, np.uint8))
            self._scalar_view = self.scal_buf._mapped_view()
        else:
            self.scal_buf = None
            self._scalar_view = None
        self._launch_lock = threading.RLock()

        msl = _emit_species_msl(
            L, self.t_off, tbl_types, pack_siv, w0_stride, wt_stride,
            eager_b, clock_mode, nlog_c, nlog_n, opts, self.invs, int(L.Zc),
            use_opmask=use_opmask, use_obmap=use_obmap, use_gc_one=use_gc_one,
        )
        self._msl = msl

        scl_kind = "bytes" if self.use_const else "array"
        x_buf_name = "XT" if self.use_soa_x else "X"
        init_order = [x_buf_name, "P", "B", "W"]
        init_sig = [
            (x_buf_name, "array", "int", "i"), ("P", "array", "ulong", "Q"),
            ("B", "array", "ulong", "Q"), ("W", "array", "ulong", "Q"),
        ]
        if self.use_split_w:
            init_order.append("WT")
            init_sig.append(("WT", "array", "ulong", "Q"))
        init_sig += [("tbl", "array", "uchar", "B"), ("scl", scl_kind, "uchar", "B")]
        self._init_order = init_order

        walk_order = [x_buf_name, "P", "B", "W"]
        walk_sig = [
            (x_buf_name, "array", "int", "i"), ("P", "array", "ulong", "Q"),
            ("B", "array", "ulong", "Q"), ("W", "array", "ulong", "Q"),
        ]
        if self.use_split_w:
            walk_order.append("WT")
            walk_sig.append(("WT", "array", "ulong", "Q"))
        walk_order += ["S", "EV", "MX", "CNT"]
        walk_sig += [
            ("S", "array", "ulong", "Q"), ("EV", "array", "long", "q"),
            ("MX", "array", "ulong", "Q"), ("CNT", "array", "int", "i"),
            ("tbl", "array", "uchar", "B"), ("scl", scl_kind, "uchar", "B"),
        ]
        self._walk_order = walk_order
        self._walk_sig = walk_sig
        self._sort_ws = None
        self._k_walk_ord_cache = {}
        self._k_walk_refill_cache = {}

        self.k_init = _metal.MetalKernel(msl, "k_init", init_sig)
        if self.use_soa_x:
            tr_sig = [("X", "array", "int", "i"), ("XT", "array", "int", "i"), ("scl", scl_kind, "uchar", "B")]
            self.k_load_x = _metal.MetalKernel(msl, "k_load_x", tr_sig)
            self.k_store_x = _metal.MetalKernel(msl, "k_store_x", tr_sig)
        else:
            self.k_load_x = None
            self.k_store_x = None
        if self.use_const:
            self.k_walk_nocnt = _metal.MetalKernel(msl, "k_walk", walk_sig, function_constants=((0, 0),))
            self.k_walk_cnt = _metal.MetalKernel(msl, "k_walk", walk_sig, function_constants=((0, 1),))
            self.k_walk = self.k_walk_nocnt
        else:
            self.k_walk = _metal.MetalKernel(msl, "k_walk", walk_sig)
            self.k_walk_nocnt = self.k_walk
            self.k_walk_cnt = self.k_walk

    def bytes_per_walker(self) -> int:
        L = self.L
        w_bytes = (self.w0_stride + (self.wt_stride if self.use_split_w else 0)) * 8
        xt_bytes = L.ns * 4 if self.use_soa_x else 0
        return L.ns * 4 + xt_bytes + (L.nwords + L.nsw) * 8 + L.nb * 8 + w_bytes + 32

    def tile_size_for(self, n: int) -> int:
        return _choose_tile_n(n, self.bytes_per_walker(), self.opts)

    def scratch_shapes(self, n: int) -> dict[str, tuple[tuple[int, ...], int]]:
        """Return (shape, scratch_n, pb_stride) for P, B, W, WT, XT allocation."""
        L = self.L
        scratch_n = self.tile_size_for(n)
        pb_stride = _align32(scratch_n) if self.use_soa_x else _align16(scratch_n)
        if self.use_split_pb:
            p_shape = (L.nwords + L.nsw, pb_stride)
            b_shape = (L.nb, pb_stride)
        else:
            p_shape = (scratch_n, L.nwords + L.nsw)
            b_shape = (scratch_n, L.nb)
        w_shape = (scratch_n, self.w0_stride)
        wt_shape = (scratch_n, self.wt_stride) if self.use_split_w else (1, 1)
        xt_shape = (L.ns, pb_stride) if self.use_soa_x else (1, 1)
        return {
            "scratch_n": scratch_n,
            "pb_stride": pb_stride,
            "P": p_shape,
            "B": b_shape,
            "W": w_shape,
            "WT": wt_shape,
            "XT": xt_shape,
        }

    def _pack_scalars(self, tau: float, gid_base: int, tile_n: int, pb_stride: int, do_count: int) -> bytes:
        cs = clock_scale(tau)
        tt = clock_threshold(tau)
        cs_eff = _compute_clkscale_eff(cs, self.invs)
        return self._SCAL_PACK.pack(tt, cs, cs_eff, gid_base, tile_n, pb_stride, int(bool(do_count)))

    def _scl_arg(self, raw_bytes: bytes):
        if self.use_const:
            return raw_bytes
        self._scalar_view[:] = np.frombuffer(raw_bytes, dtype=np.uint8)
        return self.scal_buf

    def _tr_blocks(self, tile_n: int) -> int:
        return ((self.L.ns + 31) // 32) * ((tile_n + 31) // 32)

    def _get_walk_ord(self, count: bool):
        key = bool(count) if self.use_const else False
        k = self._k_walk_ord_cache.get(key)
        if k is None:
            sig = list(self._walk_sig) + [("ORD", "array", "uint", "I")]
            if self.use_const:
                k = _metal.MetalKernel(self._msl, "k_walk_ord", sig, function_constants=((0, int(key)),))
            else:
                k = _metal.MetalKernel(self._msl, "k_walk_ord", sig)
            self._k_walk_ord_cache[key] = k
        return k

    def _get_walk_refill(self, count: bool):
        key = bool(count) if self.use_const else False
        k = self._k_walk_refill_cache.get(key)
        if k is None:
            sig = list(self._walk_sig) + [("CTR", "array", "uint", "I"), ("ORD", "array", "uint", "I")]
            if self.use_const:
                k = _metal.MetalKernel(self._msl, "k_walk_refill", sig, function_constants=((0, int(key)),))
            else:
                k = _metal.MetalKernel(self._msl, "k_walk_refill", sig)
            self._k_walk_refill_cache[key] = k
        return k

    def run_segment(self, arrays: dict, n: int, tau: float, chunks: int, count: bool,
                    tpb: int, scratch_n: int, pb_stride: int,
                    gpu_sort: bool = False, schedule: str = "static",
                    refill_k: int = 64, persistent_blocks: int | None = None,
                    fuse: bool = False) -> tuple[float, float]:
        """Execute init + chunks*walk (+ optional coalesced X transpose, GPU sort, or persistent refill)
        for n walkers. Uses SLC walker tiling inside ONE single Metal CB when scratch_n < n,
        or fuses init + chunks*walk into ONE command buffer when fuse=True.
        Returns (init_seconds, walk_seconds).
        """
        from ._backend import MetalSortWorkspace, build_metal_sort_ops
        k_walk = self.k_walk_cnt if count else self.k_walk_nocnt
        tau_chunk = float(tau) / int(chunks)
        init_arrs = [arrays[nm] for nm in self._init_order]
        walk_arrs = [arrays[nm] for nm in self._walk_order]
        use_sched = bool(gpu_sort or schedule != "static")

        with self._launch_lock:
            if use_sched:
                if self._sort_ws is None:
                    self._sort_ws = MetalSortWorkspace(min(n, scratch_n))
                root_buf = arrays["WT"] if self.use_split_w else arrays["W"]
                root_stride = self.wt_stride if self.use_split_w else self.w0_stride
                root_off = (int(self.L.off[self.L.nlev]) - int(self.L.off[1])) if self.use_split_w else int(self.L.off[self.L.nlev])
                use_refill = (schedule == "refill")
                t0 = time.perf_counter()
                for gid_base in range(0, n, scratch_n):
                    tn = min(scratch_n, n - gid_base)
                    blocks = (tn + tpb - 1) // tpb
                    raw = self._pack_scalars(tau_chunk, gid_base, tn, pb_stride, int(count))
                    scl_arg = self._scl_arg(raw)
                    do_sort = bool(gpu_sort and tn > 32)
                    self._sort_ws.ensure(tn)
                    ops = []
                    if self.use_soa_x:
                        tr_b = self._tr_blocks(tn)
                        ops.append({"kernel": self.k_load_x, "blocks": tr_b, "tpb": 256,
                                    "args": (arrays["X"], arrays["XT"], scl_arg)})
                    ops.append({"kernel": self.k_init, "blocks": blocks, "tpb": tpb,
                                "args": tuple(init_arrs + [self.tbl, scl_arg])})
                    if do_sort:
                        ops.extend(build_metal_sort_ops("tree", root_buf, tn, self._sort_ws,
                                                        stride=root_stride, root_off=root_off))
                    if use_refill:
                        wb = persistent_blocks if persistent_blocks is not None else min(64, max(1, blocks // 2))
                        wk = self._get_walk_refill(count)
                        if int(chunks) == 1:
                            cv = self._sort_ws.ctr._mapped_view()
                            cv[0] = 0
                            cv[1] = max(1, int(refill_k))
                            cv[2] = 1 if do_sort else 0
                            cv[3] = 0
                            ops.append({
                                "kernel": wk, "blocks": int(wb), "tpb": tpb,
                                "args": tuple(walk_arrs + [self.tbl, scl_arg, self._sort_ws.ctr, self._sort_ws.order]),
                            })
                        else:
                            for _ in range(int(chunks)):
                                if ops:
                                    _metal.dispatch_batch(ops, single_encoder=True)
                                    ops = []
                                cv = self._sort_ws.ctr._mapped_view()
                                cv[0] = 0
                                cv[1] = max(1, int(refill_k))
                                cv[2] = 1 if do_sort else 0
                                cv[3] = 0
                                _metal.dispatch_batch([{
                                    "kernel": wk, "blocks": int(wb), "tpb": tpb,
                                    "args": tuple(walk_arrs + [self.tbl, scl_arg, self._sort_ws.ctr, self._sort_ws.order]),
                                }], single_encoder=True)
                    elif do_sort:
                        wk = self._get_walk_ord(count)
                        ops.append({"kernel": wk, "blocks": blocks, "tpb": tpb,
                                    "args": tuple(walk_arrs + [self.tbl, scl_arg, self._sort_ws.order]),
                                    "repeat": int(chunks)})
                    else:
                        ops.append({"kernel": k_walk, "blocks": blocks, "tpb": tpb,
                                    "args": tuple(walk_arrs + [self.tbl, scl_arg]),
                                    "repeat": int(chunks)})
                    if self.use_soa_x:
                        tr_b = self._tr_blocks(tn)
                        ops.append({"kernel": self.k_store_x, "blocks": tr_b, "tpb": 256,
                                    "args": (arrays["X"], arrays["XT"], scl_arg)})
                    if ops:
                        _metal.dispatch_batch(ops, single_encoder=True)
                dt = time.perf_counter() - t0
                return 0.0, dt

            if scratch_n >= n:
                blocks = (n + tpb - 1) // tpb
                raw = self._pack_scalars(tau_chunk, 0, n, pb_stride, int(count))
                scl_arg = self._scl_arg(raw)

                if fuse:
                    steps = []
                    if self.use_soa_x:
                        tr_b = self._tr_blocks(n)
                        steps.append((self.k_load_x, tr_b, 256, (arrays["X"], arrays["XT"], scl_arg)))
                    steps.append((self.k_init, blocks, tpb, tuple(init_arrs + [self.tbl, scl_arg])))
                    walk_args = tuple(walk_arrs + [self.tbl, scl_arg])
                    steps.extend([(k_walk, blocks, tpb, walk_args)] * int(chunks))
                    if self.use_soa_x:
                        steps.append((self.k_store_x, tr_b, 256, (arrays["X"], arrays["XT"], scl_arg)))
                    t0 = time.perf_counter()
                    _metal.dispatch_sequence(steps)
                    dt = time.perf_counter() - t0
                    return 0.0, dt

                # Single tile: preserve exact separate k_init / k_walk timing split
                t0 = time.perf_counter()
                if self.use_soa_x:
                    tr_b = self._tr_blocks(n)
                    _metal.dispatch_sequence([
                        (self.k_load_x, tr_b, 256, (arrays["X"], arrays["XT"], scl_arg)),
                        (self.k_init, blocks, tpb, tuple(init_arrs + [self.tbl, scl_arg])),
                    ])
                else:
                    self.k_init[blocks, tpb](*init_arrs, self.tbl, scl_arg)
                t_init = time.perf_counter() - t0

                t0 = time.perf_counter()
                if chunks > 1 or self.use_soa_x:
                    args = tuple(walk_arrs + [self.tbl, scl_arg])
                    steps = [(k_walk, blocks, tpb, args)] * int(chunks)
                    if self.use_soa_x:
                        tr_b = self._tr_blocks(n)
                        steps.append((self.k_store_x, tr_b, 256, (arrays["X"], arrays["XT"], scl_arg)))
                    _metal.dispatch_sequence(steps)
                else:
                    k_walk[blocks, tpb](*walk_arrs, self.tbl, scl_arg)
                dt = time.perf_counter() - t0
                return t_init, dt

            # Multi-tile SLC-friendly dispatch: fuse all tiles [k_load_x, k_init, chunks*k_walk, k_store_x]
            # into ONE Metal command buffer with per-tile inline setBytes!
            if not self.use_const:
                t0 = time.perf_counter()
                for gid_base in range(0, n, scratch_n):
                    tn = min(scratch_n, n - gid_base)
                    blocks = (tn + tpb - 1) // tpb
                    raw = self._pack_scalars(tau_chunk, gid_base, tn, pb_stride, int(count))
                    scl_arg = self._scl_arg(raw)
                    steps = []
                    if self.use_soa_x:
                        tr_b = self._tr_blocks(tn)
                        steps.append((self.k_load_x, tr_b, 256, (arrays["X"], arrays["XT"], scl_arg)))
                    steps.append((self.k_init, blocks, tpb, tuple(init_arrs + [self.tbl, scl_arg])))
                    walk_args = tuple(walk_arrs + [self.tbl, scl_arg])
                    for _ in range(int(chunks)):
                        steps.append((k_walk, blocks, tpb, walk_args))
                    if self.use_soa_x:
                        steps.append((self.k_store_x, tr_b, 256, (arrays["X"], arrays["XT"], scl_arg)))
                    _metal.dispatch_sequence(steps)
                dt = time.perf_counter() - t0
                return 0.0, dt

            steps = []
            for gid_base in range(0, n, scratch_n):
                tn = min(scratch_n, n - gid_base)
                blocks = (tn + tpb - 1) // tpb
                raw = self._pack_scalars(tau_chunk, gid_base, tn, pb_stride, int(count))
                if self.use_soa_x:
                    tr_b = self._tr_blocks(tn)
                    steps.append((self.k_load_x, tr_b, 256, (arrays["X"], arrays["XT"], raw)))
                steps.append((self.k_init, blocks, tpb, tuple(init_arrs + [self.tbl, raw])))
                walk_args = tuple(walk_arrs + [self.tbl, raw])
                for _ in range(int(chunks)):
                    steps.append((k_walk, blocks, tpb, walk_args))
                if self.use_soa_x:
                    steps.append((self.k_store_x, tr_b, 256, (arrays["X"], arrays["XT"], raw)))
            t0 = time.perf_counter()
            _metal.dispatch_sequence(steps)
            dt = time.perf_counter() - t0
            return 0.0, dt

    def launch_init(self, blocks, tpb, arrays: dict, scalars: dict):
        n = int(scalars["nwalkers"])
        pb_stride = _align16(n)
        raw = self._pack_scalars(scalars.get("tau", 1.0), 0, n, pb_stride, int(scalars.get("do_count", 0)))
        with self._launch_lock:
            scl_arg = self._scl_arg(raw)
            self.k_init[blocks, tpb](*[arrays[nm] for nm in self._init_order], self.tbl, scl_arg)

    def launch_walk(self, blocks, tpb, arrays: dict, scalars: dict):
        n = int(scalars["nwalkers"])
        pb_stride = _align16(n)
        do_cnt = int(scalars.get("do_count", 0))
        k_walk = self.k_walk_cnt if do_cnt else self.k_walk_nocnt
        raw = self._pack_scalars(scalars.get("tau", 1.0), 0, n, pb_stride, do_cnt)
        with self._launch_lock:
            scl_arg = self._scl_arg(raw)
            k_walk[blocks, tpb](*[arrays[nm] for nm in self._walk_order], self.tbl, scl_arg)


def build_metal_species_pair(backend, model, L, static_names: list[str],
                             clock_mode: str, nlog_c: np.ndarray, nlog_n: np.ndarray) -> _MetalSpeciesPair:
    """Build (or fetch cached) specialized Metal kernel pair for Layout3."""
    opts = species_opt_flags()
    use_split_w = ("split_pb" in opts) and (L.nlev >= 2)
    if use_split_w:
        w0_stride = _align16(int(L.off[1]))
        wt_stride = _align16(int(L.nnodes) - int(L.off[1]))
    else:
        w0_stride = _align16(int(L.nnodes))
        wt_stride = 0
    eager_b = _eager_b_enabled(L)

    h = hashlib.blake2b(digest_size=16)
    opt_key = ",".join(sorted(opts))
    h.update(f"{opt_key}|{model.scale_bits}|{L.bshift}|{L.nlev}|{w0_stride}|{wt_stride}|{eager_b}|{clock_mode}|".encode())
    for nm, arr in zip(static_names, L.static3()):
        a = np.ascontiguousarray(arr)
        h.update(f"{nm}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    key = ("metal_species_v2", h.hexdigest())
    with _SPECIES_CACHE_LOCK:
        pair = _SPECIES_CACHE.get(key)
        if pair is None:
            pair = _MetalSpeciesPair(
                backend, L, static_names, w0_stride, wt_stride,
                eager_b, clock_mode, nlog_c, nlog_n, opts, model.scale_bits
            )
            _SPECIES_CACHE[key] = pair
        return pair


# ---------------------------------------------------------------------------
# Native Fast Metal MSL guard=True (E4c Theorem 4 / design B1)
# ---------------------------------------------------------------------------

def _build_guarded_table_blob(LS, static_names_g: list[str], has_homo: bool, has_owners: bool
                              ) -> tuple[bytes, dict[str, int], dict[str, str], bool, bool, bool, int]:
    """Pack pruned, narrowed read-only tables for guarded Metal species-centred kernel (S1 order)."""
    L = LS.L
    raw = {nm: np.ascontiguousarray(a) for nm, a in zip(static_names_g, LS.static())}
    raw["suC"] = np.ascontiguousarray(L.suC)
    raw["zC"] = np.ascontiguousarray(L.zC)

    gc_one_arr, has_one = _build_gc_one(L)
    use_gc_one = bool(has_one and int((gc_one_arr >= 0).sum()) * 4 >= L.ns)
    if use_gc_one:
        raw["gc_one"] = gc_one_arr

    owns_real = np.diff(np.asarray(L.op, np.int64)) > 0
    real_bo = np.nonzero(owns_real)[0].astype(np.int32)
    nown_real = int(len(real_bo))
    use_obmap = False
    if has_owners and 0 < nown_real <= 256 and L.ns > 0:
        n_omw = (nown_real + 63) >> 6
        real_bs = np.full(L.ns, -1, np.int32)
        real_bs[real_bo] = np.arange(nown_real, dtype=np.int32)
        b = np.ascontiguousarray(L.PRTB, dtype="<u8")
        bits = np.unpackbits(b.view(np.uint8).reshape(b.shape[0], -1), axis=1, bitorder="little")[:, :L.ns]
        rr, cc_own = np.nonzero(bits)
        tp = np.asarray(L.tp, np.int64)
        if len(cc_own) == int(tp[-1]):
            ob_all = real_bs[cc_own].astype(np.int64)
            po_m = np.zeros((L.ns, n_omw), np.uint64)
            if len(rr):
                np.bitwise_or.at(po_m, (rr, ob_all >> 6), np.uint64(1) << (ob_all & 63).astype(np.uint64))
            po_r = np.zeros((L.ns, n_omw), np.int32)
            po_r[:, 0] = tp[:-1]
            if n_omw > 1:
                cnt = np.zeros((L.ns, n_omw), np.int32)
                for ow in range(n_omw - 1):
                    v = po_m[:, ow].copy()
                    c_ = np.zeros(L.ns, np.int32)
                    while v.any():
                        c_ += (v & np.uint64(1)).astype(np.int32)
                        v >>= np.uint64(1)
                    cnt[:, ow] = c_
                po_r[:, 1:] = tp[:-1, None] + np.cumsum(cnt[:, :-1], axis=1)
            raw["po_m"] = np.ascontiguousarray(po_m.ravel(), np.uint64)
            raw["po_r"] = np.ascontiguousarray(po_r.ravel(), np.int32)
            raw["bo"] = np.ascontiguousarray(real_bo, np.int32)
            raw["bs"] = np.ascontiguousarray(real_bs, np.int32)
            use_obmap = True

    si = raw["si"]
    sv = raw["sv"]
    pack_siv = bool(
        L.ns <= 65535 and si.size == sv.size
        and (sv.size == 0 or (int(sv.min()) >= -32768 and int(sv.max()) <= 32767))
    )

    needed: list[str] = ["Uc", "su_ptr", "su_q", "suC", "sp", "Tsp"]
    if not pack_siv:
        needed += ["si", "sv"]
    if has_homo:
        needed += ["Hc", "sh_ptr", "sh_q", "sh_K"]
    if has_owners:
        needed += ["pK", "prs", "rq", "rK", "os_b", "os_r", "ow_m", "ow_r",
                   "tK", "tKlim", "pKlim"]
        if use_obmap:
            needed += ["po_m", "po_r", "bo", "bs"]
        else:
            needed += ["ps_b", "ps_r", "pw_m", "pw_r"]
    if use_gc_one:
        needed += ["gc_one"]
    if L.nz > 0:
        needed += ["zq", "zC"]
    if L.ngen > 0:
        needed += ["gq", "sg_ptr", "sg_idx", "K", "rp", "ri"]

    narrow_unsigned = {
        "su_ptr", "su_q", "sh_ptr", "sh_q", "prs", "rq", "os_r", "ow_r",
        "ps_r", "pw_r", "po_r", "bo", "zq", "gq", "sg_ptr", "sg_idx", "rp", "ri",
    }
    narrow_signed = {"si", "sv", "gc_one", "bs"}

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

    for nm in needed:
        a = raw[nm]
        if nm in narrow_unsigned:
            a, mtype = _narrow_array(nm, a, allow_unsigned=True)
        elif nm in narrow_signed:
            a, mtype = _narrow_array(nm, a, allow_unsigned=False)
        else:
            mtype = _metal.msl_type_of(a.dtype)
        while len(blob) % 8:
            blob.append(0)
        t_off[nm] = len(blob)
        tbl_types[nm] = mtype
        blob += a.tobytes()

    if not blob:
        blob.extend(b"\x00" * 8)
    return bytes(blob), t_off, tbl_types, pack_siv, use_gc_one, use_obmap, nown_real


def _emit_species_guarded_msl(LS, t_off: dict[str, int], tbl_types: dict[str, str], pack_siv: bool,
                              use_gc_one: bool, use_obmap: bool, nown_real: int,
                              w_stride: int, clock_mode: str,
                              nlog_c: np.ndarray, nlog_n: np.ndarray,
                              invs_f32: float, counts: bool,
                              tbl_qual: str = "const device") -> str:
    """Emit native Apple Silicon Metal MSL implementing exact E4c Theorem 4 (design B1) wrap guard."""
    L = LS.L
    m = L.m
    ns = int(L.ns)
    nr = int(m.nr)
    nwords = int(L.nwords)
    nsw = int(L.nsw)
    nz = int(L.nz)
    ngen = int(L.ngen)
    bshift = int(L.bshift)
    nlev = int(L.nlev)
    nchild = 1 << bshift
    off = [int(x) for x in L.off]
    sizes = [int(x) for x in L.sizes]
    has_homo = bool(L.Hc.any())
    has_owners = bool(L.n_pairs > 0)
    use_reg_b = has_owners and use_obmap and (0 < nown_real <= 8)
    use_vec4_w = (bshift >= 2) and (w_stride % 4 == 0)
    use_psum_reg = (nsw == 1)
    zc_val = int(L.Zc)
    zbad_val = int(LS.Zbad[0])
    zc_lit = f"0x{zc_val & 0xFFFFFFFFFFFFFFFF:016X}UL"
    invs_lit = float(np.float32(invs_f32)).hex() + "f"

    max_chg = int(np.diff(LS.sp).max()) if nr > 0 else 0
    uniq_chg = True
    for q in range(nr):
        s_slice = LS.si[LS.sp[q]:LS.sp[q + 1]]
        if len(s_slice) != len(set(int(x) for x in s_slice)):
            uniq_chg = False
            break
    use_chg_cache = uniq_chg and (0 < max_chg <= 8)

    def bit_pop(var: str, bit_var: str, mask_var: str) -> str:
        return (
            f"uint {bit_var} = (uint)ctz({var});\n"
            f"ulong _t_{bit_var} = {var} - 1UL;\n"
            f"ulong {mask_var} = _t_{bit_var} & ~{var};\n"
            f"{var} &= _t_{bit_var};"
        )

    out: list[str] = []
    out.append("#include <metal_stdlib>\nusing namespace metal;\n")
    if pack_siv:
        out.append("struct _Stoich { ushort s; short v; };\n")

    out.append("""
struct _GuardScalars {
    long  tauticks;
    float clkscale;
    float clkscale_eff;
    uint  nwalkers;
    uint  do_count;
};
constant long FC_DO_COUNT [[function_constant(0)]];
""")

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
static inline bool split_ok_fn(ulong a, ulong x) {
    return (mulhi(a, x) == 0UL) && ((a * x) < 0x4000000000000000UL);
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

    if ngen > 0:
        rp_t = tbl_types["rp"]
        ri_t = tbl_types["ri"]
        out.append(f"""
static inline ulong propg_fn(int q, const device int* Xi, {tbl_qual} ulong* K,
                             {tbl_qual} {rp_t}* rp, {tbl_qual} {ri_t}* ri, thread int& bad) {{
    int e0 = (int)rp[q];
    int e1 = (int)rp[q + 1];
    int prev = -1;
    int mm = 0;
    for (int e = e0; e < e1; e++) {{
        int s = (int)ri[e];
        if (s == prev) mm++;
        else {{ mm = 0; prev = s; }}
        if (Xi[s] - mm <= 0) return 0UL;
    }}
    ulong a = K[q];
    int lbad = 0;
    prev = -1;
    mm = 0;
    for (int e = e0; e < e1; e++) {{
        int s = (int)ri[e];
        if (s == prev) mm++;
        else {{ mm = 0; prev = s; }}
        ulong x = (ulong)(uint)(Xi[s] - mm);
        if (lbad == 0 && !split_ok_fn(a, x)) lbad = 1;
        a *= x;
    }}
    if (lbad != 0) bad = 1;
    return a;
}}
""")

    if has_owners:
        os_r_t = tbl_types["os_r"]
        ow_r_t = tbl_types["ow_r"]
        if use_psum_reg:
            out.append(f"""
static inline ulong scratchg_fn(int c, const device int* Xi, const device ulong* Pi, ulong psum,
                                {tbl_qual} ulong* pK, {tbl_qual} ulong* os_b, {tbl_qual} {os_r_t}* os_r,
                                {tbl_qual} ulong* ow_m, {tbl_qual} {ow_r_t}* ow_r,
                                {tbl_qual} ulong* pKlim, thread int& bad) {{
    ulong acc = 0UL;
    ulong sb = os_b[c];
    ulong hs = sb & psum;
    if (hs != 0UL) {{
        int os_base = (int)os_r[c];
        while (hs != 0UL) {{
            {bit_pop("hs", "w", "bel")}
            int e = os_base + (int)popcount(sb & bel);
            ulong mk = ow_m[e];
            ulong m = mk & Pi[w];
            if (m != 0UL) {{
                int ow_base = (int)ow_r[e];
                while (m != 0UL) {{
                    {bit_pop("m", "bit", "below")}
                    int pt = (int)((w << 6) + bit);
                    int k = ow_base + (int)popcount(mk & below);
                    ulong xp = (ulong)(uint)Xi[pt];
                    if (xp >= pKlim[k]) bad = 1;
                    acc += pK[k] * xp;
                    if (acc >= 0x4000000000000000UL) bad = 1;
                }}
            }}
        }}
    }}
    return acc;
}}
""")
        else:
            out.append(f"""
static inline ulong scratchg_fn(int c, const device int* Xi, const device ulong* Pi,
                                {tbl_qual} ulong* pK, {tbl_qual} ulong* os_b, {tbl_qual} {os_r_t}* os_r,
                                {tbl_qual} ulong* ow_m, {tbl_qual} {ow_r_t}* ow_r,
                                {tbl_qual} ulong* pKlim, thread int& bad) {{
    ulong acc = 0UL;
    for (int sw = 0; sw < {nsw}; sw++) {{
        ulong sb = os_b[c * {nsw} + sw];
        ulong hs = sb & Pi[{nwords} + sw];
        if (hs != 0UL) {{
            int os_base = (int)os_r[c * {nsw} + sw];
            while (hs != 0UL) {{
                {bit_pop("hs", "wb", "bel")}
                int w = (sw << 6) + (int)wb;
                int e = os_base + (int)popcount(sb & bel);
                ulong mk = ow_m[e];
                ulong m = mk & Pi[w];
                if (m != 0UL) {{
                    int ow_base = (int)ow_r[e];
                    while (m != 0UL) {{
                        {bit_pop("m", "bit", "below")}
                        int pt = (w << 6) + (int)bit;
                        int k = ow_base + (int)popcount(mk & below);
                        ulong xp = (ulong)(uint)Xi[pt];
                        if (xp >= pKlim[k]) bad = 1;
                        acc += pK[k] * xp;
                        if (acc >= 0x4000000000000000UL) bad = 1;
                    }}
                }}
            }}
        }}
    }}
    return acc;
}}
""")

    hc_param = f", {tbl_qual} ulong* Hc" if has_homo else ""
    hc_arg = ", Hc" if has_homo else ""
    hc_expr = " + Hc[c] * (ulong)(uint)(x - 1)" if has_homo else ""
    if has_owners:
        out.append(f"""
static inline ulong leafg_fn(int x, int c, {tbl_qual} ulong* Uc{hc_param}, ulong b,
                             {tbl_qual} long* Tsp, thread int& bad) {{
    if ((long)x > Tsp[c]) bad = 1;
    ulong xn = (ulong)(uint)x;
    ulong u = xn * (Uc[c]{hc_expr});
    if (b != 0UL && !split_ok_fn(b, xn)) bad = 1;
    ulong a = u + xn * b;
    if (a >= 0x4000000000000000UL) bad = 1;
    return a;
}}
""")
    else:
        out.append(f"""
static inline ulong leafg_fn(int x, int c, {tbl_qual} ulong* Uc{hc_param},
                             {tbl_qual} long* Tsp, thread int& bad) {{
    if ((long)x > Tsp[c]) bad = 1;
    ulong xn = (ulong)(uint)x;
    ulong a = xn * (Uc[c]{hc_expr});
    if (a >= 0x4000000000000000UL) bad = 1;
    return a;
}}
""")

    # Specialized tree-update helpers (nlev 1..4)
    if nlev == 1:
        out.append("""
static inline void setleaf_fn(device ulong* Wi, int q, ulong a, thread ulong& droot) {
    ulong old = Wi[q];
    if (a != old) { Wi[q] = a; droot += (a - old); }
}
""")
        acc_decl = "        ulong droot = 0UL;"
        acc_args = "droot"
        acc_flush = ""
    elif nlev == 2:
        out.append(f"""
static inline void setleaf_fn(device ulong* Wi, int q, ulong a, thread int& p1, thread ulong& a1, thread ulong& droot) {{
    ulong old = Wi[q];
    if (a != old) {{
        ulong d = a - old;
        Wi[q] = a;
        droot += d;
        int n1 = q >> {bshift};
        if (n1 != p1) {{
            if (p1 >= 0) Wi[{off[1]} + p1] += a1;
            p1 = n1;
            a1 = 0UL;
        }}
        a1 += d;
    }}
}}
""")
        acc_decl = "        int p1 = -1; ulong a1 = 0UL; ulong droot = 0UL;"
        acc_args = "p1, a1, droot"
        acc_flush = f"        if (p1 >= 0) Wi[{off[1]} + p1] += a1;"
    elif nlev == 3:
        out.append(f"""
static inline void push1_fn(device ulong* Wi, int p1, ulong a1, thread int& p2, thread ulong& a2) {{
    Wi[{off[1]} + p1] += a1;
    int n2 = p1 >> {bshift};
    if (n2 != p2) {{
        if (p2 >= 0) Wi[{off[2]} + p2] += a2;
        p2 = n2;
        a2 = 0UL;
    }}
    a2 += a1;
}}
static inline void setleaf_fn(device ulong* Wi, int q, ulong a,
                              thread int& p1, thread ulong& a1, thread int& p2, thread ulong& a2, thread ulong& droot) {{
    ulong old = Wi[q];
    if (a != old) {{
        ulong d = a - old;
        Wi[q] = a;
        droot += d;
        int n1 = q >> {bshift};
        if (n1 != p1) {{
            if (p1 >= 0) push1_fn(Wi, p1, a1, p2, a2);
            p1 = n1;
            a1 = 0UL;
        }}
        a1 += d;
    }}
}}
""")
        acc_decl = "        int p1 = -1; ulong a1 = 0UL; int p2 = -1; ulong a2 = 0UL; ulong droot = 0UL;"
        acc_args = "p1, a1, p2, a2, droot"
        acc_flush = (
            f"        if (p1 >= 0) push1_fn(Wi, p1, a1, p2, a2);\n"
            f"        if (p2 >= 0) Wi[{off[2]} + p2] += a2;"
        )
    else:
        out.append(f"""
static inline void push2_fn(device ulong* Wi, int p2, ulong a2, thread int& p3, thread ulong& a3) {{
    Wi[{off[2]} + p2] += a2;
    int n3 = p2 >> {bshift};
    if (n3 != p3) {{
        if (p3 >= 0) Wi[{off[3]} + p3] += a3;
        p3 = n3;
        a3 = 0UL;
    }}
    a3 += a2;
}}
static inline void push1_fn(device ulong* Wi, int p1, ulong a1,
                            thread int& p2, thread ulong& a2, thread int& p3, thread ulong& a3) {{
    Wi[{off[1]} + p1] += a1;
    int n2 = p1 >> {bshift};
    if (n2 != p2) {{
        if (p2 >= 0) push2_fn(Wi, p2, a2, p3, a3);
        p2 = n2;
        a2 = 0UL;
    }}
    a2 += a1;
}}
static inline void setleaf_fn(device ulong* Wi, int q, ulong a,
                              thread int& p1, thread ulong& a1, thread int& p2, thread ulong& a2,
                              thread int& p3, thread ulong& a3, thread ulong& droot) {{
    ulong old = Wi[q];
    if (a != old) {{
        ulong d = a - old;
        Wi[q] = a;
        droot += d;
        int n1 = q >> {bshift};
        if (n1 != p1) {{
            if (p1 >= 0) push1_fn(Wi, p1, a1, p2, a2, p3, a3);
            p1 = n1;
            a1 = 0UL;
        }}
        a1 += d;
    }}
}}
""")
        acc_decl = "        int p1 = -1; ulong a1 = 0UL; int p2 = -1; ulong a2 = 0UL; int p3 = -1; ulong a3 = 0UL; ulong droot = 0UL;"
        acc_args = "p1, a1, p2, a2, p3, a3, droot"
        acc_flush = (
            f"        if (p1 >= 0) push1_fn(Wi, p1, a1, p2, a2, p3, a3);\n"
            f"        if (p2 >= 0) push2_fn(Wi, p2, a2, p3, a3);\n"
            f"        if (p3 >= 0) Wi[{off[3]} + p3] += a3;"
        )

    def table_decls() -> str:
        return "\n".join(
            f"    {tbl_qual} {tbl_types[nm]}* {nm} = ({tbl_qual} {tbl_types[nm]}*)(tbl + {off_b}UL);"
            for nm, off_b in t_off.items()
        )

    # --- k_init_g ---
    if use_psum_reg:
        p_init_code = f"""    ulong psum = 0UL;
    for (int w = 0; w < {nwords}; w++) {{
        int c0 = w << 6;
        int c1 = (c0 + 64 < {ns}) ? (c0 + 64) : {ns};
        ulong pw = 0UL;
        for (int c = c0; c < c1; c++) {{
            int xc = Xi[c];
            if (xc > 0) pw |= (1UL << (uint)(c & 63));
            else if (xc < 0) bad = 1;
        }}
        Pi[w] = pw;
        if (pw != 0UL) psum |= (1UL << (uint)w);
    }}
    Pi[{nwords}] = psum;"""
    else:
        p_init_code = f"""    for (int sw = 0; sw < {nsw}; sw++) Pi[{nwords} + sw] = 0UL;
    for (int w = 0; w < {nwords}; w++) {{
        int c0 = w << 6;
        int c1 = (c0 + 64 < {ns}) ? (c0 + 64) : {ns};
        ulong pw = 0UL;
        for (int c = c0; c < c1; c++) {{
            int xc = Xi[c];
            if (xc > 0) pw |= (1UL << (uint)(c & 63));
            else if (xc < 0) bad = 1;
        }}
        Pi[w] = pw;
        if (pw != 0UL) Pi[{nwords} + (w >> 6)] |= (1UL << (uint)(w & 63));
    }}"""

    scratchg_call = (
        "scratchg_fn(c, Xi, Pi, psum, pK, os_b, os_r, ow_m, ow_r, pKlim, bad)"
        if (has_owners and use_psum_reg) else
        ("scratchg_fn(c, Xi, Pi, pK, os_b, os_r, ow_m, ow_r, pKlim, bad)" if has_owners else "")
    )
    if has_owners:
        if use_obmap:
            sp_cell_calc = f"""        int x = Xi[c];
        ulong w_c = 0UL;
        if (x > 0) {{
            ulong b = ((int)bs[c] >= 0) ? {scratchg_call} : 0UL;
            Bi[c] = b;
            w_c = leafg_fn(x, c, Uc{hc_arg}, b, Tsp, bad);
        }} else {{
            Bi[c] = 0UL;
        }}
        Wi[c] = w_c;"""
        else:
            sp_cell_calc = f"""        int x = Xi[c];
        ulong w_c = 0UL;
        if (x > 0) {{
            ulong b = {scratchg_call};
            Bi[c] = b;
            w_c = leafg_fn(x, c, Uc{hc_arg}, b, Tsp, bad);
        }} else {{
            Bi[c] = 0UL;
        }}
        Wi[c] = w_c;"""
    else:
        sp_cell_calc = f"""        int x = Xi[c];
        Bi[c] = 0UL;
        ulong w_c = (x > 0) ? leafg_fn(x, c, Uc{hc_arg}, Tsp, bad) : 0UL;
        Wi[c] = w_c;"""

    full_sp_g = (ns >> bshift) if nlev >= 1 else 0
    sp_tail_start = full_sp_g << bshift
    init_sp_parts: list[str] = []
    if full_sp_g > 0:
        sp_cell_ind = "\n".join("    " + ln for ln in sp_cell_calc.splitlines())
        init_sp_parts.append(f"""    for (int g = 0; g < {full_sp_g}; g++) {{
        ulong acc = 0UL;
        int c_base = g << {bshift};
        for (int ci = 0; ci < {nchild}; ci++) {{
            int c = c_base + ci;
{sp_cell_ind}
            acc += w_c;
            if (acc >= 0x4000000000000000UL) bad = 1;
        }}
        Wi[{off[1]} + g] = acc;
    }}""")
    if sp_tail_start < ns:
        init_sp_parts.append(f"""    for (int c = {sp_tail_start}; c < {ns}; c++) {{
{sp_cell_calc}
    }}""")
    init_sp_loop = "\n".join(init_sp_parts)

    init_zc = f"    Wi[{ns}] = {zc_lit};"
    if zc_val >= (1 << 62) or zbad_val != 0:
        init_zc += "\n    bad = 1;"
    init_gen = (
        f"    for (int gi_ = 0; gi_ < {ngen}; gi_++) Wi[{ns + 1} + gi_] = propg_fn((int)gq[gi_], Xi, K, rp, ri, bad);"
        if ngen > 0 else ""
    )

    init_tree_lines: list[str] = []
    for lv in range(nlev):
        padded = ((sizes[lv] + nchild - 1) >> bshift) << bshift
        if padded > sizes[lv]:
            init_tree_lines.append(
                f"    for (int idx = {sizes[lv]}; idx < {padded}; idx++) Wi[{off[lv]} + idx] = 0UL;"
            )
    for lv in range(1, nlev + 1):
        g_start = full_sp_g if lv == 1 else 0
        if g_start < sizes[lv]:
            init_tree_lines.append(f"""    for (int g = {g_start}; g < {sizes[lv]}; g++) {{
        ulong acc = 0UL;
        int base = {off[lv - 1]} + (g << {bshift});
        for (int ci = 0; ci < {nchild}; ci++) {{
            acc += Wi[base + ci];
            if (acc >= 0x4000000000000000UL) bad = 1;
        }}
        Wi[{off[lv]} + g] = acc;
    }}""")

    out.append(f"""
kernel void k_init_g(
    const device int* X [[buffer(0)]],
    device ulong* P [[buffer(1)]],
    device ulong* B [[buffer(2)]],
    device ulong* W [[buffer(3)]],
    {tbl_qual} uchar* tbl [[buffer(4)]],
    constant _GuardScalars& scl [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{{
    if (gid >= scl.nwalkers) return;
    long gi = (long)gid;
{table_decls()}
    const device int* Xi = X + gi * {ns}L;
    device ulong* Pi = P + gi * {nwords + nsw}L;
    device ulong* Bi = B + gi * {ns}L;
    device ulong* Wi = W + gi * {w_stride}L;
    int bad = 0;
{p_init_code}
{init_sp_loop}
{init_zc}
{init_gen}
{chr(10).join(init_tree_lines)}
    if (bad != 0) Wi[{off[nlev]}] = 0x4000000000000000UL;
}}
""")

    # --- k_walk_g ---
    if clock_mode != "libm":
        wait_step = f"""        float rawE = _nlog_rawE((uint)(z1 >> 40UL));
        float tot_f = _u64_to_f32_lt62(tot);
        float _clkt;
        if (scl.clkscale_eff > 0.0f) {{
            _clkt = (rawE / tot_f) * scl.clkscale_eff;
        }} else {{
            _clkt = ((rawE * 9.313225746154785e-10f) / (tot_f * {invs_lit})) * scl.clkscale;
        }}
        t += _f32_clock_ticks(_clkt);"""
    else:
        wait_step = f"""        float _clkt = ((nlog_fn(z1 >> 40UL) / (((float)tot) * {invs_lit})) * scl.clkscale);
        t += (long)(((_clkt < 4.611686018427388e+18f) ? _clkt : 4.611686018427388e+18f) + 0.5f);"""

    desc_lines = ["        int g = 0;"]
    for lv in range(nlev, 0, -1):
        lv_off = off[lv - 1]
        base_expr = f"(g << {bshift})" if lv_off == 0 else f"({lv_off} + (g << {bshift}))"
        if use_vec4_w:
            desc_lines.append(f"""        {{
            int base = {base_expr};
            int c = 0;
            while (true) {{
                ulong4 v4 = *(const device ulong4*)(Wi + base + c);
                ulong s01 = v4.x + v4.y;
                ulong s4 = s01 + v4.z + v4.w;
                if (r >= s4) {{ r -= s4; c += 4; continue; }}
                if (r >= s01) {{
                    r -= s01; c += 2;
                    if (r >= v4.z) {{ r -= v4.z; c += 1; }}
                }} else {{
                    if (r >= v4.x) {{ r -= v4.x; c += 1; }}
                }}
                break;
            }}
            g = (g << {bshift}) + c;
        }}""")
        else:
            desc_lines.append(f"""        {{
            int base = {base_expr};
            int c = 0;
            ulong v = Wi[base];
            while (r >= v) {{
                r -= v; c++;
                v = Wi[base + c];
            }}
            g = (g << {bshift}) + c;
        }}""")

    uni_sel = """                int lo = (int)su_ptr[leaf];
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

    pair_inner = """                                    int e_s = (int)prs[k];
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

    if has_owners:
        if use_psum_reg:
            het_sel = f"""                        int done = 0;
                        ulong sb = os_b[leaf];
                        ulong hs = sb & psum;
                        int os_base = (int)os_r[leaf];
                        while (hs != 0UL && done == 0) {{
                            {bit_pop("hs", "w", "bel")}
                            int e0 = os_base + (int)popcount(sb & bel);
                            ulong mk = ow_m[e0];
                            ulong m = mk & Pi[w];
                            int ow_base = (int)ow_r[e0];
                            while (m != 0UL) {{
                                {bit_pop("m", "bit", "below")}
                                int pt = (int)((w << 6) + bit);
                                int k = ow_base + (int)popcount(mk & below);
                                ulong xp = (ulong)(uint)Xi[pt];
                                ulong wgt = pK[k] * xp;
                                if (r2 < wgt) {{
{pair_inner}
                                    done = 1;
                                    break;
                                }}
                                r2 -= wgt;
                            }}
                        }}"""
        else:
            het_sel = f"""                        int done = 0;
                        for (int sw = 0; sw < {nsw} && done == 0; sw++) {{
                            ulong sb = os_b[leaf * {nsw} + sw];
                            ulong hs = sb & Pi[{nwords} + sw];
                            int os_base = (int)os_r[leaf * {nsw} + sw];
                            while (hs != 0UL && done == 0) {{
                                {bit_pop("hs", "wb", "bel")}
                                int w = (sw << 6) + (int)wb;
                                int e0 = os_base + (int)popcount(sb & bel);
                                ulong mk = ow_m[e0];
                                ulong m = mk & Pi[w];
                                int ow_base = (int)ow_r[e0];
                                while (m != 0UL) {{
                                    {bit_pop("m", "bit", "below")}
                                    int pt = (w << 6) + (int)bit;
                                    int k = ow_base + (int)popcount(mk & below);
                                    ulong xp = (ulong)(uint)Xi[pt];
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
        het_sel = ""

    def read_bg(ob_expr: str, sp_expr: str) -> str:
        if use_reg_b:
            if nown_real == 1:
                return "b_reg_0"
            expr = f"b_reg_{nown_real - 1}"
            for bi in range(nown_real - 2, -1, -1):
                expr = f"(((int)({ob_expr}) == {bi}) ? b_reg_{bi} : {expr})"
            return expr
        return f"Bi[{sp_expr}]"

    def set_bg(ob_expr: str, sp_expr: str, val_expr: str, indent: str = "                    ") -> str:
        if use_reg_b:
            if nown_real == 1:
                return f"{indent}b_reg_0 = {val_expr};"
            parts = [f"int _bi = (int)({ob_expr}); ulong _bv = {val_expr};"]
            for bi in range(nown_real):
                kw = "if" if bi == 0 else ("else if" if bi < nown_real - 1 else "else")
                cond = f" (_bi == {bi})" if bi < nown_real - 1 else ""
                parts.append(f"{kw}{cond} b_reg_{bi} = _bv;")
            return f"{indent}{{ {' '.join(parts)} }}"
        return f"{indent}Bi[{sp_expr}] = {val_expr};"

    if has_owners and use_obmap:
        bv_setup = f"                int _ob_l = (int)bs[leaf];\n                ulong bv_l = (_ob_l >= 0) ? {read_bg('_ob_l', 'leaf')} : 0UL;\n"
        bv_expr = "bv_l"
    elif has_owners:
        bv_setup = ""
        bv_expr = "Bi[leaf]"
    else:
        bv_setup = ""
        bv_expr = "0UL"
    hx_setup = "                ulong xm = (ulong)(uint)(Xi[leaf] - 1);\n                ulong hx = Hc[leaf] * xm;" if has_homo else ""
    hx_add = " + hx" if has_homo else ""
    if has_homo and has_owners:
        non_uni = f"""                    if (r2 < hx) {{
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
        non_uni = """                    for (int e = (int)sh_ptr[leaf]; e < (int)sh_ptr[leaf + 1]; e++) {
                        ulong wq = sh_K[e] * xm;
                        if (r2 < wq) { j = (int)sh_q[e]; break; }
                        r2 -= wq;
                    }"""
    else:
        non_uni = het_sel

    z3_expr = "mix64(s)" if use_gc_one else "z3"
    sp_sel_rest = f"""{hx_setup}
{bv_setup}                ulong uval = Uc[leaf];
                ulong r2 = mulhi({z3_expr}, uval{hx_add} + {bv_expr});
                if (r2 < uval) {{
{uni_sel}
                }} else {{
                    r2 -= uval;
{non_uni}
                }}"""
    if use_gc_one:
        sp_sel_body = f"""            int one_j = (int)gc_one[leaf];
            if (one_j >= 0) {{
                j = one_j;
            }} else {{
{sp_sel_rest}
            }}"""
    else:
        sp_sel_body = sp_sel_rest

    if nz == 0 and ngen == 0:
        sel_block = f"        int leaf = g;\n        int j = -1;\n        {{\n{sp_sel_body}\n        }}"
    else:
        if nz == 1:
            z_br = f"        }} else if (leaf == {ns}) {{\n            j = (int)zq[0];"
        elif nz > 1:
            z_br = f"""        }} else if (leaf == {ns}) {{
            ulong r2 = mulhi({z3_expr}, {zc_lit});
            int lo = 0, hi = {nz - 1};
            while (lo < hi) {{
                int mid = (lo + hi) >> 1;
                if (r2 < zC[mid]) hi = mid;
                else lo = mid + 1;
            }}
            if (r2 < zC[lo]) j = (int)zq[lo];"""
        else:
            z_br = ""
        g_br = f"        }} else {{\n            j = (int)gq[leaf - {ns + 1}];" if ngen > 0 else ""
        sel_block = f"        int leaf = g;\n        int j = -1;\n        if (leaf < {ns}) {{\n{sp_sel_body}\n{z_br}\n{g_br}\n        }}"

    # --- Phase 1 (S1 order) ---
    load_siv = "_Stoich st_ = siv[p];\n            int c = (int)st_.s;\n            int dv = (int)st_.v;" if pack_siv else "int c = (int)si[p];\n            int dv = (int)sv[p];"
    load_c_only = "int c = (int)siv[p].s;" if pack_siv else "int c = (int)si[p];"
    check_si_p2 = "(int)siv[p2_].s" if pack_siv else "(int)si[p2_]"
    check_sv_p2 = "(int)siv[p2_].v" if pack_siv else "(int)sv[p2_]"
    check_sv_p = "(int)siv[p].v" if pack_siv else "(int)sv[p]"

    cnt_clamp = "            if (after64 > 2147483647L) { bad = 1; after64 = 2147483647L; }\n" if counts else ""
    psum_tog = "                    psum ^= (1UL << (uint)(w & 63));" if use_psum_reg else f"                    Pi[{nwords} + (w >> 6)] ^= (1UL << (uint)(w & 63));"
    n_omw = ((nown_real + 63) >> 6) if use_obmap else 0
    if use_obmap:
        if n_omw == 1:
            g_obm_sw = "opm0 ^= (1UL << (uint)ob_f);"
        else:
            parts = ["uint _ow = (uint)ob_f >> 6; ulong _bm = 1UL << ((uint)ob_f & 63u);"]
            for ow in range(n_omw):
                kw = "if" if ow == 0 else ("else if" if ow < n_omw - 1 else "else")
                cond = f" (_ow == {ow}u)" if ow < n_omw - 1 else ""
                parts.append(f"{kw}{cond} opm{ow} ^= _bm;")
            g_obm_sw = "{ " + " ".join(parts) + " }"
        g_obm_tog = f"\n                int ob_f = (int)bs[c];\n                if (ob_f >= 0) {g_obm_sw}"
    else:
        g_obm_tog = ""

    if use_chg_cache:
        phase1 = f"""        int p_start = sp[j];
        int p_end = sp[j + 1];
        int nchg = p_end - p_start;
        int chg_c[{max_chg}];
        int chg_dv[{max_chg}];
        int chg_after[{max_chg}];
        uchar chg_app[{max_chg}];
        for (int u = 0; u < nchg; u++) {{
            int p = p_start + u;
            {load_siv}
            int before = Xi[c];
            long after64 = (long)before + (long)dv;
{cnt_clamp}            int after = (int)after64;
            Xi[c] = after;
            chg_c[u] = c;
            chg_dv[u] = dv;
            chg_after[u] = after;
            chg_app[u] = ((after - dv) == 0) ? 1 : 0;
            if ((before == 0) != (after == 0)) {{{g_obm_tog}
                int w = c >> 6;
                ulong pold = Pi[w];
                ulong pnew = pold ^ (1UL << (uint)(c & 63));
                Pi[w] = pnew;
                if ((pold == 0UL) != (pnew == 0UL)) {{
{psum_tog}
                }}
            }}
        }}"""
        p2_hdr = "        for (int u = 0; u < nchg; u++) {\n            int c = chg_c[u];\n            int dv = chg_dv[u];"
        p2_chg_chk = """                        int chg = 0, app = 0;
                        for (int u2 = 0; u2 < nchg; u2++) {
                            if (chg_c[u2] == o) { chg = 1; app = (int)chg_app[u2]; break; }
                        }"""
        p3_hdr = "        for (int u = 0; u < nchg; u++) {\n            int c = chg_c[u];"
        p3_new = "chg_after[u]"
        p3_app = "chg_app[u] != 0"
    else:
        phase1 = f"""        int p_start = sp[j];
        int p_end = sp[j + 1];
        for (int p = p_start; p < p_end; p++) {{
            {load_siv}
            int before = Xi[c];
            long after64 = (long)before + (long)dv;
{cnt_clamp}            int after = (int)after64;
            Xi[c] = after;
            if ((before == 0) != (after == 0)) {{{g_obm_tog}
                int w = c >> 6;
                ulong pold = Pi[w];
                ulong pnew = pold ^ (1UL << (uint)(c & 63));
                Pi[w] = pnew;
                if ((pold == 0UL) != (pnew == 0UL)) {{
{psum_tog}
                }}
            }}
        }}"""
        p2_hdr = f"        for (int p = p_start; p < p_end; p++) {{\n            {load_siv}"
        p2_chg_chk = f"""                        int chg = 0, app = 0;
                        for (int p2_ = p_start; p2_ < p_end; p2_++) {{
                            if ({check_si_p2} == o) {{
                                chg = 1;
                                if ((Xi[o] - {check_sv_p2}) == 0) app = 1;
                            }}
                        }}"""
        p3_hdr = f"        for (int p = p_start; p < p_end; p++) {{\n            {load_c_only}"
        p3_new = "Xi[c]"
        p3_app = f"(v_new - {check_sv_p}) == 0"

    # --- Phase 2 (partner pass, strict S1 order) ---
    if use_reg_b:
        p2_b_upd = f"""                        if (dv > 0) {{
                            if (mag >= tKlim[k]) bad = 1;
                            ulong nb_ = {read_bg("ob", "o")} + dB;
{set_bg("ob", "o", "nb_", "                            ")}
                            if (nb_ >= 0x4000000000000000UL) bad = 1;
                        }} else {{
                            ulong nb_ = {read_bg("ob", "o")} - dB;
{set_bg("ob", "o", "nb_", "                            ")}
                        }}"""
    else:
        p2_b_upd = """                        if (dv > 0) {
                            if (mag >= tKlim[k]) bad = 1;
                            ulong nb_ = Bi[o] + dB;
                            Bi[o] = nb_;
                            if (nb_ >= 0x4000000000000000UL) bad = 1;
                        } else {
                            Bi[o] -= dB;
                        }"""
    p2_owner_body = f"""{p2_chg_chk}
                        if (app != 0) continue;
                        ulong dB = tK[k] * mag;
{p2_b_upd}
                        if (chg == 0) {{
                            ulong xo = (ulong)(uint)Xi[o];
                            ulong dG = xo * dB;
                            ulong a;
                            if (dv > 0) {{
                                if (!split_ok_fn(dB, xo)) bad = 1;
                                a = Wi[o] + dG;
                                if (a >= 0x4000000000000000UL) bad = 1;
                                gain += dG;
                                if (gain >= 0x4000000000000000UL) bad = 1;
                            }} else {{
                                a = Wi[o] - dG;
                            }}
                            setleaf_fn(Wi, o, a, {acc_args});
                        }}"""

    if not has_owners:
        phase2 = ""
    elif use_obmap:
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
                        int k = po_base + (int)popcount(mk{ow} & bel{ow});
{p2_owner_body}
                    }}
                }}""")
        phase2 = f"""{p2_hdr}
{mk_decls}
            if (({any_m}) != 0UL) {{
                ulong mag = (dv > 0) ? (ulong)(uint)dv : (ulong)(uint)(-dv);
{chr(10).join(ow_blocks)}
            }}
        }}"""
    elif use_psum_reg:
        phase2 = f"""{p2_hdr}
            ulong sb = ps_b[c];
            ulong hs = sb & psum;
            if (hs != 0UL) {{
                ulong mag = (dv > 0) ? (ulong)(uint)dv : (ulong)(uint)(-dv);
                int ps_base = (int)ps_r[c];
                while (hs != 0UL) {{
                    {bit_pop("hs", "w", "bel")}
                    int e0 = ps_base + (int)popcount(sb & bel);
                    ulong mk = pw_m[e0];
                    ulong m = mk & Pi[w];
                    if (m != 0UL) {{
                        int pw_base = (int)pw_r[e0];
                        while (m != 0UL) {{
                            {bit_pop("m", "bit", "below")}
                            int o = (int)((w << 6) + bit);
                            int k = pw_base + (int)popcount(mk & below);
{p2_owner_body}
                        }}
                    }}
                }}
            }}
        }}"""
    else:
        phase2 = f"""{p2_hdr}
            ulong mag = (dv > 0) ? (ulong)(uint)dv : (ulong)(uint)(-dv);
            for (int sw = 0; sw < {nsw}; sw++) {{
                ulong sb = ps_b[c * {nsw} + sw];
                ulong hs = sb & Pi[{nwords} + sw];
                if (hs != 0UL) {{
                    int ps_base = (int)ps_r[c * {nsw} + sw];
                    while (hs != 0UL) {{
                        {bit_pop("hs", "wb", "bel")}
                        int w = (sw << 6) + (int)wb;
                        int e0 = ps_base + (int)popcount(sb & bel);
                        ulong mk = pw_m[e0];
                        ulong m = mk & Pi[w];
                        if (m != 0UL) {{
                            int pw_base = (int)pw_r[e0];
                            while (m != 0UL) {{
                                {bit_pop("m", "bit", "below")}
                                int o = (w << 6) + (int)bit;
                                int k = pw_base + (int)popcount(mk & below);
{p2_owner_body}
                            }}
                        }}
                    }}
                }}
            }}
        }}"""

    # --- Phase 3 (changed species' own group + gen reactions) ---
    if has_owners and use_obmap:
        p3_own_calc = f"""                int _ob_c = (int)bs[c];
                ulong bc_ = 0UL;
                if (_ob_c >= 0) {{
                    if ({p3_app}) {{
                        bc_ = {scratchg_call};
{set_bg("_ob_c", "c", "bc_", "                        ")}
                    }} else {{
                        bc_ = {read_bg("_ob_c", "c")};
                    }}
                }}
                a = leafg_fn(v_new, c, Uc{hc_arg}, bc_, Tsp, bad);"""
    elif has_owners:
        p3_own_calc = f"""                if ({p3_app}) {{
                    Bi[c] = {scratchg_call};
                }}
                a = leafg_fn(v_new, c, Uc{hc_arg}, Bi[c], Tsp, bad);"""
    else:
        p3_own_calc = f"                a = leafg_fn(v_new, c, Uc{hc_arg}, Tsp, bad);"

    p3_gen = (
        f"""            for (int e = (int)sg_ptr[c]; e < (int)sg_ptr[c + 1]; e++) {{
                int gi_ = (int)sg_idx[e];
                ulong ag = propg_fn((int)gq[gi_], Xi, K, rp, ri, bad);
                ulong old_g = Wi[{ns + 1} + gi_];
                if (ag > old_g) {{
                    gain += (ag - old_g);
                    if (gain >= 0x4000000000000000UL) bad = 1;
                }}
                setleaf_fn(Wi, {ns + 1} + gi_, ag, {acc_args});
            }}"""
        if ngen > 0 else ""
    )

    phase3 = f"""{p3_hdr}
            int v_new = {p3_new};
            ulong a = 0UL;
            if (v_new > 0) {{
{p3_own_calc}
            }}
            ulong old = Wi[c];
            if (a > old) {{
                gain += (a - old);
                if (gain >= 0x4000000000000000UL) bad = 1;
            }}
            setleaf_fn(Wi, c, a, {acc_args});
{p3_gen}
        }}"""

    psum_load = f"    ulong psum = Pi[{nwords}];" if use_psum_reg else ""
    psum_store = f"    Pi[{nwords}] = psum;" if use_psum_reg else ""
    if use_obmap:
        g_ld = [f"    ulong opm{ow} = 0UL;" for ow in range(n_omw)]
        for ow in range(n_omw):
            lo_b = ow * 64
            hi_b = min(nown_real, (ow + 1) * 64)
            g_ld.append(
                f"    for (int _ob = {lo_b}; _ob < {hi_b}; _ob++) {{\n"
                f"        if (Xi[(int)bo[_ob]] > 0) opm{ow} |= (1UL << (uint)(_ob - {lo_b}));\n"
                f"    }}"
            )
        g_obm_load = "\n".join(g_ld)
    else:
        g_obm_load = ""
    if use_reg_b:
        reg_b_load = "\n".join(f"    ulong b_reg_{bi} = Bi[(int)bo[{bi}]];" for bi in range(nown_real))
        reg_b_store = "\n".join(f"    Bi[(int)bo[{bi}]] = b_reg_{bi};" for bi in range(nown_real))
    else:
        reg_b_load = ""
        reg_b_store = ""
    top_idx = off[nlev]

    walk_body = f"""    if (EV[gi] < 0L) return;
    long tauticks = scl.tauticks;
{table_decls()}
    device int* Xi = X + gi * {ns}L;
    device ulong* Pi = P + gi * {nwords + nsw}L;
    device ulong* Bi = B + gi * {ns}L;
    device ulong* Wi = W + gi * {w_stride}L;
    ulong s = S[gi];
    long t = 0L;
    long ev = 0L;
    ulong mx = 0UL;
    ulong tot = Wi[{top_idx}];
{psum_load}
{g_obm_load}
{reg_b_load}
    while (true) {{
        if (tot == 0UL) break;
        if (tot >= 0x4000000000000000UL) {{
            ev = -1099511627776L;
            break;
        }}
        if (tot > mx) mx = tot;
        s += 0x9E3779B97F4A7C15UL;
        ulong z1 = mix64(s);
{wait_step}
        if (t > tauticks) break;
        s += 0x9E3779B97F4A7C15UL;
        ulong r = mulhi(mix64(s), tot);
{chr(10).join(desc_lines)}
        s += 0x9E3779B97F4A7C15UL;
        {"ulong z3 = mix64(s);" if not use_gc_one else ""}
{sel_block}
        if (j < 0) {{
            ev = -2199023255552L;
            break;
        }}
        int bad = 0;
        ulong gain = 0UL;
{phase1}
{acc_decl}
{phase2}
{phase3}
{acc_flush}
        tot += droot;
        if (FC_DO_COUNT != 0L) CNT[gi * {max(nr, 1)}L + (long)j] += 1;
        ev++;
        if (bad != 0) {{
            ev = -1099511627776L;
            break;
        }}
    }}
    Wi[{top_idx}] = tot;
{psum_store}
{reg_b_store}
    S[gi] = s;
    if (ev < 0L) EV[gi] = ev;
    else EV[gi] += ev;
    if (mx > MX[gi]) MX[gi] = mx;"""

    out.append(f"""
kernel void k_walk_g(
    device int* X [[buffer(0)]],
    device ulong* P [[buffer(1)]],
    device ulong* B [[buffer(2)]],
    device ulong* W [[buffer(3)]],
    device ulong* S [[buffer(4)]],
    device long* EV [[buffer(5)]],
    device ulong* MX [[buffer(6)]],
    device int* CNT [[buffer(7)]],
    {tbl_qual} uchar* tbl [[buffer(8)]],
    constant _GuardScalars& scl [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{{
    if (gid >= scl.nwalkers) return;
    long gi = (long)gid;
{walk_body}
}}
""")
    return "\n".join(out)


class _MetalSpeciesGuardedPair(GpuKernelPair):
    """Specialized native Metal kernel pair for GpuEngine3(..., guard=True)."""

    _SCAL_PACK = struct.Struct("<qffII")

    def __init__(self, backend, LS, static_names_g: list[str], clock_mode: str,
                 nlog_c: np.ndarray, nlog_n: np.ndarray, scale_bits: int, counts: bool):
        L = LS.L
        self.L = L
        self.LS = LS
        self.counts = bool(counts)
        self.use_const = True
        self.use_split_w = False
        self.use_soa_x = False
        self.w_stride = _align16(int(L.nnodes))
        self.invs = float(np.float32(2.0 ** -scale_bits))
        has_homo = bool(L.Hc.any())
        has_owners = bool(L.n_pairs > 0)

        blob, self.t_off, tbl_types, pack_siv, use_gc_one, use_obmap, nown_real = _build_guarded_table_blob(
            LS, static_names_g, has_homo, has_owners
        )
        self.tbl_bytes = len(blob)
        self.tbl = backend.to_device(np.frombuffer(blob, np.uint8))
        tbl_qual = "constant" if self.tbl_bytes <= 65536 else "const device"

        msl = _emit_species_guarded_msl(
            LS, self.t_off, tbl_types, pack_siv, use_gc_one, use_obmap, nown_real, self.w_stride,
            clock_mode, nlog_c, nlog_n, self.invs, self.counts, tbl_qual=tbl_qual
        )
        self._msl = msl

        init_sig = [
            ("X", "array", "int", "i"), ("P", "array", "ulong", "Q"),
            ("B", "array", "ulong", "Q"), ("W", "array", "ulong", "Q"),
            ("tbl", "array", "uchar", "B"), ("scl", "bytes", "uchar", "B"),
        ]
        walk_sig = [
            ("X", "array", "int", "i"), ("P", "array", "ulong", "Q"),
            ("B", "array", "ulong", "Q"), ("W", "array", "ulong", "Q"),
            ("S", "array", "ulong", "Q"), ("EV", "array", "long", "q"),
            ("MX", "array", "ulong", "Q"), ("CNT", "array", "int", "i"),
            ("tbl", "array", "uchar", "B"), ("scl", "bytes", "uchar", "B"),
        ]
        self.k_init = _metal.MetalKernel(msl, "k_init_g", init_sig)
        self.k_walk_nocnt = _metal.MetalKernel(msl, "k_walk_g", walk_sig, function_constants=((0, 0),))
        self.k_walk_cnt = _metal.MetalKernel(msl, "k_walk_g", walk_sig, function_constants=((0, 1),))
        self.k_walk = self.k_walk_nocnt
        self._launch_lock = threading.RLock()

    def bytes_per_walker(self) -> int:
        L = self.L
        return L.ns * 4 + (L.nwords + L.nsw) * 8 + L.ns * 8 + self.w_stride * 8 + 32

    def scratch_shapes(self, n: int) -> dict:
        L = self.L
        return {
            "scratch_n": int(n),
            "pb_stride": _align16(n),
            "P": (int(n), L.nwords + L.nsw),
            "B": (int(n), L.ns),
            "W": (int(n), self.w_stride),
            "WT": (1, 1),
            "XT": (1, 1),
        }

    def _pack_scalars(self, tau: float, nwalkers: int, do_count: int) -> bytes:
        cs = clock_scale(tau)
        tt = clock_threshold(tau)
        cs_eff = _compute_clkscale_eff(cs, self.invs)
        return self._SCAL_PACK.pack(tt, cs, cs_eff, int(nwalkers), int(bool(do_count)))

    def run_segment(self, arrays: dict, n: int, tau: float, chunks: int, count: bool,
                    tpb: int, scratch_n: int, pb_stride: int,
                    gpu_sort: bool = False, schedule: str = "static",
                    refill_k: int = 64, persistent_blocks: int | None = None,
                    fuse: bool = False) -> tuple[float, float]:
        k_walk = self.k_walk_cnt if count else self.k_walk_nocnt
        blocks = (int(n) + int(tpb) - 1) // int(tpb)
        raw = self._pack_scalars(float(tau) / int(chunks), n, int(count))
        init_args = (arrays["X"], arrays["P"], arrays["B"], arrays["W"], self.tbl, raw)
        walk_args = (arrays["X"], arrays["P"], arrays["B"], arrays["W"],
                     arrays["S"], arrays["EV"], arrays["MX"], arrays["CNT"], self.tbl, raw)
        with self._launch_lock:
            if fuse:
                steps = [(self.k_init, blocks, int(tpb), init_args)]
                steps.extend([(k_walk, blocks, int(tpb), walk_args)] * int(chunks))
                t0 = time.perf_counter()
                _metal.dispatch_sequence(steps)
                return 0.0, time.perf_counter() - t0
            t0 = time.perf_counter()
            self.k_init[blocks, int(tpb)](*init_args)
            t_init = time.perf_counter() - t0
            t0 = time.perf_counter()
            if int(chunks) > 1:
                _metal.dispatch_sequence([(k_walk, blocks, int(tpb), walk_args)] * int(chunks))
            else:
                k_walk[blocks, int(tpb)](*walk_args)
            dt = time.perf_counter() - t0
            return t_init, dt

    def launch_init(self, blocks, tpb, arrays: dict, scalars: dict):
        raw = self._pack_scalars(scalars.get("tau", 1.0), int(scalars["nwalkers"]), int(scalars.get("do_count", 0)))
        with self._launch_lock:
            self.k_init[int(blocks), int(tpb)](arrays["X"], arrays["P"], arrays["B"], arrays["W"], self.tbl, raw)

    def launch_walk(self, blocks, tpb, arrays: dict, scalars: dict):
        do_cnt = int(scalars.get("do_count", 0))
        k_walk = self.k_walk_cnt if do_cnt else self.k_walk_nocnt
        raw = self._pack_scalars(scalars.get("tau", 1.0), int(scalars["nwalkers"]), do_cnt)
        with self._launch_lock:
            k_walk[int(blocks), int(tpb)](
                arrays["X"], arrays["P"], arrays["B"], arrays["W"],
                arrays["S"], arrays["EV"], arrays["MX"], arrays["CNT"], self.tbl, raw
            )


def build_metal_species_guarded_pair(backend, model, LS, static_names_g: list[str],
                                     clock_mode: str, nlog_c: np.ndarray, nlog_n: np.ndarray,
                                     counts: bool) -> _MetalSpeciesGuardedPair:
    """Build (or fetch cached) specialized native Metal kernel pair for Layout3S (guard=True)."""
    L = LS.L
    h = hashlib.blake2b(digest_size=16)
    h.update(f"guard|{bool(counts)}|{model.scale_bits}|{L.bshift}|{L.nlev}|{clock_mode}|".encode())
    for nm, arr in zip(static_names_g, LS.static()):
        a = np.ascontiguousarray(arr)
        h.update(f"{nm}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    key = ("metal_species_guard_v1", h.hexdigest())
    with _SPECIES_CACHE_LOCK:
        pair = _SPECIES_CACHE.get(key)
        if pair is None:
            pair = _MetalSpeciesGuardedPair(
                backend, LS, static_names_g, clock_mode, nlog_c, nlog_n, model.scale_bits, counts
            )
            _SPECIES_CACHE[key] = pair
        return pair
