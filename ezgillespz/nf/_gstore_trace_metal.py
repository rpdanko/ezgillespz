"""Apple Metal backend for exact rule-level causal trace recording on `ezgillespz.nf.gstore`."""

from __future__ import annotations

import threading

from ezgillespz import _metal
from ezgillespz.nf import _gstore_metal as _gm

_WALK_TRACE_SIG = [
    ("state",   "array", "uchar", "B"),
    ("tbl",     "array", "uchar", "B"),
    ("prm",     "array", "uchar", "B"),
    ("tr_head", "array", "long",  "q"),
    ("tr_rule", "array", "int",   "i"),
    ("tr_time", "array", "ulong", "Q"),
    ("tr_m0",   "array", "int",   "i"),
    ("tr_m1",   "array", "int",   "i"),
    ("tr_m2",   "array", "int",   "i"),
    ("tr_m3",   "array", "int",   "i"),
    ("tr_wmod", "array", "int",   "i"),
    ("tr_prm",  "array", "ulong", "Q"),
]

_TRACE_KERNELS: dict = {}
_TRACE_SPEC_CACHE: dict = {}
_TRACE_LOCK = threading.Lock()


def emit_trace_msl(bud: int, jmax: int) -> str:
    """Emit MSL for `k_init` and `k_walk_trace` (exact molecule-level causal trace recording)."""
    src = _gm.emit_msl((0, 0, 0, 0, 0), bud, jmax, compact=0, lanes=1)

    old_sig = (
        "kernel void k_walk(\n"
        "    device uchar* state [[buffer(0)]],\n"
        "    constant uchar* tbl [[buffer(1)]],\n"
        "    constant GStoreParams& prm [[buffer(2)]],\n"
        "#if HAS_PARAMS\n"                              # gstore_params' table: never present here (params=0),
        "    const device uchar* ptbl [[buffer(3)]],\n"   # and this kernel uses buffer 3 itself
        "#endif\n"
        "    uint gid [[thread_position_in_grid]])"
    )
    new_sig = (
        "kernel void k_walk_trace(\n"
        "    device uchar* state [[buffer(0)]],\n"
        "    constant uchar* tbl [[buffer(1)]],\n"
        "    constant GStoreParams& prm [[buffer(2)]],\n"
        "    device long* tr_head [[buffer(3)]],\n"
        "    device int* tr_rule [[buffer(4)]],\n"
        "    device ulong* tr_time [[buffer(5)]],\n"
        "    device int* tr_m0 [[buffer(6)]],\n"
        "    device int* tr_m1 [[buffer(7)]],\n"
        "    device int* tr_m2 [[buffer(8)]],\n"
        "    device int* tr_m3 [[buffer(9)]],\n"
        "    device int* tr_wmod [[buffer(10)]],\n"
        "    constant ulong* tr_prm [[buffer(11)]],\n"
        "    uint gid [[thread_position_in_grid]])"
    )
    assert old_sig in src, "k_walk signature not found in COOP=0 MSL"
    src = src.replace(old_sig, new_sig, 1)

    # Capture all matched molecules (anchors + bond/context partners) and write-mask right after dirty_mols()
    old_dirty = "        int nd = dirty_mols(ctx, i, nt);"
    new_dirty = (
        "        int nd = dirty_mols(ctx, i, nt);\n"
        "        int tm0 = -1, tm1 = -1, tm2 = -1, tm3 = -1, twm = 0;\n"
        "        long tr_len_cur = (long)tr_prm[1];\n"
        "        if (tr_len_cur > 0L) {\n"
        "            int p0_t = R_PAT_PTR[r * 2];\n"
        "            int s0_t = SEL[0];\n"
        "            tm0 = div_nc(ctx, s0_t);\n"
        "            if (P_KIND_PTR[p0_t] == 1) {\n"
        "                int pr0_t = (int)PR[s0_t];\n"
        "                if (pr0_t >= 0) {\n"
        "                    int c1 = div_nc(ctx, pr0_t);\n"
        "                    if (c1 != tm0) tm1 = c1;\n"
        "                }\n"
        "            }\n"
        "            if (R_KIND_PTR[r] != 1) {\n"
        "                int p1_t = R_PAT_PTR[r * 2 + 1];\n"
        "                int s1_t = SEL[1];\n"
        "                int c2 = div_nc(ctx, s1_t);\n"
        "                if (c2 != tm0 && c2 != tm1) tm2 = c2;\n"
        "                if (P_KIND_PTR[p1_t] == 1) {\n"
        "                    int pr1_t = (int)PR[s1_t];\n"
        "                    if (pr1_t >= 0) {\n"
        "                        int c3 = div_nc(ctx, pr1_t);\n"
        "                        if (c3 != tm0 && c3 != tm1 && c3 != tm2) tm3 = c3;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            int NC_t = GET_NC();\n"
        "            device const char* ST_t = ST_PTR + (long)i * (long)ctx.p->NSITE;\n"
        "            for (int sl_c = 0; sl_c < 2; ++sl_c) {\n"
        "                if (sl_c == 1 && R_KIND_PTR[r] == 1) break;\n"
        "                int pc_t = R_PAT_PTR[r * 2 + sl_c];\n"
        "                int sc_t = SEL[sl_c];\n"
        "                int mc_t = div_nc(ctx, sc_t);\n"
        "                int tc_t = MTYPE_PTR[mc_t];\n"
        "                int ncc_t = T_NC_PTR[tc_t];\n"
        "                int xe0 = X_PTR_PTR[2 * pc_t];\n"
        "                int xe1 = X_PTR_PTR[2 * pc_t + 1];\n"
        "                for (int ex = xe0; ex < xe1; ++ex) {\n"
        "                    if (X_BK_PTR[ex] == 2) {\n"
        "                        int nidx = X_NAME_PTR[ex];\n"
        "                        ulong smx = X_SM_PTR[ex];\n"
        "                        for (int cx = 0; cx < ncc_t; ++cx) {\n"
        "                            int sxt = mc_t * NC_t + cx;\n"
        "                            if (sxt == sc_t) continue;\n"
        "                            if (C_NAME_PTR[tc_t * NC_t + cx] != nidx) continue;\n"
        "                            if (((smx >> (ulong)(int)ST_t[sxt]) & 1UL) == 0UL) continue;\n"
        "                            int prxt = (int)PR[sxt];\n"
        "                            if (prxt >= 0) {\n"
        "                                int cmx = div_nc(ctx, prxt);\n"
        "                                if (cmx != tm0 && cmx != tm1 && cmx != tm2 && cmx != tm3) {\n"
        "                                    if (tm1 < 0) tm1 = cmx;\n"
        "                                    else if (tm2 < 0) tm2 = cmx;\n"
        "                                    else if (tm3 < 0) tm3 = cmx;\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                if (P_KIND_PTR[pc_t] == 1) {\n"
        "                    int s1c = (int)PR[sc_t];\n"
        "                    if (s1c >= 0) {\n"
        "                        int m1c = div_nc(ctx, s1c);\n"
        "                        int t1c = MTYPE_PTR[m1c];\n"
        "                        int nc1 = T_NC_PTR[t1c];\n"
        "                        int ye0 = X_PTR_PTR[2 * pc_t + 1];\n"
        "                        int ye1 = X_PTR_PTR[2 * pc_t + 2];\n"
        "                        for (int ey = ye0; ey < ye1; ++ey) {\n"
        "                            if (X_BK_PTR[ey] == 2) {\n"
        "                                int nidy = X_NAME_PTR[ey];\n"
        "                                ulong smy = X_SM_PTR[ey];\n"
        "                                for (int cy = 0; cy < nc1; ++cy) {\n"
        "                                    int syt = m1c * NC_t + cy;\n"
        "                                    if (syt == s1c) continue;\n"
        "                                    if (C_NAME_PTR[t1c * NC_t + cy] != nidy) continue;\n"
        "                                    if (((smy >> (ulong)(int)ST_t[syt]) & 1UL) == 0UL) continue;\n"
        "                                    int pryt = (int)PR[syt];\n"
        "                                    if (pryt >= 0) {\n"
        "                                        int cmy = div_nc(ctx, pryt);\n"
        "                                        if (cmy != tm0 && cmy != tm1 && cmy != tm2 && cmy != tm3) {\n"
        "                                            if (tm1 < 0) tm1 = cmy;\n"
        "                                            else if (tm2 < 0) tm2 = cmy;\n"
        "                                            else if (tm3 < 0) tm3 = cmy;\n"
        "                                        }\n"
        "                                    }\n"
        "                                }\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            for (int qw = 0; qw < nt; ++qw) {\n"
        "                int dmw = (int)DIR[qw];\n"
        "                if (tm0 >= 0 && dmw == tm0) twm |= 1;\n"
        "                if (tm1 >= 0 && dmw == tm1) twm |= 2;\n"
        "                if (tm2 >= 0 && dmw == tm2) twm |= 4;\n"
        "                if (tm3 >= 0 && dmw == tm3) twm |= 8;\n"
        "            }\n"
        "        }"
    )
    assert old_dirty in src, "dirty_mols anchor not found in COOP=0 MSL"
    src = src.replace(old_dirty, new_dirty, 1)

    old_tail = (
        "        if (tail_update(ctx, i, r, nd, nt) != 0) {\n"
        "            ev = OVERFLOW_FLAG;\n"
        "            break;\n"
        "        }\n"
        "        ev += 1L;"
    )
    new_tail = (
        "        if (tail_update(ctx, i, r, nd, nt) != 0) {\n"
        "            ev = OVERFLOW_FLAG;\n"
        "            break;\n"
        "        }\n"
        "        if (tr_len_cur > 0L) {\n"
        "            long hd = tr_head[i];\n"
        "            long slot = hd % tr_len_cur;\n"
        "            long toff = (long)i * tr_len_cur + slot;\n"
        "            tr_rule[toff] = r;\n"
        "            tr_time[toff] = f64_add(tr_prm[0], t);\n"
        "            tr_m0[toff] = tm0;\n"
        "            tr_m1[toff] = tm1;\n"
        "            tr_m2[toff] = tm2;\n"
        "            tr_m3[toff] = tm3;\n"
        "            tr_wmod[toff] = twm;\n"
        "            tr_head[i] = hd + 1L;\n"
        "        }\n"
        "        ev += 1L;"
    )
    assert old_tail in src, "tail_update block not found in COOP=0 MSL"
    src = src.replace(old_tail, new_tail, 1)
    return src


def metal_trace_kernels(bud: int, jmax: int, gm=None):
    """Compile and cache `(k_init, k_walk_trace)` specialized for `gm`."""
    base_key = (int(bud), int(jmax))
    base = _TRACE_KERNELS.get(base_key)
    if base is None:
        with _TRACE_LOCK:
            base = _TRACE_KERNELS.get(base_key)
            if base is None:
                src = emit_trace_msl(base_key[0], base_key[1])
                k_init = _metal.MetalKernel(src, "k_init", _gm._INIT_SIG)
                k_walk = _metal.MetalKernel(src, "k_walk_trace", _WALK_TRACE_SIG)
                base = (k_init, k_walk)
                _TRACE_KERNELS[base_key] = base

    k_init_b, k_walk_b = base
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
    spec = _TRACE_SPEC_CACHE.get(spec_key)
    if spec is None:
        with _TRACE_LOCK:
            spec = _TRACE_SPEC_CACHE.get(spec_key)
            if spec is None:
                spec = (k_init_b.specialize(fc), k_walk_b.specialize(fc))
                _TRACE_SPEC_CACHE[spec_key] = spec
    return spec
