"""Exact rule-level causal trace recording and causal-precedence DAGs on `ezgillespz.nf.gstore`.

Records bounded per-walker event ring buffers directly inside the `gstore` walk loop on
CPU, CUDA, and Apple Metal, bit-identical across all three backends and trajectory-identical
to `ezgillespz.nf.gstore.Engine`.

For every rule firing, records ALL molecules participating in the rule match (both reactant
anchor molecules, both bond-partner molecules of 2-molecule patterns including unbind partners
and read-only rule-context partners), together with a bitmask distinguishing molecules
directly modified by rule operations from read-only context molecules.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
import time

import numpy as np

from ezgillespz.nf import gstore as _gs
from ezgillespz.nf import rule_kernel as _rk

I64 = np.int64
I32 = np.int32
U = _gs.U
T = _gs.T

_TRACE_KERNELS: dict = {}


@dataclass(frozen=True)
class TraceEvent:
    """One recorded rule firing with exact molecule-level provenance."""
    time: float
    rule_idx: int
    rule_name: str
    molecules: tuple[int, ...]
    written_molecules: tuple[int, ...]


def _walk_trace_src() -> str:
    """Derive `walk_trace` from `gstore.KSRC`'s `walk` so trajectories stay bit-identical."""
    src = _gs.KSRC
    idx = src.index("\ndef walk(")
    end = src.index("\ndef run_init(", idx)
    wsrc = src[idx:end]

    wsrc = wsrc.replace(
        "def walk(i, s, tau, ",
        "def walk_trace(i, s, tau, t_base, TR_HEAD, TR_RULE, TR_TIME, TR_M0, TR_M1, TR_M2, TR_M3, TR_WMOD, TR_LEN, ",
        1,
    )

    # Capture all matched molecules (anchors + bond/context partners) and write-mask BEFORE ops mutate PR.
    old_anchor = "        nd = dirty(i, PR, DIR, NC, mtype, t_nc, nt)"
    new_anchor = (
        "        nd = dirty(i, PR, DIR, NC, mtype, t_nc, nt)\n"
        "        tm0 = I32(-1)\n"
        "        tm1 = I32(-1)\n"
        "        tm2 = I32(-1)\n"
        "        tm3 = I32(-1)\n"
        "        twm = I32(0)\n"
        "        if TR_LEN > I64(0):\n"
        "            p0_t = I64(r_pat[r, 0])\n"
        "            s0_t = I64(SEL[i, 0])\n"
        "            tm0 = I32(s0_t // NC)\n"
        "            if p_kind[p0_t] == 1:\n"
        "                pr0_t = I64(PR[i, s0_t])\n"
        "                if pr0_t >= 0:\n"
        "                    cand1 = I32(pr0_t // NC)\n"
        "                    if cand1 != tm0:\n"
        "                        tm1 = cand1\n"
        "            if r_kind[r] != 1:\n"
        "                p1_t = I64(r_pat[r, 1])\n"
        "                s1_t = I64(SEL[i, 1])\n"
        "                cand2 = I32(s1_t // NC)\n"
        "                if cand2 != tm0 and cand2 != tm1:\n"
        "                    tm2 = cand2\n"
        "                if p_kind[p1_t] == 1:\n"
        "                    pr1_t = I64(PR[i, s1_t])\n"
        "                    if pr1_t >= 0:\n"
        "                        cand3 = I32(pr1_t // NC)\n"
        "                        if cand3 != tm0 and cand3 != tm1 and cand3 != tm2:\n"
        "                            tm3 = cand3\n"
        "            # Also capture bonded partners required by !+ (x_bk == 2) rule-context constraints (anchor end)\n"
        "            for sl_c in range(2):\n"
        "                if sl_c == 1 and r_kind[r] == 1:\n"
        "                    break\n"
        "                pc_t = I64(r_pat[r, sl_c])\n"
        "                sc_t = I64(SEL[i, sl_c])\n"
        "                mc_t = sc_t // NC\n"
        "                tc_t = I64(mtype[mc_t])\n"
        "                ncc_t = I64(t_nc[tc_t])\n"
        "                for e_x in range(I64(x_ptr[2 * pc_t]), I64(x_ptr[2 * pc_t + 1])):\n"
        "                    if I64(x_bk[e_x]) == 2:\n"
        "                        nid_x = I32(x_name[e_x])\n"
        "                        sm_x = x_sm[e_x]\n"
        "                        for c_x in range(ncc_t):\n"
        "                            sx_t = mc_t * NC + c_x\n"
        "                            if sx_t == sc_t:\n"
        "                                continue\n"
        "                            if c_name[tc_t, c_x] != nid_x:\n"
        "                                continue\n"
        "                            if ((sm_x >> U(I64(ST[i, sx_t]))) & U1) == UZERO:\n"
        "                                continue\n"
        "                            prx_t = I64(PR[i, sx_t])\n"
        "                            if prx_t >= 0:\n"
        "                                cm_x = I32(prx_t // NC)\n"
        "                                if cm_x != tm0 and cm_x != tm1 and cm_x != tm2 and cm_x != tm3:\n"
        "                                    if tm1 < I32(0):\n"
        "                                        tm1 = cm_x\n"
        "                                    elif tm2 < I32(0):\n"
        "                                        tm2 = cm_x\n"
        "                                    elif tm3 < I32(0):\n"
        "                                        tm3 = cm_x\n"
        "                # ... and on a bond pattern's partner end (x_ptr[2p+1]..x_ptr[2p+2], checked by match() on m1)\n"
        "                if p_kind[pc_t] == 1:\n"
        "                    s1c_t = I64(PR[i, sc_t])\n"
        "                    if s1c_t >= 0:\n"
        "                        m1c_t = s1c_t // NC\n"
        "                        t1c_t = I64(mtype[m1c_t])\n"
        "                        nc1_t = I64(t_nc[t1c_t])\n"
        "                        for e_y in range(I64(x_ptr[2 * pc_t + 1]), I64(x_ptr[2 * pc_t + 2])):\n"
        "                            if I64(x_bk[e_y]) == 2:\n"
        "                                nid_y = I32(x_name[e_y])\n"
        "                                sm_y = x_sm[e_y]\n"
        "                                for c_y in range(nc1_t):\n"
        "                                    sy_t = m1c_t * NC + c_y\n"
        "                                    if sy_t == s1c_t:\n"
        "                                        continue\n"
        "                                    if c_name[t1c_t, c_y] != nid_y:\n"
        "                                        continue\n"
        "                                    if ((sm_y >> U(I64(ST[i, sy_t]))) & U1) == UZERO:\n"
        "                                        continue\n"
        "                                    pry_t = I64(PR[i, sy_t])\n"
        "                                    if pry_t >= 0:\n"
        "                                        cm_y = I32(pry_t // NC)\n"
        "                                        if cm_y != tm0 and cm_y != tm1 and cm_y != tm2 and cm_y != tm3:\n"
        "                                            if tm1 < I32(0):\n"
        "                                                tm1 = cm_y\n"
        "                                            elif tm2 < I32(0):\n"
        "                                                tm2 = cm_y\n"
        "                                            elif tm3 < I32(0):\n"
        "                                                tm3 = cm_y\n"
        "            for q_w in range(nt):\n"
        "                dm_w = DIR[i, q_w]\n"
        "                if tm0 >= I32(0) and dm_w == tm0:\n"
        "                    twm = twm | I32(1)\n"
        "                if tm1 >= I32(0) and dm_w == tm1:\n"
        "                    twm = twm | I32(2)\n"
        "                if tm2 >= I32(0) and dm_w == tm2:\n"
        "                    twm = twm | I32(4)\n"
        "                if tm3 >= I32(0) and dm_w == tm3:\n"
        "                    twm = twm | I32(8)"
    )
    assert old_anchor in wsrc, "dirty anchor not found in gstore.walk"
    wsrc = wsrc.replace(old_anchor, new_anchor, 1)

    old_tail = (
        "        if set_rates(i, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L) != 0:\n"
        "            ev = OVERFLOW\n"
        "            break\n"
        "        ev += 1"
    )
    new_tail = (
        "        if set_rates(i, NIMG, DD, CUM, P, R, NB, r_pat, r_kind, r_K, r_sh, r_L) != 0:\n"
        "            ev = OVERFLOW\n"
        "            break\n"
        "        if TR_LEN > I64(0):\n"
        "            hd = TR_HEAD[i]\n"
        "            slot = hd % TR_LEN\n"
        "            TR_RULE[i, slot] = I32(r)\n"
        "            TR_TIME[i, slot] = t_base + t\n"
        "            TR_M0[i, slot] = tm0\n"
        "            TR_M1[i, slot] = tm1\n"
        "            TR_M2[i, slot] = tm2\n"
        "            TR_M3[i, slot] = tm3\n"
        "            TR_WMOD[i, slot] = twm\n"
        "            TR_HEAD[i] = hd + I64(1)\n"
        "        ev += 1"
    )
    assert old_tail in wsrc, "set_rates tail block not found in gstore.walk"
    wsrc = wsrc.replace(old_tail, new_tail, 1)
    return wsrc


_ARGS = _gs._ARGS

_CPU_TRACE_DRIVER = """
def cpu_walk_trace(S, EV, MX, NUL, DRW, TR_HEAD, TR_RULE, TR_TIME, TR_M0, TR_M1, TR_M2, TR_M3, TR_WMOD, TR_LEN, tau, t_base, %s):
    for i in prange(S.shape[0]):
        if EV[i] < 0:
            continue
        s, ev, mx, nu, dr = walk_trace(i, S[i], tau, t_base, TR_HEAD, TR_RULE, TR_TIME, TR_M0, TR_M1, TR_M2, TR_M3, TR_WMOD, TR_LEN, %s)
        S[i] = s
        if ev < 0:
            EV[i] = ev
        else:
            EV[i] += ev
        if mx > MX[i]:
            MX[i] = mx
        NUL[i] += nu
        DRW[i] += dr


def cpu_init(EV, %s):
    for i in prange(EV.shape[0]):
        if run_init(i, %s) != 0:
            EV[i] = OVERFLOW
""" % (_ARGS, _ARGS, _ARGS, _ARGS)

_GPU_TRACE_DRIVER = """
def k_walk_trace(S, EV, MX, NUL, DRW, TR_HEAD, TR_RULE, TR_TIME, TR_M0, TR_M1, TR_M2, TR_M3, TR_WMOD, TR_LEN, tau, t_base, %s):
    i = cuda.grid(1)
    if i < S.shape[0]:
        if EV[i] >= 0:
            s, ev, mx, nu, dr = walk_trace(i, S[i], tau, t_base, TR_HEAD, TR_RULE, TR_TIME, TR_M0, TR_M1, TR_M2, TR_M3, TR_WMOD, TR_LEN, %s)
            S[i] = s
            if ev < 0:
                EV[i] = ev
            else:
                EV[i] += ev
            if mx > MX[i]:
                MX[i] = mx
            NUL[i] += nu
            DRW[i] += dr
""" % (_ARGS, _ARGS)


def _cpu_trace_kernels():
    key = ("cpu", _gs.NRT, _gs.BUD)
    if key not in _TRACE_KERNELS:
        import numba as nb
        jit = nb.njit(error_model="numpy", _nrt=_gs.NRT)
        env = _gs._env(jit, (0, 0, 0, 0, 0), gpu=False)
        exec(_walk_trace_src(), env)
        env["walk_trace"] = jit(env["walk_trace"])
        env["prange"] = nb.prange
        exec(_CPU_TRACE_DRIVER, env)
        _TRACE_KERNELS[key] = (
            nb.njit(parallel=True, error_model="numpy", _nrt=_gs.NRT)(env["cpu_walk_trace"]),
            nb.njit(parallel=True, error_model="numpy", _nrt=_gs.NRT)(env["cpu_init"]),
        )
    return _TRACE_KERNELS[key]


def _cuda_trace_kernels():
    """Compile CUDA trace kernel using the same compilation path as `gstore.gpu_kernels`."""
    key = ("cuda", _gs.BUD)
    if key not in _TRACE_KERNELS:
        from numba import cuda
        jit = cuda.jit(device=True)
        env = _gs._env(jit, (0, 0, 0, 0, 0), gpu=True)
        exec(_walk_trace_src(), env)
        env["walk_trace"] = jit(env["walk_trace"])
        env["cuda"] = cuda
        exec(_GPU_TRACE_DRIVER, env)
        _TRACE_KERNELS[key] = cuda.jit(env["k_walk_trace"])
    return _TRACE_KERNELS[key]


def _f64_to_u64_bits(v: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(v)))[0]


class GStoreTraceEngine:
    """Exact network-free graph-store simulator with bounded rule-level causal trace recording.

    Maintains bit-identical trajectories and trace buffers across `device="cpu"`, `"cuda"`,
    `"metal"`, `"hip"`, or `"gpu"`, and is trajectory-identical to `ezgillespz.nf.gstore.Engine`.
    """

    def __init__(
        self,
        gm: _gs.GStoreModel,
        n: int,
        seed: int = 1,
        device: str = "cpu",
        tpb: int | None = None,
        trace_len: int = 1024,
    ):
        if int(trace_len) < 0:
            raise ValueError(f"trace_len must be >= 0, got {trace_len}")
        gpu_be = _gs._resolve_gpu_backend(device, hip=True)
        if tpb is None:
            tpb = 32 if gpu_be in ("metal", "hip") else 128
        self.gm = gm
        self.n = int(n)
        self.device = device
        self._gpu_backend = gpu_be
        self.tpb = int(tpb)
        self.trace_len = int(trace_len)
        self._tr_alloc = max(self.trace_len, 1)
        self.t = 0.0
        self.kernel_seconds = 0.0
        self.gpu_seconds = 0.0

        NM, NC, P, R, NB = gm.NM, gm.NC, gm.P, gm.R, gm.NB
        self._static = tuple(gm.tab[k.strip()] for k in _gs.STATIC.split(","))
        self._dims = (I64(NM), I64(NC), I64(P), I64(R), I64(NB), gm.invs)

        if gpu_be in ("metal", "hip"):
            from ezgillespz.nf import _gstore_metal as gm_metal
            from ezgillespz.nf import _gstore_trace_metal as gm_tr
            _metal, self._kernel, self._wrote = _gs._metal_runtime(gpu_be, type(self).__name__)
            self._metal = _metal
            self._gm_metal = gm_metal
            self._gm_tr = gm_tr
            self._m_state, views, self._m_state_offs = gm_metal.alloc_packed_state(gm, self.n, zero=True, rt=_metal)
            for k, v in views.items():
                setattr(self, k, v)
            self.S[:] = _rk.seeds_for(self.n, seed)
            self._m_tbl, self._m_tbl_offs = gm_metal.pack_static_tables(gm, rt=_metal)
            self._m_prm = _metal.device_array(gm_metal._PARAM_STRUCT_BYTES, np.uint8, zero=False)
            self._m_prm_view = self._m_prm._mapped_view()

            na = max(self.n, 1)
            self._m_tr_head = _metal.device_array(na, np.int64, zero=True)
            self._m_tr_rule = _metal.device_array((na, self._tr_alloc), np.int32, zero=True)
            self._m_tr_time = _metal.device_array((na, self._tr_alloc), np.uint64, zero=True)
            self._m_tr_m0 = _metal.device_array((na, self._tr_alloc), np.int32, zero=True)
            self._m_tr_m1 = _metal.device_array((na, self._tr_alloc), np.int32, zero=True)
            self._m_tr_m2 = _metal.device_array((na, self._tr_alloc), np.int32, zero=True)
            self._m_tr_m3 = _metal.device_array((na, self._tr_alloc), np.int32, zero=True)
            self._m_tr_wmod = _metal.device_array((na, self._tr_alloc), np.int32, zero=True)
            self._m_tr_prm = _metal.device_array(2, np.uint64, zero=True)
            self._m_tr_prm_view = self._m_tr_prm._mapped_view()
            self._m_tr = (self._m_tr_head, self._m_tr_rule, self._m_tr_time, self._m_tr_m0, self._m_tr_m1, self._m_tr_m2,
                          self._m_tr_m3, self._m_tr_wmod)
            _gs._keep_views(gpu_be, self._m_state, *self._m_tr)

            self.TR_HEAD = self._m_tr_head._mapped_view()[:self.n]
            self.TR_RULE = self._m_tr_rule._mapped_view()[:self.n, :self._tr_alloc]
            self._TR_TIME_U64 = self._m_tr_time._mapped_view()[:self.n, :self._tr_alloc]
            self.TR_TIME = self._TR_TIME_U64.view(np.float64)
            self.TR_M0 = self._m_tr_m0._mapped_view()[:self.n, :self._tr_alloc]
            self.TR_M1 = self._m_tr_m1._mapped_view()[:self.n, :self._tr_alloc]
            self.TR_M2 = self._m_tr_m2._mapped_view()[:self.n, :self._tr_alloc]
            self.TR_M3 = self._m_tr_m3._mapped_view()[:self.n, :self._tr_alloc]
            self.TR_WMOD = self._m_tr_wmod._mapped_view()[:self.n, :self._tr_alloc]
            self.TR_M0.fill(-1)
            self.TR_M1.fill(-1)
            self.TR_M2.fill(-1)
            self.TR_M3.fill(-1)

            if self.n > 0:
                pbytes = gm_metal.pack_params(self._m_state_offs, self._m_tbl_offs, gm, self.n, 0.0)
                self._m_prm_view[:] = np.frombuffer(pbytes, dtype=np.uint8)
                self._wrote(self._m_prm)
                k_init, _ = map(self._kernel, gm_tr.metal_trace_kernels(_gs.BUD, _gs.JMAX, gm=gm))
                blocks = (self.n + self.tpb - 1) // self.tpb
                k_init[blocks, self.tpb](self._m_state, self._m_tbl, self._m_prm, self._m_state)
            return

        self.ST = np.tile(gm.st0, (self.n, 1))
        self.PR = -np.ones((self.n, NM * NC), I32)
        self.CX = np.tile(np.arange(NM, dtype=I32), (self.n, 1))
        self.CS = np.ones((self.n, NM), I32)
        self.CM = np.zeros((self.n, NM * P), I32)
        self.MK = np.zeros((self.n, NM * P), I32)
        self.IMG = -np.ones((self.n, max(gm.NIMGS, 1)), I32)
        self.IPOS = -np.ones((self.n, max(gm.NIMGS, 1)), I32)
        self.NIMG = np.zeros((self.n, P), I32)
        self.DD = np.zeros((self.n, R), I64)
        self.CUM = np.zeros((self.n, R + NB + 1), U)
        self.LF = np.zeros((self.n, NM), I32)
        self.NLF = np.zeros(self.n, I32)
        self.QQ = np.zeros((self.n, NM), I32)
        self.MKS = np.zeros((self.n, NM), I64)
        self.STM = np.zeros(self.n, I64)
        self.DIR = np.zeros((self.n, gm.DMAX), I32)
        self.SEL = np.zeros((self.n, 2), I32)
        self.JS = np.zeros((self.n, gm.CMAX), I32)
        self.VIS = np.zeros(self.n, I64)
        self.VMX = np.zeros(self.n, I64)
        self.VHI = np.zeros((self.n, 32), I64)
        self.UPS = np.tile(np.arange(NM, dtype=I32), (self.n, 1))
        self.NCP = np.zeros(self.n, I64)
        self.NMT = np.zeros((self.n, 3), I64)
        self.S = _rk.seeds_for(self.n, seed)
        self.EV = np.zeros(self.n, I64)
        self.MX = np.zeros(self.n, U)
        self.NUL = np.zeros(self.n, I64)
        self.DRW = np.zeros(self.n, I64)

        self.TR_HEAD = np.zeros(self.n, I64)
        self.TR_RULE = np.zeros((self.n, self._tr_alloc), I32)
        self.TR_TIME = np.zeros((self.n, self._tr_alloc), np.float64)
        self.TR_M0 = -np.ones((self.n, self._tr_alloc), I32)
        self.TR_M1 = -np.ones((self.n, self._tr_alloc), I32)
        self.TR_M2 = -np.ones((self.n, self._tr_alloc), I32)
        self.TR_M3 = -np.ones((self.n, self._tr_alloc), I32)
        self.TR_WMOD = np.zeros((self.n, self._tr_alloc), I32)

        _, cpu_init = _cpu_trace_kernels()
        cpu_init(self.EV, *self._st(), *self._dims, *self._static)
        if gpu_be == "cuda":
            from numba import cuda
            self._cuda = cuda
            self._d = {k: cuda.to_device(getattr(self, k)) for k in self.state_names()}
            for k in self._trace_names():
                self._d[k] = cuda.to_device(getattr(self, k))
            self._dstatic = tuple(cuda.to_device(a) if isinstance(a, np.ndarray) else a for a in self._static)

    def _st(self):
        return [getattr(self, k.strip()) for k in _gs.STATE.split(",")]

    def _trace_names(self):
        return ("TR_HEAD", "TR_RULE", "TR_TIME", "TR_M0", "TR_M1", "TR_M2", "TR_M3", "TR_WMOD")

    def state_names(self):
        return ("S", "EV", "MX", "NUL", "DRW") + tuple(x.strip() for x in _gs.STATE.split(","))

    def reset_trace(self):
        """Clear trace ring buffers without altering trajectory state."""
        self.TR_HEAD.fill(0)
        self.TR_RULE.fill(0)
        self.TR_TIME.fill(0.0)
        self.TR_M0.fill(-1)
        self.TR_M1.fill(-1)
        self.TR_M2.fill(-1)
        self.TR_M3.fill(-1)
        self.TR_WMOD.fill(0)
        if self._gpu_backend in ("metal", "hip"):
            self._wrote(*self._m_tr)
        if self._gpu_backend == "cuda":
            for k in self._trace_names():
                self._d[k].copy_to_device(getattr(self, k))

    def run(self, tau: float, chunks: int = 1):
        """Advance every walker by `tau` while recording rule-level causal traces."""
        from .._inputs import segment_args
        segment_args(None, 0, tau, chunks)
        chunks = int(chunks)
        h = float(tau) / chunks
        if self._gpu_backend in ("metal", "hip"):
            t0 = time.perf_counter()
            if self.n > 0 and chunks > 0:
                _, k_walk = map(self._kernel, self._gm_tr.metal_trace_kernels(_gs.BUD, _gs.JMAX, gm=self.gm))
                blocks = (self.n + self.tpb - 1) // self.tpb
                self._gm_metal.update_params_tau(self._m_prm_view, h)
                self._wrote(self._m_prm)
                arrays = (
                    self._m_state, self._m_tbl, self._m_prm,
                    self._m_tr_head, self._m_tr_rule, self._m_tr_time,
                    self._m_tr_m0, self._m_tr_m1, self._m_tr_m2, self._m_tr_m3,
                    self._m_tr_wmod, self._m_tr_prm,
                )
                if chunks == 1 or self.trace_len == 0:
                    self._m_tr_prm_view[0] = _f64_to_u64_bits(self.t)
                    self._m_tr_prm_view[1] = np.uint64(self.trace_len)
                    self._wrote(self._m_tr_prm)
                    gs = self._metal.dispatch_batch([{
                        "pipe": k_walk.pipeline(),
                        "blocks": blocks,
                        "tpb": self.tpb,
                        "arrays": arrays,
                        "repeat": chunks,
                    }], single_encoder=True)
                    if gs is not None:
                        self.gpu_seconds += gs
                else:
                    t_cur = self.t
                    for _ in range(chunks):
                        self._m_tr_prm_view[0] = _f64_to_u64_bits(t_cur)
                        self._m_tr_prm_view[1] = np.uint64(self.trace_len)
                        self._wrote(self._m_tr_prm)
                        gs = self._metal.dispatch_batch([{
                            "pipe": k_walk.pipeline(),
                            "blocks": blocks,
                            "tpb": self.tpb,
                            "arrays": arrays,
                            "repeat": 1,
                        }], single_encoder=True)
                        if gs is not None:
                            self.gpu_seconds += gs
                        t_cur += h
            self.kernel_seconds += time.perf_counter() - t0
            self.t += float(tau)
            return

        t_cur = self.t
        for _ in range(chunks):
            t0 = time.perf_counter()
            if self._gpu_backend is None:
                cpu_walk, _ = _cpu_trace_kernels()
                cpu_walk(
                    self.S, self.EV, self.MX, self.NUL, self.DRW,
                    self.TR_HEAD, self.TR_RULE, self.TR_TIME,
                    self.TR_M0, self.TR_M1, self.TR_M2, self.TR_M3, self.TR_WMOD,
                    I64(self.trace_len), T(h), T(t_cur),
                    *self._st(), *self._dims, *self._static,
                )
            else:
                if self.n > 0:
                    k = _cuda_trace_kernels()
                    d = self._d
                    blocks = (self.n + self.tpb - 1) // self.tpb
                    k[blocks, self.tpb](
                        d["S"], d["EV"], d["MX"], d["NUL"], d["DRW"],
                        d["TR_HEAD"], d["TR_RULE"], d["TR_TIME"],
                        d["TR_M0"], d["TR_M1"], d["TR_M2"], d["TR_M3"], d["TR_WMOD"],
                        I64(self.trace_len), T(h), T(t_cur),
                        *[d[x.strip()] for x in _gs.STATE.split(",")],
                        *self._dims, *self._dstatic,
                    )
                    self._cuda.synchronize()
            self.kernel_seconds += time.perf_counter() - t0
            t_cur += h
        self.t += float(tau)
        if self._gpu_backend == "cuda" and self.n > 0:
            for k in self.state_names():
                self._d[k].copy_to_host(getattr(self, k))
            for k in self._trace_names():
                self._d[k].copy_to_host(getattr(self, k))

    def flags(self) -> int:
        return int((self.EV < 0).sum())

    def trace(self, walker: int = 0) -> list[TraceEvent]:
        """Return chronologically ordered `TraceEvent` entries for `walker`."""
        if self.trace_len <= 0:
            return []
        w = int(walker)
        if not (0 <= w < self.n):
            raise IndexError(f"walker index {w} out of range [0, {self.n})")
        hd = int(self.TR_HEAD[w])
        if hd <= 0:
            return []
        L = self.trace_len
        names = self.gm.rule_names
        if hd <= L:
            slots = range(0, hd)
        else:
            start = hd % L
            slots = list(range(start, L)) + list(range(0, start))
        out: list[TraceEvent] = []
        tr_t = self.TR_TIME[w]
        tr_r = self.TR_RULE[w]
        m0s, m1s, m2s, m3s = self.TR_M0[w], self.TR_M1[w], self.TR_M2[w], self.TR_M3[w]
        wms = self.TR_WMOD[w]
        for sl in slots:
            ri = int(tr_r[sl])
            wm = int(wms[sl])
            raw_m = (int(m0s[sl]), int(m1s[sl]), int(m2s[sl]), int(m3s[sl]))
            mols = tuple(sorted({m for m in raw_m if m >= 0}))
            wmols = tuple(sorted({m for bit, m in enumerate(raw_m) if m >= 0 and (wm & (1 << bit))}))
            out.append(TraceEvent(float(tr_t[sl]), ri, names[ri], mols, wmols))
        return out


def causal_precedence(
    trace: list[TraceEvent],
    mode: str = "all",
) -> list[tuple[int, int, tuple[int, ...]]]:
    """Extract exact direct molecular causal-precedence edges `(src_idx, dst_idx, shared_molecules)`.

    Parameters
    ----------
    trace : list[TraceEvent]
        Chronologically ordered events returned by `GStoreTraceEngine.trace()`.
    mode : {"all", "write_to_read"}
        - ``"all"`` (default): connects each event ``j`` to the most recent prior event ``i < j``
          that touched (read or modified) any molecule in ``event.molecules``.
        - ``"write_to_read"``: connects each event ``j`` to the most recent prior event ``i < j``
          that *modified* any molecule in ``event.molecules`` (true write-before-read/write DAG;
          read-only context molecules do not overwrite the last writer).
    """
    if mode not in ("all", "write_to_read"):
        raise ValueError(f"mode {mode!r}: expected 'all' or 'write_to_read'")
    last_by_mol: dict[int, int] = {}
    edges: list[tuple[int, int, tuple[int, ...]]] = []
    for j, ev in enumerate(trace):
        by_src: dict[int, list[int]] = {}
        for m in ev.molecules:
            prev = last_by_mol.get(m)
            if prev is not None:
                by_src.setdefault(prev, []).append(m)
        if mode == "all":
            for m in ev.molecules:
                last_by_mol[m] = j
        else:
            for m in ev.written_molecules:
                last_by_mol[m] = j
        for src_idx in sorted(by_src):
            edges.append((src_idx, j, tuple(sorted(by_src[src_idx]))))
    return edges
