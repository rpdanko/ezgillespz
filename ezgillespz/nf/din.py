"""Online Dynamic Influence Networks (DIN) on `ezgillespz.nf.gstore`.

Implements exact online Dynamic Influence Network accumulation directly inside the
`gstore` walk loop on CPU, CUDA, and Apple Metal, bit-identical across all three
backends and trajectory-identical to `ezgillespz.nf.gstore.Engine`.

Reference (DIN after Forbes et al. 2018):
    Forbes, A. G., Burks, A., Lee, K., Li, X., Boutillier, P., Krivine, J., & Fontana, W.
    (2018). "Dynamic Influence Networks for Rule-Based Models."
    *IEEE Transactions on Visualization and Computer Graphics*, 24(1), 184–194
    (arXiv:1711.00967).

Only ``"relative"`` is the paper's measure; ``"flux"`` and ``"bounded"`` are this module's own variants. The paper's
other published form, the probability DIN (pDIN: the change in a rule's firing probability a_s / sum a), is not
implemented. The paper averages each contribution over the firings of the source rule inside a time window
[t, t + tau] (it divides by #r). Here the accumulators run from the engine's start, so ``normalize="hits"`` gives that
average over the whole run; the difference of ``DIN`` and ``N_FIRED`` between two readouts gives one window's.

Supported measures (`measure` parameter):
  - ``"relative"`` (default; the paper's activity DIN, aDIN, per-event contribution):
      Whenever rule ``r1`` fires, for every rule ``r2`` with ``a_post != a_pre``:
        - if ``a_pre > 0``: accumulates ``rel = (a_post - a_pre) / a_pre`` into
          ``DIN[w, r1, r2]`` and ``|rel|`` into ``DIN_ABS[w, r1, r2]``;
        - if ``a_pre == 0`` (activation from zero propensity): increments
          ``N_ACTIVATE[w, r1, r2]`` so zero-to-positive transitions are counted
          explicitly without infinities or arbitrary clamping.
  - ``"flux"`` (this module's variant, not in the paper: the unnormalised change):
      Accumulates physical propensity change ``da = a_post - a_pre``
      (in s^-1, accumulated in unscaled fixed-point units inside the kernel - each ``da`` is
      exact while both rates are below 2^53 words - and scaled by ``gm.invs`` on host readout
      to keep kernels FMA-free).
  - ``"bounded"`` (this module's symmetric bounded variant, not in the paper):
      Accumulates ``(a_post - a_pre) / max(a_pre, a_post)`` in ``[-1, +1]``,
      assigning ``+1`` to zero-to-positive activations and ``-1`` to deactivations to zero.
"""

from __future__ import annotations

import time

import numpy as np

from ezgillespz.nf import gstore as _gs
from ezgillespz.nf import rule_kernel as _rk

I64 = np.int64
I32 = np.int32
U = _gs.U
T = _gs.T

MEASURES = {"relative": 0, "flux": 1, "bounded": 2}

_DIN_KERNELS: dict = {}


def _walk_din_src() -> str:
    """Derive `walk_din` from `gstore.KSRC`'s `walk` so trajectories stay bit-identical."""
    src = _gs.KSRC
    idx = src.index("\ndef walk(")
    end = src.index("\ndef run_init(", idx)
    wsrc = src[idx:end]

    wsrc = wsrc.replace(
        "def walk(i, s, tau, ",
        "def walk_din(i, s, tau, mode, PRE, N_FIRED, N_ACTIVATE, DIN, DIN_ABS, ",
        1,
    )

    old_rsel = "        # ---- the images: one per reactant pattern"
    new_rsel = (
        "        for q in range(R):\n"
        "            PRE[i, q] = CUM[i, q]\n"
        "        # ---- the images: one per reactant pattern"
    )
    assert old_rsel in wsrc, "rule selection anchor not found in gstore.walk"
    wsrc = wsrc.replace(old_rsel, new_rsel, 1)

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
        "        N_FIRED[i, r] = N_FIRED[i, r] + I64(1)\n"
        "        for r2 in range(R):\n"
        "            pre_u = PRE[i, r2]\n"
        "            post_u = CUM[i, r2]\n"
        "            if post_u != pre_u:\n"
        "                if pre_u == UZERO:\n"
        "                    N_ACTIVATE[i, r, r2] = N_ACTIVATE[i, r, r2] + I64(1)\n"
        "                a_pre = T(pre_u)\n"
        "                a_post = T(post_u)\n"
        "                da = a_post - a_pre\n"
        "                if mode == I64(0):\n"
        "                    if pre_u != UZERO:\n"
        "                        rel = da / a_pre\n"
        "                        DIN[i, r, r2] = DIN[i, r, r2] + rel\n"
        "                        abs_rel = rel if post_u > pre_u else -rel\n"
        "                        DIN_ABS[i, r, r2] = DIN_ABS[i, r, r2] + abs_rel\n"
        "                elif mode == I64(1):\n"
        "                    DIN[i, r, r2] = DIN[i, r, r2] + da\n"
        "                    abs_da = da if post_u > pre_u else -da\n"
        "                    DIN_ABS[i, r, r2] = DIN_ABS[i, r, r2] + abs_da\n"
        "                else:\n"
        "                    denom = a_post if post_u > pre_u else a_pre\n"
        "                    rel = da / denom\n"
        "                    DIN[i, r, r2] = DIN[i, r, r2] + rel\n"
        "                    abs_rel = rel if post_u > pre_u else -rel\n"
        "                    DIN_ABS[i, r, r2] = DIN_ABS[i, r, r2] + abs_rel\n"
        "        ev += 1"
    )
    assert old_tail in wsrc, "set_rates tail block not found in gstore.walk"
    wsrc = wsrc.replace(old_tail, new_tail, 1)
    return wsrc


_ARGS = _gs._ARGS

_CPU_DIN_DRIVER = """
def cpu_walk_din(S, EV, MX, NUL, DRW, mode, PRE, N_FIRED, N_ACTIVATE, DIN, DIN_ABS, tau, %s):
    for i in prange(S.shape[0]):
        if EV[i] < 0:
            continue
        s, ev, mx, nu, dr = walk_din(i, S[i], tau, mode, PRE, N_FIRED, N_ACTIVATE, DIN, DIN_ABS, %s)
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

_GPU_DIN_DRIVER = """
def k_walk_din(S, EV, MX, NUL, DRW, mode, PRE, N_FIRED, N_ACTIVATE, DIN, DIN_ABS, tau, %s):
    i = cuda.grid(1)
    if i < S.shape[0]:
        if EV[i] >= 0:
            s, ev, mx, nu, dr = walk_din(i, S[i], tau, mode, PRE, N_FIRED, N_ACTIVATE, DIN, DIN_ABS, %s)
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


def _cpu_din_kernels():
    key = ("cpu", _gs.NRT, _gs.BUD)
    if key not in _DIN_KERNELS:
        import numba as nb
        jit = nb.njit(error_model="numpy", _nrt=_gs.NRT)
        env = _gs._env(jit, (0, 0, 0, 0, 0), gpu=False)
        exec(_walk_din_src(), env)
        env["walk_din"] = jit(env["walk_din"])
        env["prange"] = nb.prange
        exec(_CPU_DIN_DRIVER, env)
        _DIN_KERNELS[key] = (
            nb.njit(parallel=True, error_model="numpy", _nrt=_gs.NRT)(env["cpu_walk_din"]),
            nb.njit(parallel=True, error_model="numpy", _nrt=_gs.NRT)(env["cpu_init"]),
        )
    return _DIN_KERNELS[key]


def _cuda_din_kernels():
    """Compile CUDA DIN kernel using the same compilation path as `gstore.gpu_kernels`."""
    key = ("cuda", _gs.BUD)
    if key not in _DIN_KERNELS:
        from numba import cuda
        jit = cuda.jit(device=True)
        env = _gs._env(jit, (0, 0, 0, 0, 0), gpu=True)
        exec(_walk_din_src(), env)
        env["walk_din"] = jit(env["walk_din"])
        env["cuda"] = cuda
        exec(_GPU_DIN_DRIVER, env)
        _DIN_KERNELS[key] = cuda.jit(env["k_walk_din"])
    return _DIN_KERNELS[key]


def _normalize_din(arr: np.ndarray, n_fired: np.ndarray, normalize: str, scale: float = 1.0) -> np.ndarray:
    """Normalize per-walker `(n, R, R)` DIN accumulator array."""
    scaled = np.array(arr, dtype=np.float64, copy=True)
    if scale != 1.0:
        scaled *= scale
    if normalize == "none":
        return scaled
    if normalize == "hits":
        denom = n_fired.astype(np.float64)[:, :, None]
        out = np.zeros_like(scaled, dtype=np.float64)
        np.divide(scaled, denom, out=out, where=denom > 0.0)
        return out
    if normalize == "events":
        tot = n_fired.sum(axis=1, dtype=np.int64).astype(np.float64)[:, None, None]
        out = np.zeros_like(scaled, dtype=np.float64)
        np.divide(scaled, tot, out=out, where=tot > 0.0)
        return out
    raise ValueError(f"unknown normalize={normalize!r}; expected 'hits', 'events', or 'none'")


def _ensemble_din(arr: np.ndarray, n_fired: np.ndarray, normalize: str, scale: float = 1.0):
    """Ensemble estimate and Monte Carlo standard error, each of shape `(R, R)`, from per-walker accumulators.

    "hits" / "events" pool over the ensemble: total influence over total firings of the source rule ("hits") or
    over total events ("events"), so a walker in which the source rule never fired adds nothing rather than a 0.
    The standard error is the ratio (delta-method) one: sqrt(sum_w (x_w - est * y_w)^2 / (n (n - 1))) / mean_w(y_w).
    "none" is the mean over walkers of the accumulated sums, with the usual standard error of a mean."""
    if normalize not in ("hits", "events", "none"):
        raise ValueError(f"unknown normalize={normalize!r}; expected 'hits', 'events', or 'none'")
    x = np.array(arr, dtype=np.float64, copy=True)
    if scale != 1.0:
        x *= scale
    n, R = x.shape[0], x.shape[1]
    if n == 0:
        z = np.zeros((R, R), dtype=np.float64)
        return z, z.copy()
    if normalize == "none":
        est = x.mean(axis=0)
        se = x.std(axis=0, ddof=1) / np.sqrt(float(n)) if n > 1 else np.zeros_like(est)
        return est, se
    if normalize == "hits":
        y = np.broadcast_to(n_fired.astype(np.float64)[:, :, None], x.shape)
    else:
        y = np.broadcast_to(n_fired.sum(axis=1, dtype=np.int64).astype(np.float64)[:, None, None], x.shape)
    ysum = y.sum(axis=0)
    est = np.zeros((R, R), dtype=np.float64)
    np.divide(x.sum(axis=0), ysum, out=est, where=ysum > 0.0)
    se = np.zeros((R, R), dtype=np.float64)
    if n > 1:
        resid2 = ((x - est[None] * y) ** 2).sum(axis=0)
        np.divide(np.sqrt(resid2 / (n * (n - 1.0))), ysum / n, out=se, where=ysum > 0.0)
    return est, se


def _influence_edges_from(
    names: list[str],
    mean_mat: np.ndarray,
    se_mat: np.ndarray,
    abs_mat: np.ndarray,
    threshold: float = 0.0,
) -> list[tuple[str, str, float, float, float]]:
    R = len(names)
    edges = []
    thr = float(threshold)
    for r1 in range(R):
        for r2 in range(R):
            av = float(abs_mat[r1, r2])
            if av > thr:
                edges.append((names[r1], names[r2], float(mean_mat[r1, r2]), float(se_mat[r1, r2]), av))
    edges.sort(key=lambda e: (-e[4], -abs(e[2]), e[0], e[1]))
    return edges


class GStoreDinEngine:
    """Exact network-free graph-store simulator with online Dynamic Influence Networks (DIN).

    Bit-identical trajectories and DIN accumulators (`N_FIRED`, `N_ACTIVATE`, `DIN`, `DIN_ABS`)
    across `device="cpu"`, `"cuda"`, `"metal"`, `"hip"`, or `"gpu"`, and trajectory-identical to
    `ezgillespz.nf.gstore.Engine`. It always runs gstore's "base" walk; `gstore.Engine`'s GPU default
    "base+coop" gives the same walkers bit for bit (gstore.Engine's docstring).

    Ensemble readouts (`din`, `din_abs`, `din_se`, `influence_edges`) pool over walkers: with
    normalize="hits" they are influence per firing of the source rule over the whole ensemble.
    """

    def __init__(
        self,
        gm: _gs.GStoreModel,
        n: int,
        seed: int = 1,
        device: str = "cpu",
        tpb: int | None = None,
        measure: str = "relative",
    ):
        if measure not in MEASURES:
            raise ValueError(f"measure {measure!r}: one of {', '.join(sorted(MEASURES))}")
        gpu_be = _gs._resolve_gpu_backend(device, hip=True)
        if tpb is None:
            tpb = 32 if gpu_be in ("metal", "hip") else 128
        self.gm = gm
        self.n = int(n)
        self.device = device
        self._gpu_backend = gpu_be
        self.tpb = int(tpb)
        self.measure = measure
        self._mode = I64(MEASURES[measure])
        self.t = 0.0
        self.kernel_seconds = 0.0
        self.gpu_seconds = 0.0

        NM, NC, P, R, NB = gm.NM, gm.NC, gm.P, gm.R, gm.NB
        self._static = tuple(gm.tab[k.strip()] for k in _gs.STATIC.split(","))
        self._dims = (I64(NM), I64(NC), I64(P), I64(R), I64(NB), gm.invs)

        if gpu_be in ("metal", "hip"):
            from ezgillespz.nf import _gstore_metal as gm_metal
            from ezgillespz.nf import _gstore_din_metal as gm_din
            _metal, self._kernel, self._wrote = _gs._metal_runtime(gpu_be, type(self).__name__)
            self._metal = _metal
            self._gm_metal = gm_metal
            self._gm_din = gm_din
            self._m_state, views, self._m_state_offs = gm_metal.alloc_packed_state(gm, self.n, zero=True, rt=_metal)
            for k, v in views.items():
                setattr(self, k, v)
            self.S[:] = _rk.seeds_for(self.n, seed)
            self._m_tbl, self._m_tbl_offs = gm_metal.pack_static_tables(gm, rt=_metal)
            self._m_prm = _metal.device_array(gm_metal._PARAM_STRUCT_BYTES, np.uint8, zero=False)
            self._m_prm_view = self._m_prm._mapped_view()

            na = max(self.n, 1)
            self._m_pre = _metal.device_array((na, max(R, 1)), np.uint64, zero=True)
            self._m_nfired = _metal.device_array((na, max(R, 1)), np.int64, zero=True)
            self._m_nact = _metal.device_array((na, max(R * R, 1)), np.int64, zero=True)
            self._m_din = _metal.device_array((na, max(R * R, 1)), np.uint64, zero=True)
            self._m_din_abs = _metal.device_array((na, max(R * R, 1)), np.uint64, zero=True)
            self._m_din_prm = _metal.device_array(2, np.uint64, zero=True)
            self._m_din_prm_view = self._m_din_prm._mapped_view()
            _gs._keep_views(gpu_be, self._m_state, self._m_pre, self._m_nfired, self._m_nact, self._m_din, self._m_din_abs)

            self.PRE = self._m_pre._mapped_view()[:self.n, :R]
            self.N_FIRED = self._m_nfired._mapped_view()[:self.n, :R]
            self.N_ACTIVATE = self._m_nact._mapped_view()[:self.n, :R * R].reshape(self.n, R, R)
            self._DIN_U64 = self._m_din._mapped_view()[:self.n, :R * R]
            self.DIN = self._DIN_U64.view(np.float64).reshape(self.n, R, R)
            self._DIN_ABS_U64 = self._m_din_abs._mapped_view()[:self.n, :R * R]
            self.DIN_ABS = self._DIN_ABS_U64.view(np.float64).reshape(self.n, R, R)

            if self.n > 0:
                pbytes = gm_metal.pack_params(self._m_state_offs, self._m_tbl_offs, gm, self.n, 0.0)
                self._m_prm_view[:] = np.frombuffer(pbytes, dtype=np.uint8)
                self._wrote(self._m_prm)
                k_init, _ = map(self._kernel, gm_din.metal_din_kernels(_gs.BUD, _gs.JMAX, gm=gm))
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

        self.PRE = np.zeros((self.n, R), U)
        self.N_FIRED = np.zeros((self.n, R), I64)
        self.N_ACTIVATE = np.zeros((self.n, R, R), I64)
        self.DIN = np.zeros((self.n, R, R), np.float64)
        self.DIN_ABS = np.zeros((self.n, R, R), np.float64)

        _, cpu_init = _cpu_din_kernels()
        cpu_init(self.EV, *self._st(), *self._dims, *self._static)
        if gpu_be == "cuda":
            from numba import cuda
            self._cuda = cuda
            self._d = {k: cuda.to_device(getattr(self, k)) for k in self.state_names()}
            for k in ("PRE", "N_FIRED", "N_ACTIVATE", "DIN", "DIN_ABS"):
                self._d[k] = cuda.to_device(getattr(self, k))
            self._dstatic = tuple(cuda.to_device(a) if isinstance(a, np.ndarray) else a for a in self._static)

    def _st(self):
        return [getattr(self, k.strip()) for k in _gs.STATE.split(",")]

    def state_names(self):
        return ("S", "EV", "MX", "NUL", "DRW") + tuple(x.strip() for x in _gs.STATE.split(","))

    def reset_din(self):
        """Zero DIN accumulators without altering trajectory state."""
        self.N_FIRED.fill(0)
        self.N_ACTIVATE.fill(0)
        self.DIN.fill(0.0)
        self.DIN_ABS.fill(0.0)
        if self._gpu_backend in ("metal", "hip"):
            self._wrote(self._m_nfired, self._m_nact, self._m_din, self._m_din_abs)
        if self._gpu_backend == "cuda":
            for k in ("N_FIRED", "N_ACTIVATE", "DIN", "DIN_ABS"):
                self._d[k].copy_to_device(getattr(self, k))

    def run(self, tau: float, chunks: int = 1):
        """Advance every walker by `tau` while accumulating exact DIN matrices."""
        from .._inputs import segment_args
        segment_args(None, 0, tau, chunks)
        chunks = int(chunks)
        h = float(tau) / chunks
        if self._gpu_backend in ("metal", "hip"):
            t0 = time.perf_counter()
            if self.n > 0 and chunks > 0:
                _, k_walk = map(self._kernel, self._gm_din.metal_din_kernels(_gs.BUD, _gs.JMAX, gm=self.gm))
                blocks = (self.n + self.tpb - 1) // self.tpb
                self._gm_metal.update_params_tau(self._m_prm_view, h)
                self._wrote(self._m_prm)
                self._m_din_prm_view[0] = np.uint64(int(self._mode))
                self._m_din_prm_view[1] = np.uint64(0)
                self._wrote(self._m_din_prm)
                arrays = (
                    self._m_state, self._m_tbl, self._m_prm,
                    self._m_pre, self._m_nfired, self._m_nact,
                    self._m_din, self._m_din_abs, self._m_din_prm,
                )
                gs = self._metal.dispatch_batch([{
                    "pipe": k_walk.pipeline(),
                    "blocks": blocks,
                    "tpb": self.tpb,
                    "arrays": arrays,
                    "repeat": chunks,
                }], single_encoder=True)
                if gs is not None:
                    self.gpu_seconds += gs
            self.kernel_seconds += time.perf_counter() - t0
            self.t += float(tau)
            return

        for _ in range(chunks):
            t0 = time.perf_counter()
            if self._gpu_backend is None:
                cpu_walk, _ = _cpu_din_kernels()
                cpu_walk(
                    self.S, self.EV, self.MX, self.NUL, self.DRW,
                    self._mode, self.PRE, self.N_FIRED, self.N_ACTIVATE,
                    self.DIN, self.DIN_ABS, T(h),
                    *self._st(), *self._dims, *self._static,
                )
            else:
                if self.n > 0:
                    k = _cuda_din_kernels()
                    d = self._d
                    blocks = (self.n + self.tpb - 1) // self.tpb
                    k[blocks, self.tpb](
                        d["S"], d["EV"], d["MX"], d["NUL"], d["DRW"],
                        self._mode, d["PRE"], d["N_FIRED"], d["N_ACTIVATE"],
                        d["DIN"], d["DIN_ABS"], T(h),
                        *[d[x.strip()] for x in _gs.STATE.split(",")],
                        *self._dims, *self._dstatic,
                    )
                    self._cuda.synchronize()
            self.kernel_seconds += time.perf_counter() - t0
        self.t += float(tau)
        if self._gpu_backend == "cuda" and self.n > 0:
            for k in self.state_names():
                self._d[k].copy_to_host(getattr(self, k))
            for k in ("N_FIRED", "N_ACTIVATE", "DIN", "DIN_ABS"):
                self._d[k].copy_to_host(getattr(self, k))

    def _flux_scale(self) -> float:
        return float(self.gm.invs) if self.measure == "flux" else 1.0

    # ---- state & observable helpers ----
    def flags(self) -> int:
        return int((self.EV < 0).sum())

    def bonds(self) -> np.ndarray:
        return (self.PR >= 0).sum(axis=1) // 2

    def complexes(self) -> np.ndarray:
        return (self.CS > 0).sum(axis=1)

    def largest(self) -> np.ndarray:
        return self.CS.max(axis=1)

    def rule_names(self) -> list[str]:
        return list(self.gm.rule_names)

    # ---- DIN analysis API ----
    def din_per_walker(self, normalize: str = "hits") -> np.ndarray:
        """Per-walker signed DIN matrices of shape `(n, R, R)`."""
        return _normalize_din(self.DIN, self.N_FIRED, normalize, scale=self._flux_scale())

    def din(self, normalize: str = "hits") -> np.ndarray:
        """Ensemble signed DIN matrix of shape `(R, R)`. "hits": influence per firing of the source rule, pooled
        over the ensemble (total influence / total firings; walkers in which it never fired add nothing)."""
        return _ensemble_din(self.DIN, self.N_FIRED, normalize, scale=self._flux_scale())[0]

    def din_se(self, normalize: str = "hits") -> np.ndarray:
        """Monte Carlo standard error of `din(normalize)` across walkers (ratio estimator), shape `(R, R)`.
        Calibrated once the source rule has fired tens of times over the ensemble; with a handful of firings it
        understates the spread (2A + 2B dimer, 100 walkers: SE / SD 1.00 - 1.03 at 60 - 250 firings, 0.37 at 3)."""
        return _ensemble_din(self.DIN, self.N_FIRED, normalize, scale=self._flux_scale())[1]

    def din_abs_per_walker(self, normalize: str = "hits") -> np.ndarray:
        """Per-walker unsigned influence magnitude matrices of shape `(n, R, R)`."""
        return _normalize_din(self.DIN_ABS, self.N_FIRED, normalize, scale=self._flux_scale())

    def din_abs(self, normalize: str = "hits") -> np.ndarray:
        """Ensemble unsigned influence magnitude matrix of shape `(R, R)`, pooled as in `din`."""
        return _ensemble_din(self.DIN_ABS, self.N_FIRED, normalize, scale=self._flux_scale())[0]

    def activations(self) -> np.ndarray:
        """Ensemble-summed zero-to-positive propensity activation counts of shape `(R, R)`."""
        R = self.gm.R
        if self.n == 0:
            return np.zeros((R, R), dtype=np.int64)
        return self.N_ACTIVATE.sum(axis=0)

    def influence_edges(
        self, threshold: float = 0.0, normalize: str = "hits"
    ) -> list[tuple[str, str, float, float, float]]:
        """Sorted list of `(src_rule, dst_rule, mean_influence, se, abs_influence)`."""
        return _influence_edges_from(
            self.rule_names(),
            self.din(normalize=normalize),
            self.din_se(normalize=normalize),
            self.din_abs(normalize=normalize),
            threshold=threshold,
        )
