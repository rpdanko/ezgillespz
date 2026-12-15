"""
ezgillespz.growth_we -- division as the split: GrowthEngine inside a weighted ensemble over lineage trees.

GrowthEngine.segment follows one daughter at a division (a lineage, as in a mother machine): its handler edits the
walker in place and cannot add one mid-segment. SplitGrowthEngine.segment_split keeps both:

  * the walker that divides keeps daughter 1 in its own slot, with exactly the arithmetic of GrowthEngine.segment
    (same kernel launches, same per-walker generator state, same split draw default_rng([seed, walker, division])):
    the first n output walkers are GrowthEngine's own division walkers, draw for draw (tests/test_growth_we.py);
  * daughter 2 goes on a pending list with the time left in the segment; when the batch is done, the pending
    daughters are run as the next batch (their own per-walker remaining time: the kernel takes TAU per walker), and
    so on until no division is pending. A daughter's id is assigned in the order the divisions are handled (by slot,
    launch round after launch round), so the ids, the split draws and the generator states are the same on the CPU and
    the GPU. Its generator state is default_rng([seed, parent id, division, 0xD2]) (a host draw, like seeds_for).

The split rule is split(x, rng) -> (x1, x2); the default is GrowthEngine.divide's: every non-fixed species binomial
(p = 1/2), x2 = x - x1, fixed ($) species copied to both. A daughter 1 that still has mass >= its stop divides again
(as GrowthEngine.divide does), each time producing one more daughter 2.

LineageWE runs a weighted ensemble on top:
  measure "pop" (population / snapshot): both daughters keep the parent's weight; the weights are renormalised every
     iteration (W_t = the total before renormalising). Population fractions are RATIO estimators, biased high by
     O(1/M): +7.8 % at M = 5, +3.1 % at 10, +1.1 % at 20, +0.4 % at 40 on a lineage toy model; this
     engine's check (56 bins, tau 0.5) measures +1 to +3 % at M = 40 on the tail fractions, so extrapolate in 1/M when
     a percent matters.
     Lambda: growth_rate() = log(mean W_t) / tau (default, "logmean"); the per-iteration mean of log(W_t) / tau
     (log_growth, growth_rate(how="meanlog")). Both are biased at O(1/M): logmean by minus the summed lag
     autocovariances of log W_t, over tau (it is itself a ratio estimator); meanlog by that plus Var(log W_t) / (2 tau)
     (Jensen), so E[meanlog] <= Lambda at every M. On a 4-type lineage toy at M = 40: logmean -1.2 %, meanlog -2.4 %.
     Both can be corrected from the run's own W_t series to first order.
  measure "lin" (lineage / chronological): both daughters get half the weight; the total stays 1; unbiased.
Bins: np.digitize of a linear progress coordinate (integer weights per species) on `edges`; one bin (edges=[]) is plain
cloning. Resampling: ezgillespz.weighted_ensemble.resample (WESTPA's split/merge rules, M walkers per occupied bin), or
"systematic" (M children of equal weight per occupied bin).

    import ezgillespz as gg
    from ezgillespz.growth_we import SplitGrowthEngine, LineageWE
    m = gg.load_net("models/growing_cell.net"); gg.prepare(m, 500)
    eng = SplitGrowthEngine(m, mass="Mass", m_ref=40, divide_at=80, device="cpu")
    out = eng.segment_split(gg.tile(m.x0, 1024), seed=1, tau=5.0)   # X: every cell at the end, root, parent, gen, ...
    lwe = LineageWE(eng, pcoord=[1, 2], edges=[], tau=1.0, M=40)    # pcoord = the mass; lwe.step(), lwe.log_growth

Constant-rate reactions only (GrowthEngine's limit); CPU, CUDA, and Apple Metal.
"""
import numpy as np
from . import _inputs

from . import species_kernel as sk
from . import weighted_ensemble as we
from .growth import GrowthEngine, I64MAX, _pcg64_seed_batch, _reseed_pcg64, _tls_pcg64

DAUGHTER_KEY = 0xD2


class SplitGrowthEngine(GrowthEngine):
    """GrowthEngine whose divisions make two walkers (segment_split); segment() is unchanged.

    split   split(x, rng) -> (x1, x2) for one walker's int64 counts; default: binomial_split (GrowthEngine.divide's law)
    handler (reason 3 only) handler(X, idx, 3, t) for pause_rx reactions, as GrowthEngine's, with X the current batch's
            counts, idx batch-local rows (self.batch_ids[idx] are the walkers' ids) and t their times in the segment.
            It is never called for a division (reason 2): a handler edits one walker in place and cannot make the
            second daughter, so division is split=; a handler without pause_rx is refused rather than silently unused.
    stop    a walker's stop mass (divide_at, or what a reason-3 handler set with set_stop) is inherited by BOTH
            daughters. segment_split(stop=...) starts the input walkers at given stop masses (default divide_at, as
            GrowthEngine.segment) and returns each output walker's stop ("stop"), so an adder/sizer rule carries over
            segments; LineageWE carries it through resampling.
    """

    def __init__(self, model, mass, m_ref, divide_at=None, split=None, **kw):
        if kw.get("handler") is not None and not kw.get("pause_rx"):
            raise ValueError("SplitGrowthEngine calls handler= only for pause_rx reactions (reason 3); a division is "
                             "made by split=(x, rng) -> (x1, x2), so a handler given without pause_rx would never run")
        if divide_at is not None and int(divide_at) <= 0:      # as growth.GrowthEngine (release f9b0b78)
            raise ValueError("divide_at must be a positive mass (None: never divide)")
        super().__init__(model, mass, m_ref, divide_at=divide_at, **kw)
        self.split = self.binomial_split if split is None else split
        self.batch_ids = np.zeros(0, np.int64)

    def _check_can_divide(self, x, i, mstop):
        """The default split copies the fixed ($) species to both daughters, so a walker whose fixed mass alone is at or
        above its stop mass would split forever (the split loop never gets below the stop). Refuse it, naming the walker
        and both masses, as growth.GrowthEngine.divide does. No draw is consumed. A custom split= is its own judge."""
        if self.split != self.binomial_split:
            return
        fixed = getattr(self.m, "fixed", None)
        if fixed is None:
            mfix = 0
        else:
            mfix = int(np.where(fixed, x, 0).astype(np.int64) @ self.wm)
        if mfix >= int(mstop):
            raise ValueError("walker %d: its fixed ($) species carry mass %d, at or above its stop mass %d, so no "
                             "division can bring it below; raise divide_at (or the set_stop / stop= mass) or give the "
                             "fixed species mass 0" % (int(i), mfix, int(mstop)))

    def binomial_split(self, x, rng):
        fixed = getattr(self.m, "fixed", np.zeros(self.m.ns, bool))
        x1 = np.where(fixed, x, rng.binomial(x, 0.5))
        return x1, np.where(fixed, x, x - x1)

    def follow_handler(self, eng):
        """A handler for the plain GrowthEngine `eng` that divides with self.split and follows daughter 1 (the same
        walkers as segment_split's first n). Set .seed to the segment's seed before each segment."""

        def handler(X, idx, reason, t):
            if reason != 2:
                raise RuntimeError("follow_handler only divides")
            for i in idx:
                self._check_can_divide(X[i], i, eng._mstop[i])
                while True:
                    rng = np.random.default_rng([int(handler.seed), int(i), int(eng._ndiv[i])])
                    x1, _ = self.split(X[i].astype(np.int64), rng)
                    X[i] = x1.astype(X.dtype)
                    if int(X[i].astype(np.int64) @ eng.wm) < eng._mstop[i]:
                        break
                    eng._ndiv[i] += 1
        handler.seed = 0
        return handler

    # ---- one batch: GrowthEngine.segment with per-walker remaining time, ids and generator states, daughters kept
    def _batch(self, X, ids, rem, S, gen, seed, count, next_id, max_rounds, mstop, tau):
        m, L, gpu, metal = self.m, self.L, self.gpu, self.metal
        X = np.ascontiguousarray(X, dtype=np.int32).copy()
        n = len(X)
        self._ndiv = np.zeros(n, np.int64)
        self._mstop = np.asarray(mstop, np.int64).copy()          # inherited from the parent (set_stop survives division)
        self.batch_ids = np.asarray(ids, np.int64)
        S = np.ascontiguousarray(S, np.uint64).copy()
        gen = gen.copy()
        EV = np.zeros(n, np.int64)
        MX = np.zeros(n, np.uint64)
        CNT = np.zeros((n, m.nr) if count else (1, 1), np.int32)
        MW = X.astype(np.int64) @ self.wm
        rem = np.asarray(rem, np.float64).copy()
        PR, TP = np.zeros(n, np.int32), np.zeros(n)
        invs = sk.F(2.0 ** -m.scale_bits)
        args = (L.ns, L.nwords, L.nz, L.ngen)
        mst = None
        if metal:
            mst = self._metal_alloc_state(X, S, self._mstop, MW, count)
            X, MW, PR, TP, EVh = mst["X"], mst["MW"], mst["PR"], mst["TP_f64"], mst["EV"]
            self._mstop = mst["MS"]
        elif gpu:
            c = self.cuda
            dX, dS, dEV, dMX, dC = (c.to_device(a) for a in (X, S, EV, MX, CNT))
            dP = c.device_array((n, L.nwords + L.nsw), np.uint64)
            dB = c.device_array((n, L.nb), np.uint64)
            dW = c.device_array((n, L.nnodes), np.uint64)
            dVC, dDM, dRF = c.to_device(self.vc), c.to_device(self.dmj), c.to_device(self.rf)
            dPR, dTP = c.to_device(PR), c.to_device(TP)
        else:
            P = np.empty((n, L.nwords + L.nsw), np.uint64)
            B = np.empty((n, L.nb), np.uint64)
            W = np.empty((n, L.nnodes), np.uint64)
        last = np.zeros(n, np.int32)
        todo = np.arange(n, dtype=np.int64)[rem > 0.0]
        kids = []                                 # (id, counts, time left, generator state, gen, local parent, stop mass)
        launches = 0
        while len(todo):
            launches += 1
            if launches > max_rounds:
                raise RuntimeError("too many pauses in one segment")
            lo, hi, row = self._bounds_and_rows(MW[todo])
            if metal:
                self._metal_launch_round(mst, todo, row, lo, hi, rem, count)
            else:
                Zc2, static = self._tables()
                MLO = np.zeros(n, np.int64); MHI = np.zeros(n, np.int64)
                MLO[todo], MHI[todo] = lo, hi
                TAU = np.zeros(n)
                TAU[todo] = rem[todo]
                if gpu:
                    blocks = (len(todo) + self.tpb - 1) // self.tpb
                    d_idx, d_row = c.to_device(todo), c.to_device(row)
                    dMW, dMLO, dMHI, dMS, dTAU = (c.to_device(a) for a in (MW, MLO, MHI, self._mstop, TAU))
                    self._init[blocks, self.tpb](d_idx, d_row, dX, dP, dB, dW, *args, Zc2, L.bshift, L.nlev, *static)
                    self._walk[blocks, self.tpb](d_idx, d_row, dX, dP, dB, dW, dS, dEV, dMX, dTAU, dC, int(count), *args,
                                                 Zc2, L.bshift, L.nlev, invs, *static,
                                                 dMW, dMLO, dMHI, dMS, dVC, dDM, dRF, dPR, dTP)
                    c.synchronize()
                    MW, PR, TP, EVh = dMW.copy_to_host(), dPR.copy_to_host(), dTP.copy_to_host(), dEV.copy_to_host()
                else:
                    self._init(todo, row, X, P, B, W, *args, Zc2, L.bshift, L.nlev, *static)
                    self._walk(todo, row, X, P, B, W, S, EV, MX, TAU, CNT, int(count), *args, Zc2, L.bshift, L.nlev, invs,
                               *static, MW, MLO, MHI, self._mstop, self.vc, self.dmj, self.rf, PR, TP)
                    EVh = EV
            ev_t = EVh[todo]
            if (ev_t < 0).any():
                raise OverflowError("fixed-point overflow or a broken selection (events < 0) in %d walkers"
                                    % int((ev_t < 0).sum()))
            pr = PR[todo]
            pr_nz = pr != 0
            if not pr_nz.any():
                last[todo] = 0
                todo = todo[:0]
                break
            paused = todo[pr_nz]
            pr_p = pr[pr_nz]
            tp_p = TP[paused]
            rem_p = rem[paused] - tp_p
            rem[paused] = rem_p
            again = (tp_p == 0.0) & (last[paused] == pr_p) & (pr_p != 1)
            if again.any():
                first_a = int(np.flatnonzero(again)[0])
                raise RuntimeError("walker %d stopped again at once (reason %d)" % (paused[first_a], pr_p[first_a]))
            last[todo] = 0
            last[paused] = pr_p
            act_m = pr_p >= 2
            if act_m.any():
                act = paused[act_m]
                if gpu and not metal:
                    X = dX.copy_to_host()
                sel = paused[pr_p == 2]
                k_sel = len(sel)
                if k_sel:
                    seed_i = int(seed)
                    ids_sel = ids[sel]
                    nd_sel = self._ndiv[sel]
                    use_fast = (
                        0 <= seed_i < 0x100000000
                        and int(ids_sel.min()) >= 0 and int(ids_sel.max()) < 0x100000000
                        and int(nd_sel.min()) >= 0 and int(nd_sel.max()) < 0x100000000
                    )
                    if use_fast:
                        is_default_split = (self.split == self.binomial_split)
                        fixed = getattr(self.m, "fixed", None) if is_default_split else None
                        has_fixed = bool(fixed is not None and np.any(fixed))
                        if is_default_split:
                            if has_fixed:
                                mfix_arr = np.where(fixed, X[sel], 0).astype(np.int64) @ self.wm
                                bad = mfix_arr >= self._mstop[sel]
                                if bad.any():
                                    bpos = int(np.flatnonzero(bad)[0])
                                    bi = int(sel[bpos])
                                    raise ValueError("walker %d: its fixed ($) species carry mass %d, at or above its stop mass %d, so no "
                                                     "division can bring it below; raise divide_at (or the set_stop / stop= mass) or give the "
                                                     "fixed species mass 0" % (int(ids[bi]), int(mfix_arr[bpos]), int(self._mstop[bi])))
                            else:
                                bad = self._mstop[sel] <= 0
                                if bad.any():
                                    bi = int(sel[int(np.flatnonzero(bad)[0])])
                                    raise ValueError("walker %d: its fixed ($) species carry mass 0, at or above its stop mass %d, so no "
                                                     "division can bring it below; raise divide_at (or the set_stop / stop= mass) or give the "
                                                     "fixed species mass 0" % (int(ids[bi]), int(self._mstop[bi])))
                        ent3 = np.empty((k_sel, 3), np.uint32)
                        ent3[:, 0] = np.uint32(seed_i)
                        ent3[:, 1] = ids_sel.astype(np.uint32)
                        ent3[:, 2] = nd_sel.astype(np.uint32)
                        ent4 = np.empty((k_sel, 4), np.uint32)
                        ent4[:, :3] = ent3
                        ent4[:, 3] = np.uint32(DAUGHTER_KEY)
                        a0, a1, a2, a3 = _pcg64_seed_batch(ent3)
                        b0, b1, b2, b3 = _pcg64_seed_batch(ent4)
                        bg, rng, st_dict, inner = _tls_pcg64()
                        sel_list = sel.tolist()
                        ids_list = ids_sel.tolist()
                        ms_list = self._mstop[sel].tolist()
                        rem_list = rem[sel].tolist()
                        ns = X.shape[1]
                        wm_list = self.wm.tolist()
                        fix_list = fixed.tolist() if has_fixed else None
                        binom = rng.binomial
                        integers = rng.integers
                        for pos in range(k_sel):
                            i = sel_list[pos]
                            id_i = ids_list[pos]
                            ms_i = ms_list[pos]
                            rem_i = float(rem_list[pos])
                            if not is_default_split:
                                self._check_can_divide(X[i], id_i, ms_i)
                            first_try = True
                            while True:
                                if first_try:
                                    _reseed_pcg64(bg, st_dict, inner, a0[pos], a1[pos], a2[pos], a3[pos])
                                else:
                                    nd_cur = int(self._ndiv[i])
                                    if nd_cur < 0x100000000:
                                        r3 = np.array([[seed_i, id_i, nd_cur]], np.uint32)
                                        ru0, ru1, ru2, ru3 = _pcg64_seed_batch(r3)
                                        _reseed_pcg64(bg, st_dict, inner, ru0[0], ru1[0], ru2[0], ru3[0])
                                    else:
                                        bg.state = np.random.default_rng([seed_i, id_i, nd_cur]).bit_generator.state
                                if is_default_split and ns <= 8:
                                    xi = X[i]
                                    x2_arr = np.empty(ns, np.int32)
                                    m_new = 0
                                    if fix_list is None:
                                        for s in range(ns):
                                            xs = int(xi[s])
                                            v = binom(xs, 0.5)
                                            xi[s] = v
                                            x2_arr[s] = xs - v
                                            m_new += v * wm_list[s]
                                    else:
                                        for s in range(ns):
                                            xs = int(xi[s])
                                            v = binom(xs, 0.5)
                                            if fix_list[s]:
                                                xi[s] = xs
                                                x2_arr[s] = xs
                                                m_new += xs * wm_list[s]
                                            else:
                                                xi[s] = v
                                                x2_arr[s] = xs - v
                                                m_new += v * wm_list[s]
                                else:
                                    x1, x2 = self.split(X[i].astype(np.int64), rng)
                                    X[i] = x1.astype(X.dtype)
                                    x2_arr = x2.astype(np.int32)
                                    m_new = int(x1 @ self.wm)
                                gen[i] += 1
                                if first_try:
                                    _reseed_pcg64(bg, st_dict, inner, b0[pos], b1[pos], b2[pos], b3[pos])
                                    first_try = False
                                else:
                                    nd_cur = int(self._ndiv[i])
                                    if nd_cur < 0x100000000:
                                        r4 = np.array([[seed_i, id_i, nd_cur, DAUGHTER_KEY]], np.uint32)
                                        ru0, ru1, ru2, ru3 = _pcg64_seed_batch(r4)
                                        _reseed_pcg64(bg, st_dict, inner, ru0[0], ru1[0], ru2[0], ru3[0])
                                    else:
                                        bg.state = np.random.default_rng([seed_i, id_i, nd_cur, DAUGHTER_KEY]).bit_generator.state
                                s2 = integers(1, 2 ** 63 - 1, dtype=np.int64)
                                kids.append((next_id, x2_arr, rem_i, np.uint64(s2), int(gen[i]), i, ms_i))
                                next_id += 1
                                if m_new < ms_i:
                                    break
                                self._ndiv[i] += 1
                    else:
                        for i in sel:                                   # division: daughter 1 stays, daughter 2 is pending
                            self._check_can_divide(X[i], ids[i], self._mstop[i])
                            while True:
                                rng = np.random.default_rng([seed_i, int(ids[i]), int(self._ndiv[i])])
                                x1, x2 = self.split(X[i].astype(np.int64), rng)
                                X[i] = x1.astype(X.dtype)
                                gen[i] += 1
                                s2 = np.random.default_rng([seed_i, int(ids[i]), int(self._ndiv[i]), DAUGHTER_KEY]).integers(
                                    1, 2 ** 63 - 1, dtype=np.int64)
                                kids.append((next_id, x2.astype(np.int32), float(rem[i]), np.uint64(s2), int(gen[i]), int(i),
                                             int(self._mstop[i])))
                                next_id += 1
                                if int(X[i].astype(np.int64) @ self.wm) < self._mstop[i]:
                                    break
                                self._ndiv[i] += 1
                    self._ndiv[sel] += 1
                sel3 = paused[pr_p == 3]
                if len(sel3):
                    if self.handler is None:
                        raise RuntimeError("a pause_rx reaction fired and no handler was given")
                    self.handler(X, sel3, 3, float(tau) - rem[sel3])    # time in the segment, as GrowthEngine's
                MW[act] = X[act].astype(np.int64) @ self.wm
                if gpu and not metal:
                    dX = c.to_device(X)
            todo = paused[rem_p > 0.0]
        if metal:
            X, EV, MX, S, CNT, MW = mst["X"], mst["EV"], mst["MX"], mst["S"], mst["CNT"], mst["MW"]
        elif gpu:
            c.synchronize()
            X, EV, MX, S = dX.copy_to_host(), dEV.copy_to_host(), dMX.copy_to_host(), dS.copy_to_host()
            CNT = dC.copy_to_host()
        return dict(X=X, events=EV, max_total=MX, counts=CNT, divisions=self._ndiv.copy(), mass=MW, seeds=S, gen=gen,
                    stop=self._mstop.copy(), launches=launches), kids, next_id

    def segment_split(self, X, seed, tau, count=False, max_rounds=1000000, max_walkers=10 ** 8, stop=None):
        """Every walker for tau, divisions making two walkers. Returns a dict: X (all walkers at the end: the n input
        slots first, then the daughters in id order), root (the input walker each descends from), gen (divisions on
        its path in this segment: the lineage measure halves the weight that many times), parent (output index of the
        walker that bore it, -1 for an input slot), birth (time in the segment), stop (each walker's stop mass at the
        end), events, divisions, seeds, launches. stop= gives the input walkers' stop masses (default divide_at)."""
        _inputs.segment_args(X, self.m.ns, tau)   # sweep 1 Dec F1 / G2
        X = np.ascontiguousarray(X, dtype=np.int32)
        n = len(X)
        ids = np.arange(n, dtype=np.int64)
        rem = np.full(n, float(tau))
        S = sk.seeds_for(n, seed)
        gen = np.zeros(n, np.int64)
        mstop = np.full(n, I64MAX if self.divide_at is None else self.divide_at, np.int64)
        if stop is not None:
            mstop = np.broadcast_to(np.asarray(stop, np.int64), (n,)).copy()
        root, parent, birth = np.arange(n, dtype=np.int64), np.full(n, -1, np.int64), np.zeros(n)
        outs, roots, parents, births = [], [], [], []
        base = 0
        next_id = n
        launches, batches = 0, 0
        while len(X):
            out, kids, next_id = self._batch(X, ids, rem, S, gen, seed, count, next_id, max_rounds, mstop, tau)
            launches += out["launches"]; batches += 1
            outs.append(out); roots.append(root); parents.append(parent); births.append(birth)
            if next_id > max_walkers:
                raise RuntimeError("more than %d walkers in one segment" % max_walkers)
            if not kids:
                break
            ids = np.array([k[0] for k in kids], np.int64)
            X = np.ascontiguousarray(np.stack([k[1] for k in kids]), np.int32)
            rem = np.array([k[2] for k in kids])
            S = np.array([k[3] for k in kids], np.uint64)
            gen = np.array([k[4] for k in kids], np.int64)
            loc = np.array([k[5] for k in kids], np.int64)
            mstop = np.array([k[6] for k in kids], np.int64)
            parent = base + loc
            root = root[loc]
            birth = float(tau) - rem
            base += len(outs[-1]["X"])
        cat = lambda k: np.concatenate([o[k] for o in outs])
        return {"X": cat("X"), "events": cat("events"), "divisions": cat("divisions"), "gen": cat("gen"),
                "seeds": cat("seeds"), "mass": cat("mass"), "stop": cat("stop"), "root": np.concatenate(roots), "parent": np.concatenate(parents),
                "birth": np.concatenate(births), "launches": launches, "batches": batches}


def systematic(bins, w, M, seed):
    """Bin resampling: per occupied bin, M children of equal weight W_bin / M by systematic resampling.
    M: an int, or an int array indexed by bin (walkers per bin after resampling)."""
    rng = np.random.default_rng(seed)
    order = np.argsort(bins, kind="stable")
    bs = bins[order]
    cuts = np.flatnonzero(np.diff(bs)) + 1
    per = np.ndim(M) > 0
    Mi = M
    nw, par = [], []
    for grp in np.split(order, cuts):
        if per:
            M = int(Mi[bins[grp[0]]])
        c = np.cumsum(w[grp])
        Wb = c[-1]
        u = (rng.random() + np.arange(M)) / M * Wb
        k = np.minimum(np.searchsorted(c, u, side="right"), len(grp) - 1)
        par.append(grp[k]); nw.append(np.full(M, Wb / M))
    return np.concatenate(nw), np.concatenate(par)


_RPB = []
_RPB_STREAM = []


def resample_per_bin(bins, w, Mb, seed=None, iteration=None):
    """weighted_ensemble.resample with a target per bin: Mb[b] walkers in occupied bin b. The same loop as resample
    (bins in sorted order, _resample_bin / _resample_bin_stream per bin), so Mb = full(nbins, M) gives
    resample(bins, w, M, ...) walker for walker (tests/test_growth_we.py).

    seed=None (default): draws from Numba's np.random state (seeded with we._seed), matching earlier versions.
    seed=<int>: uses per-bin splitmix64 streams (seed, iteration, bin), with iteration defaulting to 0.
    Passing iteration without an explicit seed raises ValueError."""
    bins = np.asarray(bins, np.int64); w = np.asarray(w, np.float64); Mb = np.asarray(Mb, np.int64)
    if seed is None:
        if iteration is not None:
            raise ValueError("resample_per_bin: seed is required for per-bin streams (iteration)")
        if not _RPB:
            import numba as nb
            rb = we._resample_bin

            @nb.njit
            def _rpb(bins, w, Mb):
                order = np.argsort(bins); bs = bins[order]; n = len(bins)
                cap = 0
                for i in range(n):
                    if i == 0 or bs[i] != bs[i - 1]:
                        cap += Mb[bs[i]]
                oW = np.empty(cap); oI = np.empty(cap, np.int64)
                pos = 0; i = 0
                while i < n:
                    j = i
                    while j < n and bs[j] == bs[i]:
                        j += 1
                    ids = order[i:j]
                    pos += rb(w[ids], ids, Mb[bs[i]], oW, oI, pos)
                    i = j
                return oW[:pos], oI[:pos]
            _RPB.append(_rpb)
        return _RPB[0](bins, w, Mb)
    it = 0 if iteration is None else int(iteration)
    if not _RPB_STREAM:
        import numba as nb
        rb = we._resample_bin_stream
        stream = we._bin_stream

        @nb.njit
        def _rpb_s(bins, w, Mb, seed, iteration):
            order = np.argsort(bins); bs = bins[order]; n = len(bins)
            cap = 0
            for i in range(n):
                if i == 0 or bs[i] != bs[i - 1]:
                    cap += Mb[bs[i]]
            oW = np.empty(cap); oI = np.empty(cap, np.int64)
            state = np.empty(1, np.uint64)
            pos = 0; i = 0
            while i < n:
                j = i
                while j < n and bs[j] == bs[i]:
                    j += 1
                ids = order[i:j]
                state[0] = stream(seed, iteration, bs[i])
                pos += rb(w[ids], ids, Mb[bs[i]], oW, oI, pos, state)
                i = j
            return oW[:pos], oI[:pos]
        _RPB_STREAM.append(_rpb_s)
    return _RPB_STREAM[0](bins, w, Mb, np.uint64(int(seed) % 2**64), np.uint64(it % 2**64))


class LineageWE:
    """Weighted ensemble over lineage trees with SplitGrowthEngine; see the module docstring.

    eng       a SplitGrowthEngine
    pcoord    integer weight per species (the progress coordinate is X @ pcoord)
    edges     bin edges on the progress coordinate (np.digitize); [] = one bin = plain cloning
    M         walkers per occupied bin after resampling (default 40; the pop-measure ratio bias is O(1/M), see above);
              an int, or an int array of length len(edges) + 1: M[b] walkers in bin b (each >= 1). An array of one
              value gives the int's walkers, weights and estimates walker for walker
    measure   "pop" or "lin"
    x0, n0    the start: n0 walkers in state x0 (default M; with M per bin, M of x0's bin), weight 1/n0 each
    resample_streams  False (default): legacy Numba np.random stream (seeded per step with we._seed). True: per-bin
              splitmix64 streams keyed by (step seed, iteration, bin), for resampler="westpa".
    """

    def __init__(self, eng, pcoord, edges, tau, M=40, measure="pop", x0=None, n0=None, seed=1, resampler="westpa",
                 resample_streams=False):
        if measure not in ("pop", "lin"):
            raise ValueError("measure is 'pop' or 'lin'")
        if resampler not in ("westpa", "systematic"):
            raise ValueError("resampler is 'westpa' or 'systematic'")
        self.resampler = resampler
        self.resample_streams = bool(resample_streams)
        self.eng, self.tau, self.measure = eng, float(tau), measure
        self.pcoord = np.asarray(pcoord, np.int64)
        self.edges = np.asarray(edges, np.float64)
        if np.ndim(M) == 0:
            self.M, self.Mb = int(M), None
        else:
            Mb = np.asarray(M)
            if Mb.shape != (len(self.edges) + 1,) or not np.issubdtype(Mb.dtype, np.integer) or (Mb < 1).any():
                raise ValueError("M per bin: an integer array of length len(edges) + 1 = %d, every entry >= 1"
                                 % (len(self.edges) + 1))
            self.Mb = Mb.astype(np.int64).copy()
            self.M = self.Mb
        x0 = eng.m.x0 if x0 is None else x0
        if n0 is None:
            n0 = self.M if self.Mb is None else int(self.Mb[np.digitize(
                [float(np.asarray(x0, np.int64) @ self.pcoord)], self.edges)[0]])
        n0 = int(n0)
        self.X = np.ascontiguousarray(np.tile(np.asarray(x0, dtype=np.int32), (n0, 1)))
        self.stop = None                                    # per-walker stop masses (None: divide_at)
        self.w = np.full(n0, 1.0 / n0)
        self.ss = np.random.SeedSequence(seed)
        self.it = 0
        self.log_growth = []
        self.W = []                                         # W_t, the total weight before renormalising
        self.events = 0

    def growth_rate(self, burn=0, how="logmean"):
        """Lambda from iterations burn.. : "logmean" log(mean W_t)/tau (default), "meanlog" mean(log W_t)/tau. Both are
        biased at O(1/M) (module docstring): logmean by minus the lag autocovariances of log W_t over tau, meanlog by
        that plus Var(log W_t)/(2 tau). Meaningful for measure "pop" (for "lin" W_t is 1 up to rounding)."""
        W = np.asarray(self.W[burn:], np.float64)
        if how == "logmean":
            return float(np.log(W.mean()) / self.tau)
        if how == "meanlog":
            return float(np.mean(np.log(W)) / self.tau)
        raise ValueError("how is 'logmean' or 'meanlog'")

    def step(self):
        a, b = (int(v) for v in self.ss.spawn(1)[0].generate_state(2, np.uint32))
        out = self.eng.segment_split(self.X, a, self.tau, stop=self.stop)
        w = self.w[out["root"]]
        if self.measure == "lin":
            w = w * np.ldexp(1.0, -out["gen"].astype(np.int64))
        Wt = w.sum()
        w = w / Wt
        self.log_growth.append(np.log(Wt) / self.tau)
        self.W.append(float(Wt))
        self.events += int(out["events"].sum())
        X = out["X"]
        pc = X.astype(np.int64) @ self.pcoord
        self.last = dict(X=X, w=w, pc=pc, n=len(w))
        bins = np.digitize(pc, self.edges).astype(np.int64)
        if self.resampler == "westpa":
            if self.resample_streams:
                nw, par = (we.resample(bins, w, self.M, seed=b, iteration=self.it) if self.Mb is None
                           else resample_per_bin(bins, w, self.Mb, seed=b, iteration=self.it))
            else:
                we._seed(b)
                nw, par = we.resample(bins, w, self.M) if self.Mb is None else resample_per_bin(bins, w, self.Mb)
        else:
            nw, par = systematic(bins, w, self.M if self.Mb is None else self.Mb, b)
        self.X = np.ascontiguousarray(X[par])
        self.stop = out["stop"][par]
        self.w = nw
        self.it += 1
        return self.last
