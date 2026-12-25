"""
ScoreWeightedEnsemble: ezgillespz.WeightedEnsemble whose walkers carry the path score
of P rate-constant groups, so the gradient d E[flux_n] / d ln k_g comes out of the same run as the flux.

    we = ScoreWeightedEnsemble(model, pcoord, bins, target_count, tau, target=..., engine="generated",
                               score=groups)          # groups[q] = parameter of reaction q, or -1
    we.run(n)
    we.dflux[n]          # (P,) sum over walkers recycled at iteration n of w_i S_i: unbiased for d E[flux_n]/d ln k
    we.last["score"]     # (W, P) every walker's score before resampling, beside we.last["weights"]

score=None is WeightedEnsemble itself, unchanged (no method of this class runs).

The score is the full-history one (copies inherit it; a recycled walker keeps it): unbiased for the derivative of
every iteration's flux and of any weighted observable sum_i w_i f(x_i), but its variance grows with the run's length.

Cost, measured (one-voxel Schlogl,
P ~ 1e-7, T 10; events to a 20 % gradient error): central finite differences of plain WE runs are 26-34x cheaper
than the score at 4-64 parameters; FD from split-coupled pairs inside WE is ~5x cheaper than
plain FD at 256 parameters (split-coupled pairs: each pair shares its walkers' draws), and the score is 15.5x behind it there; no crossover was measured. Take the score when
a step size cannot be chosen, when every component and the flux must come from one run, or for the gradient of
observables FD would need a run per parameter for - not for cost.

The scores travel with the ensemble object (ScoredEnsemble), so an iteration is WeightedEnsemble.step itself: bins,
resamplers and progress-coordinate functions work as they do there.

Refused with a score: engines other than "generated" (name it; "auto" would probe others), functional rate laws.
Runs on CPU, CUDA, and Metal; AMD (HIP) is refused.
"""
VERSION = "we_score 2 (23 Dec 2026): the scores travel with the ensemble; WeightedEnsemble.step runs unchanged"

import numpy as np
from .weighted_ensemble import WeightedEnsemble, DenseEnsemble, Engine, _ev_mx_stats
from . import score_kernel as sk_score
from . import species_kernel as sk


class ScoredEnsemble(DenseEnsemble):
    """DenseEnsemble whose walkers carry their scores S (n, P). reset (walkers that reached the target) keeps the
    score and records those walkers: hit is None until then."""

    def __init__(self, X, S):
        super().__init__(X)
        self.S, self.hit = S, None

    def take(self, idx):
        return ScoredEnsemble(self.X[idx], self.S[idx])

    def reset(self, mask, x_start):
        self.hit = np.array(mask, copy=True)
        super().reset(mask, x_start)


class ScoreEngine(Engine):
    def __init__(self, model, device, present_max, groups, plant=None, max_launch_events=None, end=None):
        self.groups, self.plant = groups, plant
        self.end = [None] if end is None else end           # the last propagated ensemble, for its owner
        super().__init__(model, "generated", device, present_max, max_launch_events=max_launch_events)

    def build(self):
        if self.device == "cpu":
            self.eng = sk_score.CpuEngineGS(self.model, self.groups, plant=self.plant)
        else:
            from ._backend import get_backend
            be = get_backend("auto" if self.device == "gpu" else self.device)
            self.eng = sk_score.GpuEngineGS(self.model, self.groups, backend=be, plant=self.plant)
        self.scale_bits = self.model.scale_bits

    def run(self, ens, seed, tau, expected_events=None, inplace=False, sparse_W=None):
        """Engine.run for a ScoredEnsemble (inplace, sparse_W: the plain kernels' Metal zero-copy path, not used)."""
        o = self.eng.segment(ens.dense(), seed, tau, self.chunks(expected_events), SC=ens.S)
        ev = o["events"]
        ev_sum, mx_max, has_neg, has_badsel = _ev_mx_stats(ev, o["max_total"], sk.BADSEL)
        if has_badsel:
            raise RuntimeError("kernel error: a selection ran off its list")
        if has_neg:
            return None, None, None                         # the caller lowers the scale and repeats the segment
        self._last_ev_sum = int(ev_sum)
        self.rate = max(float(ev_sum), 1.0) / max(o["seconds"], 1e-9)
        self.max_total = float(mx_max) / 2.0 ** self.scale_bits
        self.end[0] = ScoredEnsemble(o["X"], o["SC"])
        return self.end[0], ev, o["seconds"]


class ScoreWeightedEnsemble(WeightedEnsemble):
    def __new__(cls, *a, score=None, **kw):
        if score is None:                                   # the option off: the package class itself
            return WeightedEnsemble(*a, **kw)
        return super().__new__(cls)

    def __init__(self, model, pcoord, bins, target_count, tau, score=None, _plant=None, **kw):
        engine = kw.pop("engine", "generated")
        if engine != "generated":
            raise ValueError("score: engine must be 'generated' (got %r)" % engine)
        self.groups, self.P = sk_score.check_groups(model, score)
        self._plant, self._end = _plant, [None]
        super().__init__(model, pcoord, bins, target_count, tau, engine="generated", **kw)
        self.ens = ScoredEnsemble(self.ens.dense(), np.zeros((len(self.ens), self.P)))
        self.dflux = []

    @property
    def S(self):
        """(W, P): the scores the current walkers carry."""
        return self.ens.S

    def _get(self, kind):
        if kind != "generated":
            raise ValueError("score: only the generated engine")
        if kind not in self.engines:
            self.engines[kind] = ScoreEngine(self.model, self.device, self.ens.present_max(), self.groups,
                                             plant=self._plant, max_launch_events=self.max_launch_events, end=self._end)
        return self.engines[kind]

    def step(self):
        """WeightedEnsemble.step, then the score of what it recycled."""
        w = self.w                                          # the weights the segment ran with
        super().step()
        end = self._end[0]
        self.last["score"] = end.S
        self.dflux.append(np.zeros(self.P) if end.hit is None else w[end.hit] @ end.S[end.hit])
