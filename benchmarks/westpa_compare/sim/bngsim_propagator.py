"""WEBNG's in-process propagator (webng's libRR_propagator.py) with libRoadRunner replaced by bngsim.

As in WEBNG: one simulator per worker process; for each segment the parent's final state is put into the simulator,
the segment is simulated with a fresh seed, and the full final state goes back to WESTPA to be stored in west.h5.

Adapted from WEBNG (https://github.com/RuleWorld/webng), MIT licence, Copyright (c) 2019-2026 James R. Faeder; the
licence text is in THIRD_PARTY_NOTICES.md at the top of this repository."""
import os, time, random, warnings
import numpy as np
from westpa.core.propagators import WESTPropagator

HASH = 65521


class BngsimPropagator(WESTPropagator):
    def __init__(self, rc=None):
        super().__init__(rc)
        case = np.load(os.environ["WE_CASE"], allow_pickle=True)
        self.tau = float(os.environ["WE_TAU"])
        self.x_start = case["x_start"].astype(np.int32)
        self.W = case["W"].astype(np.float64).ravel()
        self.net = str(case["net"])
        self.model = None
        obs = os.environ.get("WE_OBS")                  # progress coordinate: named observables (groups) of the model, or a hash
        if obs:
            names = list(case["G_names"])
            self.G = case["G"][[names.index(n) for n in obs.split(",")]].astype(np.float64)
        else:
            self.G = None

    def _open(self):
        import bngsim
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = bngsim.Model.from_net(self.net)
            self.sim = bngsim.Simulator(self.model, method="ssa")

    def _hash(self, x):
        return float(int(np.dot(self.W, x)) % HASH)

    def _pc(self, x):
        return list(self.G @ x) if self.G is not None else [self._hash(x)]

    def get_pcoord(self, state):
        state.pcoord = self._pc(self.x_start)

    def gen_istate(self, basis_state, initial_state):
        return initial_state

    def propagate(self, segments):
        if self.model is None:
            self._open()
        first = segments[0].n_iter == 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for segment in segments:
                t0 = time.time()
                seed = random.randint(1, 2 ** 31 - 1)
                x = self.x_start if first else segment.data.pop("restart_state")
                self.model.set_state(np.asarray(x, dtype=np.float64))
                res = self.sim.run(t_span=(0.0, self.tau), n_points=2, seed=seed)
                y = self.model.get_state()
                segment.data["final_state"] = np.rint(y).astype(np.int32)
                segment.data["seed"] = np.array([seed], np.int64)
                segment.data["events"] = np.array([int(res.solver_stats["n_steps"])], np.int64)
                segment.pcoord[-1, :] = self._pc(y)
                segment.walltime = time.time() - t0
                segment.cputime = segment.walltime
                segment.status = segment.SEG_STATUS_COMPLETE
        return segments
