"""
Weighted ensemble without a reaction network: the loop of we_engine.py on the rule-level kernel whose dictionary is
filled as the walkers go (lazy_model.py). Nothing is generated in advance: species, reactions and observable values
are made the first time a walker needs them, so the loop runs on models whose network BioNetGen cannot generate.

One iteration, as in we_engine.WeightedEnsemble:
  1. propagate every walker for one segment (missed dictionary entries are filled between launches);
  2. progress coordinate: observables of the model (BioNetGen's Molecules or Species counts), evaluated per species
     the first time a species appears and kept;
  3. recycle walkers that ended in the target (their weight is the flux) to the seed state;
  4. bins; 5. resample to the target count per bin (WESTPA's rules, we_engine.resample); 6. gather.

The ensemble lives on the host as slot tables (species ids, copy numbers, slots used). Species ids are the lazy
model's; they only grow.

  sim = LazyWeightedEnsemble("models/nfsim/fceri_x1.xml", ["RecPbeta", "RecSyk"], bins, 16, tau)
  sim.run(20)
"""
import math, time, zlib
import numpy as np
import numba as nb
from .. import weighted_ensemble as we
from .. import _inputs
from . import lazy_model as lz
from . import rule_kernel as rk

I32 = np.int32
_OBS_CACHE = {}


class LazyObservables:
    """Values of the model's observables per species, computed when a species is first seen. An observable of type
    Molecules counts the embeddings of its patterns in the species; one of type Species is 1 if any pattern matches.
    (This is BioNetGen's rule: checked against its network groups on FceRI, EGFR and BCR, every species.)"""

    def __init__(self, lm, names=None):
        from . import rbengine as rbe
        self.rbe, self.lm = rbe, lm
        obs = {n: (t, ps) for n, t, ps in lm.model.observables}
        obs["__hash__"] = ("hash", [])                       # an artificial coordinate: 1-999 from a hash of the species
        self.names = list(obs) if names is None else list(names)
        for n in self.names:
            if n not in obs:
                raise KeyError("the model has no observable %r (it has: %s)" % (n, ", ".join(obs)))
        self.defs = [obs[n] for n in self.names]
        # in Rust where the engine is Rust's (parallel, about 0.1-0.5 us a value against about 70 us here)
        self.rust = getattr(lm, "backend", "") == "rust" and hasattr(lm.eng, "observable_values")
        if self.rust:
            rn = list(lm.eng.observable_names())
            self.r_cols = [o for o, n in enumerate(self.names) if n != "__hash__"]
            self.r_which = [rn.index(self.names[o]) for o in self.r_cols]
        self.V = np.zeros((len(self.names), 256))           # (observable, species)
        self.n = 0
        self.seconds = 0.0

    def index(self, name):
        return self.names.index(name)

    def values(self):
        """(observables, species) for every species the model has now."""
        ns = self.lm.ns
        if ns > self.n:
            t0 = time.perf_counter()
            if ns > self.V.shape[1]:
                V = np.zeros((len(self.names), max(ns, 2 * self.V.shape[1]))); V[:, :self.n] = self.V[:, :self.n]; self.V = V
            if self.rust:
                if self.r_cols:
                    vals = np.asarray(self.lm.eng.observable_values(self.n, self.r_which)).reshape(-1, len(self.r_cols))
                    self.V[self.r_cols, self.n:self.n + len(vals)] = vals.T
                if "__hash__" in self.names:
                    o = self.names.index("__hash__")
                    for s in range(self.n, ns):
                        self.V[o, s] = 1 + zlib.crc32(self.lm.eng.key(s).encode()) % 999
            else:
                for s in range(self.n, ns):
                    key = self.lm.eng.key(s)
                    cx = self.rbe.parse_species(key)
                    for o, (typ, pats) in enumerate(self.defs):
                        if typ == "hash":
                            self.V[o, s] = 1 + zlib.crc32(key.encode()) % 999
                        elif typ == "Molecules":
                            self.V[o, s] = sum(len(self.rbe.embeddings(p, cx)) for p in pats)
                        else:
                            self.V[o, s] = 1.0 if any(self.rbe.embeddings(p, cx) for p in pats) else 0.0
            self.n = ns
            self.seconds += time.perf_counter() - t0
        return self.V[:, :ns]


@nb.njit(parallel=True, cache=True)
def _total_rates(SID, CNT, N, mm, p1, p2, k):
    """Total rate of every walker from slot tables (for the fixed-point scale)."""
    n = len(N); P = mm.shape[1]; R = len(p1)
    out = np.zeros(n)
    for i in nb.prange(n):
        M = np.zeros(P)
        D = np.zeros(R)
        for s in range(N[i]):
            c = SID[i, s]; x = float(CNT[i, s])
            for p in range(P):
                M[p] += x * mm[c, p]
            for r in range(R):
                if p2[r] >= 0:
                    D[r] += x * float(mm[c, p1[r]]) * float(mm[c, p2[r]])
        a = 0.0
        for r in range(R):
            if p2[r] < 0:
                a += k[r] * M[p1[r]]
            else:
                a += k[r] * (M[p1[r]] * M[p2[r]] - D[r])
        out[i] = a
    return out


class LazyWeightedEnsemble:
    def __init__(self, xml, pcoord, bins, target_count, tau, target=None, device="auto", seed=1, sort=True,
                 headroom_bits=6, amount=1.0, lm=None, observables=None, verbose=False, max_launch_events=2e8, tail=None, start=None, capacity=0, rules="auto", lanes=1, species="scan",
                 gc_cap=None, compact=None, gc="auto", resample_streams=False):
        """
        xml           BioNetGen XML model file (writeXML), or pass lm (a lazy_model.LazyRuleModel) and xml=None
        pcoord        observables, one per dimension: names, or {name: coefficient} for a linear combination
        bins          object with .assign(pcoord array) -> bin per walker (we_engine.RectBins, AdaptiveVoronoiBins, ...)
        target_count  walkers per occupied bin
        tau           segment length
        target        function(pcoord array) -> boolean mask of walkers to recycle, or None
        observables   further observables to evaluate per species (for reporting); pcoord's are always included
        device        "auto", "gpu" or "cpu"
        tail          GPU: walkers left running when the rest of a segment moves to the CPU (lazy_model.LazyGpuEngine)
        lanes         GPU only: lanes per walker (1, or 2-32 with incremental rates: a group of lanes works on each walker)
        rules         how the kernel gets the rule rates: "generated" (all recomputed per event, straight-line code),
                      "incr" (kept per walker, only the changed ones recomputed), or "auto": both timed on the ensemble
                      at iteration 3 and again whenever the ensemble has doubled since the last timing; the faster kept
        capacity      slots per walker to start with (more are added as needed; each new size compiles the kernel again,
                      which on a large model takes tens of seconds, so give about twice the species a walker will hold)
        start         starting state (also where recycled walkers go), {species id: copies}; default the seed species.
                      Species can be added with LazyRuleModel.add_species(bngl).
        gc            when to compact the dictionary (lazy_model.compact) before an iteration (KNOWN_ISSUES #45: it is
                      never pruned by itself): "auto" (default) once it holds more than lazy_model.gc_threshold(kept)
                      = max(65,536, 8 x the species the last compaction kept) - a function of the trajectory only, so
                      the same seed gives the same trajectory on every machine; None: never. The same process either
                      way; trajectories differ once a compaction renumbers the species.
        gc_cap        a fixed cap instead: compact once the dictionary holds more than this many species (overrides gc)
        compact       the compaction for this model: function(lm, states) -> (lm, states, info); default
                      lazy_model.compact (a model fed from elsewhere passes its own)
        """
        self.lm = lm if lm is not None else lz.LazyRuleModel(xml, amount=amount)
        dims = [{p: 1.0} if isinstance(p, str) else dict(p) for p in pcoord]
        names = []
        for d in dims:
            names += [n for n in d if n not in names]
        for n in observables or []:
            if n not in names:
                names.append(n)
        self._obs_names = tuple(names)
        ck = (id(self.lm), tuple(names))                    # observable values are shared by runs on the same model
        if ck not in _OBS_CACHE:
            _OBS_CACHE[ck] = LazyObservables(self.lm, names)
        self.obs = _OBS_CACHE[ck]
        self.C_pc = np.zeros((len(dims), len(names)))      # pcoord = C_pc @ observable values
        for i, d in enumerate(dims):
            for n, c in d.items():
                self.C_pc[i, names.index(n)] = c
        self.bins, self.target_count, self.tau, self.target = bins, int(target_count), float(tau), target
        if device == "auto":
            from .. import _backend
            device = "gpu" if _backend.get_backend("auto") is not None else "cpu"
        elif device in ("cuda", "metal"):
            self._backend = device
            device = "gpu"
        if not hasattr(self, "_backend"):
            self._backend = None
        self.device, self.sort, self.headroom, self.verbose = device, sort, int(headroom_bits), verbose
        self.max_launch_events, self.tail = float(max_launch_events), tail
        self.rng_seed = int(seed)
        self.resample_streams = bool(resample_streams)
        x0 = self.lm.x0 if start is None else start
        self.x_start = np.zeros(max(x0) + 1, np.int64)
        for s, v in x0.items():
            self.x_start[s] = v
        n = self.target_count
        ids = np.nonzero(self.x_start > 0)[0]
        SID = np.zeros((n, max(16, len(ids))), I32); CNT = np.zeros((n, max(16, len(ids))), np.uint32)
        SID[:, :len(ids)] = ids; CNT[:, :len(ids)] = self.x_start[ids]
        self.ens = we.SlotEnsemble(SID, CNT, np.full(n, len(ids), I32), self.lm.ns)
        self.w = np.full(n, 1.0 / n)
        self.key = np.zeros(n, np.int64)
        self.iteration = 0
        self.flux, self.n_walkers, self.events = [], [], []
        self.timing = {"propagate": 0.0, "kernel": 0.0, "fill": 0.0, "observables": 0.0, "pcoord_bins": 0.0,
                       "resample": 0.0, "gather": 0.0, "bin_update": 0.0}
        self.stats = {"launches": 0, "walker_misses": 0, "rebuilds": 0, "rescales": 0, "capacity_retries": 0,
                      "cpu_tail_walkers": 0, "compactions": 0}
        self.gc_cap = None if gc_cap is None else int(gc_cap)
        if gc not in ("auto", None):
            raise ValueError("gc must be 'auto' or None (a fixed cap is gc_cap=)")
        self.gc = gc
        self._gc_kept = 0                                       # species the last compaction kept (gc="auto")
        self._compact_fn = compact
        for e_ in getattr(self, "_engines", {}).values():
            if hasattr(e_, "release"):
                e_.release()
        self._engines = {}
        self.species = species                                  # "scan" or "bitmap": how a walker finds the species for a pattern
        self.lanes = int(lanes)                                 # GPU lanes per walker (coop_rule_kernel.py); above 1 needs incremental rates
        if self.lanes > 1:
            rules = "incr"
        self.rules_request = rules
        self.rules = "incr" if rules == "auto" else rules       # until the first timing
        self.probes = []                                        # (iteration, walkers, {rules: M events/s})
        self._probe_at = 0
        self.C = int(capacity)                              # the least slots per walker
        self._set_scale()
        if not self.resample_streams:
            we._seed(self.rng_seed)

    # ---- fixed-point scale and engines
    def _set_scale(self):
        """From the largest total rate in the ensemble now, with the headroom; the engines are rebuilt (the rate
        constants are compiled into the kernel)."""
        lm, e = self.lm, self.ens
        k = np.ascontiguousarray(lm.k_eff, np.float64)
        a = float(_total_rates(e.SID, e.CNT, e.N, np.ascontiguousarray(lm.mm[:lm.ns]), lm.p1.astype(np.int64), lm.p2.astype(np.int64), k).max())
        bits = 62 - self.headroom - int(math.ceil(math.log2(max(a, 1e-300))))
        while True:
            try:
                lm.set_scale(bits); break
            except ValueError:
                bits += 1
                if bits > 62 - int(math.ceil(math.log2(max(a, 1e-300)))):
                    raise
        for e_ in getattr(self, "_engines", {}).values():
            if hasattr(e_, "release"):
                e_.release()
        self._engines = {}

    def _engine(self, C, rules=None):
        """An engine for C slots per walker. The kernel is compiled for a species map of a power-of-two size (at
        least twice the slots); the slot count itself is a run-time argument, so one compiled kernel serves any C up
        to half its map."""
        hc = 1 << max(4, int(math.ceil(math.log2(2 * max(C, 8)))))
        key = (hc, rules or self.rules)
        if key not in self._engines:
            self._engines[key] = (lz.LazyGpuEngine(self.lm, hc // 2, tail=self.tail, rules=key[1], lanes=self.lanes if key[1] == "incr" else 1,
                                                             species=self.species if self.lanes == 1 or key[1] != "incr" else "scan",
                                                             backend=self._backend) if self.device == "gpu"
                                  else lz.LazyCpuEngine(self.lm, hc // 2, rules=key[1], species=self.species))
            self.stats["rebuilds"] += 1
        eng = self._engines[key]
        eng.C = int(C)
        return C, eng

    def slots(self, present):
        """Slots per walker: twice the most species a walker holds, plus 16, in steps of 16, but not far beyond the
        number of species known (a walker cannot hold more; a segment that runs out is repeated with twice as many)."""
        ns = self.lm.ns
        C = min(2 * present + 16, ns + max(64, ns // 4))
        C = max(C, present + 16, self.C)
        return int((C + 15) // 16 * 16)

    def _fit(self, ens, C):
        """Slot tables C wide (the kernel's width)."""
        W = ens.SID.shape[1]
        if W == C:
            return ens.SID, ens.CNT
        if W > C:
            if ens.N.max() > C:
                raise ValueError("walkers hold more species than the engine's slots")
            return np.ascontiguousarray(ens.SID[:, :C]), np.ascontiguousarray(ens.CNT[:, :C])
        SID = np.zeros((len(ens), C), I32); CNT = np.zeros((len(ens), C), np.uint32)
        SID[:, :W] = ens.SID; CNT[:, :W] = ens.CNT
        return SID, CNT

    def _propagate(self, seed, expected):
        while True:
            present = int(self.ens.N.max())
            C, eng = self._engine(self.slots(present))
            SID, CNT = self._fit(self.ens, C)
            chunks = 1
            if self.device == "gpu" and expected:
                chunks = max(1, int(math.ceil(1.3 * expected / self.max_launch_events)))
            if getattr(eng, "backend_name", None) in ("metal", "hip"):
                o = eng.segment(SID, CNT, self.ens.N, seed, self.tau, chunks=chunks, _nocopy=True)
            else:
                o = eng.segment(SID, CNT, self.ens.N, seed, self.tau, chunks=chunks)
            if o["flag"] is None:
                return o
            if o["flag"] == "capacity":
                self.C = 2 * C; self.stats["capacity_retries"] += 1          # a floor from now on
            elif o["flag"] == "overflow":
                self.headroom += 4; self.stats["rescales"] += 1
                if self.headroom > 44:
                    raise RuntimeError("the total rate keeps leaving the fixed-point range")
                self._set_scale()
            else:
                raise RuntimeError("kernel error: %s" % o["flag"])

    def probe(self):
        """Time both ways of getting the rule rates on a short piece of the current ensemble's segment; keep the faster.
        (The pieces' results are discarded; entries they fill stay in the dictionary.)"""
        t0 = time.perf_counter()
        present = int(self.ens.N.max()); C = self.slots(present)
        SID, CNT = self._fit(self.ens, C)
        rate = {}
        if getattr(self.lm, "fn", None) is not None:             # functional rate laws run on "incr" only (rule_kernel)
            self.rules = "incr"
            self.probes.append((self.iteration, len(self.ens), rate, self.rules))
            return
        for rules in ("generated", "incr"):
            _, eng = self._engine(C, rules)
            eng.segment(SID, CNT, self.ens.N, 99991, self.tau / 100)           # compiles; fills what the piece needs
            o = eng.segment(SID, CNT, self.ens.N, 99992, self.tau / 5)
            if o["flag"] is None:
                eng.segment(SID, CNT, self.ens.N, 99992, self.tau / 5)         # the same piece again: the tables are warm
                o = eng.segment(SID, CNT, self.ens.N, 99992, self.tau / 5)
            if o["flag"] is None and o["kernel_seconds"] > 0:
                rate[rules] = float(o["events"].sum()) / o["kernel_seconds"] / 1e6
        if rate:
            self.rules = max(rate, key=rate.get)
        self.probes.append((self.iteration, len(self.ens), rate, self.rules))
        self.timing["probe"] = self.timing.get("probe", 0.0) + time.perf_counter() - t0
        if self.verbose:
            print("    rule rates probe at iteration %d, %d walkers (M events/s): %s -> %s" % (self.iteration, len(self.ens),
                  ", ".join("%s %.1f" % kv for kv in rate.items()), self.rules))

    # ---- dictionary compaction
    def compact(self):
        """Compact the dictionary now (lazy_model.compact, or the model's own): a fresh model holding only the species
        some walker - or the start state, where recycled walkers go - still has; the ensemble and the start state
        renumbered, the observables and engines rebuilt for the new model, the old model released."""
        t0 = time.perf_counter()
        e, old = self.ens, self.lm
        ids = np.nonzero(self.x_start > 0)[0]
        k = max(len(ids), 1)
        XS = np.zeros((1, k), I32); XC = np.zeros((1, k), np.uint32)
        XS[0, :len(ids)] = ids; XC[0, :len(ids)] = self.x_start[ids]
        fn = self._compact_fn or lz.compact
        lm, ((S2, C2, N2), (XS2, _, _)), info = fn(old, [(e.SID, e.CNT, e.N), (XS, XC, np.array([len(ids)], I32))])
        x = np.zeros(int(XS2[0, :len(ids)].max()) + 1 if len(ids) else 1, np.int64)
        x[XS2[0, :len(ids)]] = self.x_start[ids]
        self.x_start = x
        self.lm = lm
        self.ens = we.SlotEnsemble(np.ascontiguousarray(S2), np.ascontiguousarray(C2), np.ascontiguousarray(N2), lm.ns)
        _OBS_CACHE.pop((id(old), self._obs_names), None)        # the cache would keep the old model (and its memory) alive
        ck = (id(lm), self._obs_names)
        _OBS_CACHE[ck] = self.obs = LazyObservables(lm, list(self._obs_names))
        for e_ in getattr(self, "_engines", {}).values():
            if hasattr(e_, "release"):
                e_.release()
        self._engines = {}
        self.stats["compactions"] += 1
        self._gc_kept = int(info["after"])
        self.timing["compact"] = self.timing.get("compact", 0.0) + time.perf_counter() - t0
        if self.verbose:
            print("    compacted the dictionary: %d species -> %d (%.1f s)" % (info["before"], info["after"], info["seconds"]))
        return info

    # ---- one iteration
    def step(self):
        if self.gc_cap is not None:
            if self.lm.ns > self.gc_cap:
                self.compact()
        elif self.gc == "auto" and self.lm.ns > lz.gc_threshold(self._gc_kept):
            self.compact()
        if self.rules_request == "auto" and self.iteration >= 3 and len(self.ens) >= 2 * self._probe_at:
            self._probe_at = len(self.ens)
            self.probe()
        t0 = time.perf_counter()
        expected = float(self.key.sum()) if self.iteration > 0 else None
        o = self._propagate(_inputs.step_seed(self.rng_seed, self.iteration), expected)
        ev = o["events"]
        ens1 = we.SlotEnsemble(o["SID"], o["CNT"], o["N"], self.lm.ns)
        near_limit = float(o["max_total"].max()) * 4.0 > 2.0 ** 62
        for k_ in ("launches", "walker_misses", "cpu_tail_walkers"):
            self.stats[k_] += o.get(k_, 0)
        t1 = time.perf_counter()
        V = self.obs.values()                                    # new species: their observable values
        t1b = time.perf_counter()
        ov = ens1.pcoord(np.ascontiguousarray(V))                # (walkers, observables)
        pc = ov @ self.C_pc.T
        flux = 0.0
        pc_end = pc
        if self.target is not None:
            hit = self.target(pc)
            if hit.any():
                flux = float(self.w[hit].sum())
                pc_end = pc.copy()
                ens1.reset(hit, self.x_start)
                ov[hit] = self.x_start @ V[:, :len(self.x_start)].T
                pc[hit] = ov[hit] @ self.C_pc.T
        b = self.bins.assign(pc)
        t2 = time.perf_counter()
        self.last = {"pcoord": pc, "observables": ov, "weights": self.w, "bins": b}   # before resampling
        if self.resample_streams:
            w2, parents = we.resample(b, self.w, self.target_count, seed=self.rng_seed, iteration=self.iteration)
        else:
            w2, parents = we.resample(b, self.w, self.target_count)
        key = ev[parents]
        if self.sort:                     # True / "asc" (default, as WeightedEnsemble): fewest first; "desc": busiest first
            order = np.argsort(-key if self.sort == "desc" else key, kind="stable")
            if self.device == "cpu":
                T = max(1, nb.get_num_threads())
                order = np.concatenate([order[t::T] for t in range(T)])
            w2, parents, key = w2[order], parents[order], key[order]
        if hasattr(self.bins, "update"):
            t5 = time.perf_counter()
            self.bins.update(pc_end, self.iteration + 1)
            self.timing["bin_update"] += time.perf_counter() - t5
        t3 = time.perf_counter()
        self.ens, self.w, self.key = ens1.take(parents), w2, key
        t4 = time.perf_counter()
        self.timing["propagate"] += t1 - t0; self.timing["kernel"] += o["kernel_seconds"]; self.timing["fill"] += o["engine_seconds"]
        self.timing["observables"] += t1b - t1; self.timing["pcoord_bins"] += t2 - t1b
        self.timing["resample"] += t3 - t2; self.timing["gather"] += t4 - t3
        self.flux.append(flux); self.n_walkers.append(len(ev)); self.events.append(int(ev.sum()))
        self.iteration += 1
        if near_limit:
            self.headroom += 4; self.stats["rescales"] += 1
            self._set_scale()
        if self.verbose:
            print("iteration %d: %d walkers, %d events, %d species, %d dictionary entries, flux %.3g"
                  % (self.iteration, len(ev), ev.sum(), self.lm.ns, self.lm.stats["entries"], flux))

    def run(self, n_iter, observe=None):
        out = []
        for _ in range(n_iter):
            self.step()
            if observe is not None:
                out.append(observe(self))
        return out

