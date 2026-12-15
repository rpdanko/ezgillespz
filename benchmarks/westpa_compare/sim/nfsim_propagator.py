"""NFsim as a weighted-ensemble propagator, the only way the existing tools allow in one process: bngsim's built-in
NFsim keeps one live system, and one in-memory snapshot of it per walker. For each segment the parent's snapshot is
restored, the segment is simulated, and the result is saved as the walker's snapshot. A parent's snapshot is given
up when its last child has run, so about one snapshot per walker is held. The snapshots live in this process only:
the run cannot be split over worker processes or continued after the process ends."""
import os, time, warnings
from collections import defaultdict
import numpy as np
from westpa.core.propagators import WESTPropagator

HASH = 65521


class NfsimPropagator(WESTPropagator):
    def __init__(self, rc=None):
        super().__init__(rc)
        case = np.load(os.environ["WE_CASE"], allow_pickle=True)
        self.tau = float(os.environ["WE_TAU"])
        self.xml = str(case["xml"])
        self.t_pre = float(case["t_pre"])
        self.s = None
        self.label, self.free, self.made = {}, [], 0

    def _open(self):
        from bngsim import NfsimSession
        t0 = time.time()
        self.s = NfsimSession(self.xml, block_same_complex_binding=False)
        self.s.initialize(int(os.environ.get("WE_SEED", "11")))
        self.steps = int(self.s.simulate(0.0, self.t_pre, 2).solver_stats["n_steps"])      # the evolved starting state
        self.s.save_concentrations("start")
        self.wobs = np.random.default_rng(7).integers(1, 1000, size=len(self.s.get_observable_names())).astype(np.float64)
        with open("nfsim_open.log", "a") as f:
            f.write("opened and evolved to the start in %.1f s (%d events)\n" % (time.time() - t0, self.steps))

    def get_pcoord(self, state):
        state.pcoord = [0.0]

    def gen_istate(self, basis_state, initial_state):
        return initial_state

    def propagate(self, segments):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.s is None:
                self._open()
            first = segments[0].n_iter == 1
            kids = defaultdict(list)
            for seg in segments:
                kids[seg.parent_id].append(seg)
            new = {}
            t_restore = t_sim = t_save = 0.0
            for pid, group in kids.items():
                parent = "start" if first else self.label[pid]
                for j, seg in enumerate(group):
                    t0 = time.time()
                    self.s.restore_concentrations(parent)
                    t1 = time.time()
                    n = int(self.s.simulate(0.0, self.tau, 2, relative_time=True).solver_stats["n_steps"])
                    t2 = time.time()
                    if j == len(group) - 1 and parent != "start":
                        lab = parent                                    # the parent is no longer needed: its slot is reused
                    elif self.free:
                        lab = self.free.pop()
                    else:
                        lab = "w%d" % self.made; self.made += 1
                    self.s.save_concentrations(lab)
                    t3 = time.time()
                    new[seg.seg_id] = lab
                    obs = np.array(self.s.get_observable_values())
                    seg.data["events"] = np.array([n - self.steps], np.int64); self.steps = n
                    seg.pcoord[-1, 0] = float(int(np.dot(self.wobs, obs)) % HASH)
                    seg.walltime = time.time() - t0
                    seg.cputime = seg.walltime
                    seg.status = seg.SEG_STATUS_COMPLETE
                    t_restore += t1 - t0; t_sim += t2 - t1; t_save += t3 - t2
            used = set(new.values())
            self.free += [l for l in set(self.label.values()) if l not in used]
            self.label = new
            rss = 0.0
            for line in open("/proc/self/status"):
                if line.startswith("VmRSS"):
                    rss = float(line.split()[1]) / 1024.0
            with open("nfsim_open.log", "a") as f:
                f.write("iteration %d: %d segments, restore %.1f s, simulate %.1f s, save %.1f s, %d snapshots made, memory %.0f MB\n"
                        % (segments[0].n_iter, len(segments), t_restore, t_sim, t_save, self.made, rss))
        return segments
