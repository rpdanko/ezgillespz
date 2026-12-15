"""Plain simulation of the gene switch with bngsim, for the weighted-ensemble checks: N trajectories from the model's
initial state, its two observables (Atot, Btot) recorded every 100 time units (one segment) up to T segments,
saved as int16 [N, T + 1, 2]. The file is saved every 20,000 trajectories, so a long run can be stopped and used.

  python plain_ab.py CASE N SEED0 OUT.npy T
  python plain_ab.py results/westpa_compare/cases/exmisa_x1.npz 120000 1 results/westpa_compare/plain/plain_ab_0.npy 30

The recorded check (docs/RESULTS.md §17) used two files of 120,000 trajectories each, 30 segments; give the second
file a SEED0 that keeps the seed ranges apart.
"""
import sys, warnings, numpy as np
warnings.filterwarnings("ignore")
import bngsim
case = np.load(sys.argv[1], allow_pickle=True); N = int(sys.argv[2]); seed0 = int(sys.argv[3]); T = int(sys.argv[5])
model = bngsim.Model.from_net(str(case["net"])); sim = bngsim.Simulator(model, method="ssa")
out = np.zeros((N, T + 1, 2), np.int16)
for r in range(N):
    model.reset(); res = sim.run(t_span=(0, 100.0 * T), n_points=T + 1, seed=seed0 + r)
    out[r] = np.asarray(res.observables)
    if (r + 1) % 20000 == 0:
        np.save(sys.argv[4], out[:r + 1])
np.save(sys.argv[4], out); print("done")
