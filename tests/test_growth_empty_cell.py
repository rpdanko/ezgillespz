"""Growth: a cell that starts empty (M = 0) must re-level as soon as it gains mass (adversarial review 16 Nov
2026). bounds(0) gave M_lo = 0 with a positive M_hi, so the walker never paused while 0 < M <= M_hi and
the class-1 test mulhi(z4, M) >= 0 rejected every two-molecule proposal: dimers almost never formed."""
import os

import numpy as np

import ezgillespz as gg
from ezgillespz.growth import GrowthEngine

CELL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "growing_cell.net")


def exact_from_empty(model, m_ref, t, mmax=70):
    """Exact CME of growing_cell with a volume-free birth (rate kb), P + P at ka m_ref / M p (p - 1), from P = D = 0:
    mean and variance of D at time t. Uniformization over P + 2 D <= mmax (births past mmax are lost; < 1e-12)."""
    kb, kd, ka, ku = (float(model.rates[j]) for j in range(4))
    states = [(p, d) for d in range(mmax // 2 + 1) for p in range(mmax + 1) if p + 2 * d <= mmax]
    ix = {s: n for n, s in enumerate(states)}
    Q = np.zeros((len(states), len(states)))

    def add(n, dst, rate):
        if dst is not None:
            Q[dst, n] += rate
        Q[n, n] -= rate

    for (p, d), n in ix.items():
        M = p + 2 * d
        add(n, ix.get((p + 1, d)), kb)
        if p:
            add(n, ix[(p - 1, d)], kd * p)
        if p >= 2:
            add(n, ix[(p - 2, d + 1)], ka * m_ref / M * p * (p - 1))
        if d:
            add(n, ix[(p + 2, d - 1)], ku * d)
    p0 = np.zeros(len(states))
    p0[ix[(0, 0)]] = 1.0
    lam = float(-np.diag(Q).min()) * 1.02
    Pm = np.eye(len(states)) + Q / lam
    term, w = p0.copy(), np.exp(-lam * t)
    acc, tot, k = w * term, w, 0
    while tot < 1 - 1e-13:
        k += 1
        term = Pm @ term
        w *= lam * t / k
        acc += w * term
        tot += w
    dd = np.array([s[1] for s in states], float)
    mass = acc.sum()
    mu = float(acc @ dd) / mass
    return mu, float(acc @ dd ** 2) / mass - mu ** 2, 1.0 - mass


def test_empty_cell_relevels_when_it_gains_mass():
    m = gg.load_net(CELL)
    m.set_scale(40)
    n, t = 20000, 1.0
    vc = np.array([0, 0, 1, 0], np.int32)               # birth volume-free: an empty cell can grow
    o = GrowthEngine(m, mass="Mass", m_ref=40, vc=vc, step=0.1).segment(gg.tile([0, 0], n), 5, t)
    mu, var, lost = exact_from_empty(m, 40, t)
    assert lost < 1e-6
    z = (o["X"][:, 1].mean() - mu) / np.sqrt(var / n)
    print("mean D %.4f, exact %.4f, z %.2f" % (o["X"][:, 1].mean(), mu, z))
    assert abs(z) < 4.5, z


def test_split_engine_from_empty_cell():
    """SplitGrowthEngine (growth_we) takes the same bounds: with no division its walkers are GrowthEngine's."""
    from ezgillespz.growth_we import SplitGrowthEngine
    m = gg.load_net(CELL)
    m.set_scale(40)
    vc = np.array([0, 0, 1, 0], np.int32)
    X = gg.tile([0, 0], 2000)
    a = GrowthEngine(m, mass="Mass", m_ref=40, vc=vc, step=0.1).segment(X, 9, 1.0)
    b = SplitGrowthEngine(m, mass="Mass", m_ref=40, vc=vc, step=0.1).segment_split(X, 9, 1.0)
    assert (a["X"] == b["X"][:len(X)]).all()
    assert a["X"][:, 1].mean() > 1.0
