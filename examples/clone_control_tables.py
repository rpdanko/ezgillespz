"""
clone_control_tables.py - control tables h(n) for ezgillespz.cloning.CloneControl on the Schlogl J0 model (helper of
examples/14_controlled_cloning.py). Exact float64 linear algebra on the host (scipy's eigh_tridiagonal), no sampling.

  perron_voxel(beta, k2, Om, cap, s)       the right Perron eigenvector h(n) and root theta of ONE well-mixed volume's
                                           J0-tilted generator (J0 = births - deaths; h = D v from the symmetrised
                                           tridiagonal's top vector v), capped at n = cap, and the s = 0 stationary
                                           law pi(n). A lattice voxel and the whole lattice at fast diffusion are both
                                           such a volume (Om = the voxel's or the lattice's volume)
  perron_voxel(..., hop=D, nbr=2)          the same voxel with its hops as a mean-field bath (self-consistent mean)

h is only a control: any positive table gives the same estimator target (CloneControl's exact reweighting); the better
h approximates the eigenvector of the whole system, the smaller the clone weights' spread.
"""
import math

import numpy as np
from scipy.linalg import eigh_tridiagonal

DELTA, K1 = 23.0, 9.0


def _rates(beta, k2, Om, cap, s, hop=0.0, nbr=2, m_in=0.0):
    n = np.arange(cap + 1, dtype=np.float64)
    bp = np.full(cap + 1, beta * Om)
    ap = K1 / Om * n * (n - 1)
    hin = np.full(cap + 1, nbr * hop * m_in)
    bp[-1] = ap[-1] = hin[-1] = 0.0
    bm = DELTA * n
    am = k2 / Om ** 2 * n * (n - 1) * (n - 2)
    hout = nbr * hop * n
    esc = bp + ap + hin + bm + am + hout
    up = bp[:-1] * math.exp(s) + ap[:-1] + hin[:-1]          # tilted up-rate from m
    dn = bm[1:] * math.exp(-s) + am[1:] + hout[1:]            # tilted down-rate from m + 1
    return up, dn, esc


def _top(up, dn, esc):
    e = np.sqrt(up * dn)
    w, v = eigh_tridiagonal(-esc, e, select="i", select_range=(len(esc) - 1, len(esc) - 1))
    v = np.abs(v[:, 0])
    lnD = np.concatenate([[0.0], np.cumsum(0.5 * (np.log(dn) - np.log(up)))])
    lv = np.log(np.maximum(v, 1e-300))
    lh = lnD + lv                                             # right eigenvector h = D v
    ll = -lnD + lv                                            # left eigenvector l = D^-1 v
    return float(w[0]), lh, ll


def perron_voxel(beta, k2, Om, cap, s, hop=0.0, nbr=2, sweeps=50):
    """(h normalised to h(0) = 1 in log space -> exp, theta, pi0, m_in)."""
    m_in = 0.0
    if hop > 0:
        up, dn, esc = _rates(beta, k2, Om, cap, 0.0)
        p = np.concatenate([[0.0], np.cumsum(np.log(up) - np.log(dn))]); p = np.exp(p - p.max()); p /= p.sum()
        m_in = float((np.arange(cap + 1) * p).sum())
        for _ in range(sweeps):
            th, lh, ll = _top(*_rates(beta, k2, Om, cap, s, hop, nbr, m_in))
            q = lh + ll; q = np.exp(q - q.max()); q /= q.sum()
            m_new = float((np.arange(cap + 1) * q).sum())
            if abs(m_new - m_in) < 1e-12:
                m_in = m_new; break
            m_in = m_new
    th, lh, ll = _top(*_rates(beta, k2, Om, cap, s, hop, nbr, m_in))
    lh = lh - lh[0]
    up0, dn0, _ = _rates(beta, k2, Om, cap, 0.0)
    p = np.concatenate([[0.0], np.cumsum(np.log(up0) - np.log(dn0))]); p = np.exp(p - p.max()); p /= p.sum()
    return np.exp(np.clip(lh, -700, 700)), th, p, m_in
