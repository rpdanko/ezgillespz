"""
Pluggable and binless resamplers for ``ezgillespz.weighted_ensemble.WeightedEnsemble``.

Provides drop-in alternatives to fixed rectangular or static Voronoi bins — implementing
REVO (Donyapour, Roussey & Dickson 2019, *J. Chem. Phys.* 150:244112) and adaptive
k-means++ binless weighted ensemble resampling:

  - ``REVOResampler``: exact REVO binless variation-optimizing resampler using the
    published novelty function ``phi_i = max(0, log(w_i / p_min) + log(char_weight))``
    (default ``char_weight = 100.0``) and variation-maximizing merge-pair selection.
  - ``KMeansBinlessResampler``: adaptive per-iteration k-means++ clustering followed by
    exact splitmix64 WESTPA-rule resampling within each dynamic cluster.
  - ``validate_resampling``: helper enforcing exact weight conservation and valid parent
    indices for any custom user-supplied resampler callable.

Every stochastic choice (merge-parent selection, k-means++ seeding) draws from
ezgillespz's deterministic 64-bit ``splitmix64`` stream seeded by ``(seed, iteration)``
so trajectories are bit-reproducible across runs and independent of NumPy/Numba global RNG.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import numpy as np


_MASK64 = (1 << 64) - 1
_TWO64 = 1 << 64
_GAMMA = 0x9E3779B97F4A7C15
_U53 = 1.0 / float(1 << 53)


def _mix64(z: int) -> int:
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


class _Stream:
    """Deterministic splitmix64 stream keyed by (seed, iteration, tag)."""
    __slots__ = ("state",)

    def __init__(self, seed: int, iteration: int, tag: int = 0):
        s = _mix64((int(seed) & _MASK64) ^ 0xA0761D6478BD642F)
        s = _mix64(s ^ ((int(iteration) + 1) * _GAMMA & _MASK64))
        s = _mix64(s ^ ((int(tag) + 1) * 0xE7037ED1A0B428DB & _MASK64))
        self.state = s

    def uniform(self) -> float:
        self.state = (self.state + _GAMMA) & _MASK64
        return (_mix64(self.state) >> 11) * _U53

    def randint(self, n: int) -> int:
        if n <= 1:
            return 0
        thresh = _TWO64 % n
        while True:
            self.state = (self.state + _GAMMA) & _MASK64
            x = _mix64(self.state)
            if x >= thresh:
                return int(x % n)


def validate_resampling(
    w_in: np.ndarray,
    w_out: np.ndarray,
    parents: np.ndarray,
    *,
    rtol: float = 1e-12,
    atol: float = 1e-14,
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate that a resampler preserves total weight and returns valid parent indices."""
    w_out = np.asarray(w_out, dtype=np.float64)
    parents = np.asarray(parents, dtype=np.int64)
    if w_out.ndim != 1 or parents.ndim != 1 or len(w_out) != len(parents):
        raise ValueError("resampler must return 1-D arrays (w_new, parents) of equal length")
    if len(w_out) == 0:
        raise ValueError("resampler returned an empty ensemble")
    if np.any(w_out < 0.0) or not np.all(np.isfinite(w_out)):
        raise ValueError("resampler produced negative or non-finite weights")
    if np.any(parents < 0) or np.any(parents >= len(w_in)):
        raise ValueError("resampler produced out-of-range parent indices")
    s_in = float(np.sum(w_in))
    s_out = float(np.sum(w_out))
    if not math.isclose(s_in, s_out, rel_tol=rtol, abs_tol=atol):
        raise ValueError(f"resampler did not conserve total weight: in={s_in!r}, out={s_out!r}")
    return w_out, parents


def _pairwise_distance(pc: np.ndarray, standardize: bool = False) -> np.ndarray:
    """Compute (N, N) Euclidean (or z-scored) distance matrix on progress coordinates."""
    X = np.atleast_2d(np.asarray(pc, dtype=np.float64))
    if standardize and len(X) > 1:
        sd = X.std(axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        X = (X - X.mean(axis=0)) / sd
    diff = X[:, None, :] - X[None, :, :]
    return np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))


class REVOResampler:
    """
    Binless Resampling of Ensembles by Variation Optimization (REVO;
    Donyapour, Roussey & Dickson, 2019, *J. Chem. Phys.* 150:244112).

    Maintains a fixed walker budget ``n_walkers`` without any bin grid. Each iteration
    greedily proposes (clone highest-variation walker, merge the eligible pair that
    maximizes expected post-merge ensemble variation) moves that strictly increase:

        V = (1/2) * sum_i sum_j phi_i * phi_j * (d_ij / d_char)^alpha

    with novelty weight:

        phi_i = max(0, log(w_i / p_min) + log(char_weight))

    (default ``char_weight = 100.0`` per Donyapour et al. 2019). Merge survivors are drawn
    with exact weight-proportional probability ``w_i / (w_i + w_j)``, keeping the ensemble
    expectation strictly unbiased.

    Parameters
    ----------
    n_walkers : int or None
        Target total walker count (defaults to ``len(w)`` if None).
    p_min : float
        Minimum allowed walker weight (walkers below ``2 * p_min`` are not cloned).
    p_max : float
        Maximum allowed walker weight (pairs summing above ``p_max`` are not merged).
    alpha : float
        Distance exponent in variation objective (default 4.0, per Donyapour et al. 2019).
    char_weight : float
        Positive constant ``C`` inside ``phi_i = max(0, log(w_i / p_min) + log(C))``
        (default 100.0, per Donyapour et al. 2019).
    max_distance : float or None
        Optional hard distance cap above which two walkers will never be merged.
    standardize : bool
        If True, z-score each progress-coordinate dimension before computing distances.
    metric : callable or None
        Optional custom distance matrix callable ``metric(pc) -> (N, N) float64``.
    max_moves : int or None
        Maximum clone/merge pairs per iteration (defaults to ``n_walkers // 2``).
    """

    def __init__(
        self,
        n_walkers: Optional[int] = None,
        *,
        p_min: float = 1e-12,
        p_max: float = 0.5,
        alpha: float = 4.0,
        char_weight: float = 100.0,
        max_distance: Optional[float] = None,
        standardize: bool = False,
        metric: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        max_moves: Optional[int] = None,
    ):
        if char_weight <= 0.0:
            raise ValueError(f"char_weight must be > 0, got {char_weight!r}")
        if p_min <= 0.0:
            raise ValueError(f"p_min must be > 0, got {p_min!r}")
        self.n_walkers = None if n_walkers is None else int(n_walkers)
        self.p_min = float(p_min)
        self.p_max = float(p_max)
        self.alpha = float(alpha)
        self.char_weight = float(char_weight)
        self._log_c = math.log(self.char_weight)
        self.max_distance = None if max_distance is None else float(max_distance)
        self.standardize = bool(standardize)
        self.metric = metric
        self.max_moves = max_moves
        self.history = []  # list of (iteration, n_moves, variation_before, variation_after)

    def _phi(self, weights: np.ndarray) -> np.ndarray:
        safe_w = np.maximum(weights, 1e-300)
        return np.maximum(0.0, np.log(safe_w / max(self.p_min, 1e-300)) + self._log_c)

    def _phi_scalar(self, w: float) -> float:
        return max(0.0, math.log(max(w, 1e-300) / max(self.p_min, 1e-300)) + self._log_c)

    def _variation_state(self, D_pow: np.ndarray, weights: np.ndarray, counts: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(V, v_i, eff_phi, q)` where `q = D_pow @ eff_phi` and `v_i = eff_phi * q`."""
        active = counts > 0
        eff_phi = np.zeros_like(weights)
        if np.any(active):
            eff_phi[active] = counts[active] * self._phi(weights[active] / counts[active])
        q = D_pow @ eff_phi
        v_i = eff_phi * q
        return float(0.5 * np.sum(v_i)), v_i, eff_phi, q

    def _best_merge_pair_exact(
        self,
        D: np.ndarray,
        D_pow: np.ndarray,
        c_idx: int,
        merge_elig: np.ndarray,
        slot_w: np.ndarray,
        slot_c: np.ndarray,
        eff_phi: np.ndarray,
        q: np.ndarray,
        v_cur: float,
    ) -> Tuple[Optional[Tuple[int, int]], float]:
        """Exact REVO merge-pair selection: among all eligible pairs `(i, j)` in `merge_elig`
        satisfying `w_i + w_j <= p_max` (and `D[i, j] <= max_distance` if set), find the pair
        that MAXIMIZES the exact expected post-(clone c_idx + merge i,j) ensemble variation
        `E[V_after] = (w_i/(w_i+w_j)) V(keep i) + (w_j/(w_i+w_j)) V(keep j)`."""
        # Exact variation after cloning c_idx (one-rank update of eff_phi and q)
        w_c = float(slot_w[c_idx])
        c_c = int(slot_c[c_idx])
        u_c_new = (c_c + 1) * self._phi_scalar(w_c / (c_c + 1))
        du_c = u_c_new - float(eff_phi[c_idx])
        q_c = q + du_c * D_pow[:, c_idx]
        v_after_clone = v_cur + du_c * float(q[c_idx])  # D_pow[c, c] == 0

        m = len(merge_elig)
        if m < 2:
            return None, -1.0

        # Vectorized exact O(1)-per-pair evaluation over upper triangle of merge_elig
        ii, jj = np.triu_indices(m, k=1)
        ia = merge_elig[ii]
        ib = merge_elig[jj]

        wi = slot_w[ia]
        wj = slot_w[ib]
        wsum = wi + wj
        valid = wsum <= self.p_max
        if self.max_distance is not None:
            valid &= (D[ia, ib] <= self.max_distance)
        if not np.any(valid):
            return None, -1.0

        ia = ia[valid]
        ib = ib[valid]
        wi = wi[valid]
        wj = wj[valid]
        wsum = wsum[valid]

        ui = eff_phi[ia]
        uj = eff_phi[ib]
        qi = q_c[ia]
        qj = q_c[ib]
        m_ij = D_pow[ia, ib]
        u_merged = self._phi(wsum)

        # Exact delta V when keeping ia (dropping ib):
        # dV_i = (u_merged - ui) * qi - uj * qj - (u_merged - ui) * uj * m_ij
        di = u_merged - ui
        dv_keep_i = di * qi - uj * qj - di * uj * m_ij

        # Exact delta V when keeping ib (dropping ia):
        dj = u_merged - uj
        dv_keep_j = dj * qj - ui * qi - dj * ui * m_ij

        # Exact expected post-move variation over unbiased weight-proportional survivor draw
        safe_sum = np.where(wsum > 0.0, wsum, 1.0)
        e_v_new = v_after_clone + (wi * dv_keep_i + wj * dv_keep_j) / safe_sum

        best_k = int(np.argmax(e_v_new))
        return (int(ia[best_k]), int(ib[best_k])), float(e_v_new[best_k])

    def __call__(
        self,
        pc: np.ndarray,
        w: np.ndarray,
        *,
        ens=None,
        seed: int = 1,
        iteration: int = 0,
        target_count: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        w = np.asarray(w, dtype=np.float64)
        n = len(w)
        target_n = self.n_walkers if self.n_walkers is not None else n
        rng = _Stream(seed, iteration, tag=1)

        if n == 0:
            raise ValueError("empty ensemble")
        if n == 1:
            return np.full(target_n, w[0] / target_n, dtype=np.float64), np.zeros(target_n, dtype=np.int64)

        D = self.metric(pc) if self.metric is not None else _pairwise_distance(pc, standardize=self.standardize)
        D = np.asarray(D, dtype=np.float64)
        d_scale = float(np.max(D))
        if d_scale <= 0.0:
            if target_n == n:
                return w.copy(), np.arange(n, dtype=np.int64)
            return self._resize_only(w, target_n, rng)

        D_pow = (D / d_scale) ** self.alpha
        np.fill_diagonal(D_pow, 0.0)

        # Working slots: slot idx holds original walker `idx` with total weight `slot_w[idx]`
        # and copy count `slot_c[idx]` (0 if merged away into another surviving slot).
        slot_w = w.copy()
        slot_c = np.ones(n, dtype=np.int64)

        # Step 1: if len(w) != target_n, first bring total copies to target_n
        while int(slot_c.sum()) < target_n:
            active = np.where(slot_c > 0)[0]
            best = active[int(np.argmax(slot_w[active] / slot_c[active]))]
            slot_c[best] += 1
        while int(slot_c.sum()) > target_n:
            active = np.where(slot_c > 0)[0]
            if len(active) < 2:
                slot_c[active[0]] -= 1
                continue
            i_m, j_m = self._closest_pair(D, active, slot_w)
            self._merge_slots(i_m, j_m, slot_w, slot_c, rng)

        # Step 2: REVO greedy variation-maximizing clone+merge moves (Donyapour et al. 2019)
        v_init, v_i, eff_phi, q = self._variation_state(D_pow, slot_w, slot_c)
        v_cur = v_init
        max_moves = self.max_moves if self.max_moves is not None else max(1, target_n // 2)
        n_moves = 0

        for _ in range(max_moves):
            clone_elig = np.where((slot_c > 0) & ((slot_w / (slot_c + 1)) >= self.p_min))[0]
            if len(clone_elig) == 0:
                break
            c_idx = int(clone_elig[int(np.argmax(v_i[clone_elig]))])

            # Eligible merge candidates: active singleton slots excluding c_idx
            merge_elig = np.where((slot_c == 1) & (np.arange(n) != c_idx))[0]
            if len(merge_elig) < 2:
                break

            pair, best_e_v = self._best_merge_pair_exact(
                D, D_pow, c_idx, merge_elig, slot_w, slot_c, eff_phi, q, v_cur,
            )
            if pair is None or best_e_v <= v_cur * (1.0 + 1e-12):
                break

            i_m, j_m = pair
            slot_c[c_idx] += 1
            self._merge_slots(i_m, j_m, slot_w, slot_c, rng)
            v_cur, v_i, eff_phi, q = self._variation_state(D_pow, slot_w, slot_c)
            n_moves += 1

        self.history.append((int(iteration), n_moves, v_init, v_cur))

        # Materialize (w_out, parents) — each active slot `idx` is its own original parent index
        out_w = np.empty(target_n, dtype=np.float64)
        out_p = np.empty(target_n, dtype=np.int64)
        pos = 0
        for idx in range(n):
            c = int(slot_c[idx])
            if c <= 0:
                continue
            out_w[pos:pos + c] = slot_w[idx] / c
            out_p[pos:pos + c] = idx
            pos += c
        return out_w, out_p

    @staticmethod
    def _closest_pair(D: np.ndarray, elig: np.ndarray, slot_w: np.ndarray) -> Tuple[int, int]:
        m = len(elig)
        ii, jj = np.triu_indices(m, k=1)
        ia = elig[ii]
        ib = elig[jj]
        k = int(np.argmin(D[ia, ib]))
        return int(ia[k]), int(ib[k])

    @staticmethod
    def _merge_slots(
        i: int,
        j: int,
        slot_w: np.ndarray,
        slot_c: np.ndarray,
        rng: _Stream,
    ) -> None:
        wi, wj = float(slot_w[i]), float(slot_w[j])
        wtot = wi + wj
        # Choose survivor with probability proportional to weight (exact unbiased WE merge)
        if wtot > 0.0 and rng.uniform() * wtot < wi:
            keep, drop = i, j
        else:
            keep, drop = j, i
        slot_w[keep] = wtot
        slot_w[drop] = 0.0
        slot_c[drop] = 0

    @staticmethod
    def _resize_only(w: np.ndarray, target_n: int, rng: _Stream) -> Tuple[np.ndarray, np.ndarray]:
        n = len(w)
        slot_w = w.copy()
        slot_c = np.ones(n, dtype=np.int64)
        while int(slot_c.sum()) < target_n:
            active = np.where(slot_c > 0)[0]
            slot_c[active[int(np.argmax(slot_w[active] / slot_c[active]))]] += 1
        while int(slot_c.sum()) > target_n:
            active = np.where(slot_c > 0)[0]
            if len(active) >= 2:
                order = active[np.argsort(slot_w[active])]
                REVOResampler._merge_slots(int(order[0]), int(order[1]), slot_w, slot_c, rng)
            else:
                slot_c[active[0]] -= 1
        out_w = np.empty(target_n, dtype=np.float64)
        out_p = np.empty(target_n, dtype=np.int64)
        pos = 0
        for idx in range(n):
            c = int(slot_c[idx])
            if c > 0:
                out_w[pos:pos + c] = slot_w[idx] / c
                out_p[pos:pos + c] = idx
                pos += c
        return out_w, out_p


class KMeansBinlessResampler:
    """
    Adaptive per-iteration k-means++ clustering resampler (binless WE).

    Each iteration partitions the ensemble's current progress coordinates into up to
    ``n_clusters`` dynamic Voronoi clusters using deterministic ``splitmix64`` k-means++
    seeding, then runs ezgillespz's exact ``resample(..., seed=seed, iteration=iteration)``
    inside each cluster. Requires no predefined bin boundaries.
    """

    def __init__(
        self,
        n_clusters: int = 16,
        *,
        n_lloyd_iters: int = 8,
        standardize: bool = True,
    ):
        self.n_clusters = int(n_clusters)
        self.n_lloyd_iters = int(n_lloyd_iters)
        self.standardize = bool(standardize)
        self.last_centers: Optional[np.ndarray] = None

    def __call__(
        self,
        pc: np.ndarray,
        w: np.ndarray,
        *,
        ens=None,
        seed: int = 1,
        iteration: int = 0,
        target_count: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray]:
        from .weighted_ensemble import resample

        X = np.atleast_2d(np.asarray(pc, dtype=np.float64))
        n = len(X)
        if self.standardize and n > 1:
            sd = X.std(axis=0)
            sd = np.where(sd > 1e-12, sd, 1.0)
            Xs = (X - X.mean(axis=0)) / sd
        else:
            Xs = X

        k = min(self.n_clusters, n)
        rng = _Stream(seed, iteration, tag=2)

        centers = np.empty((k, Xs.shape[1]), dtype=np.float64)
        c0 = rng.randint(n)
        centers[0] = Xs[c0]
        d2 = np.sum((Xs - centers[0]) ** 2, axis=1)
        actual_k = 1
        for ci in range(1, k):
            tot = float(d2.sum())
            if tot <= 0.0:
                break
            r = rng.uniform() * tot
            idx = int(np.searchsorted(np.cumsum(d2), r, side="right"))
            idx = min(idx, n - 1)
            centers[ci] = Xs[idx]
            actual_k += 1
            d2 = np.minimum(d2, np.sum((Xs - centers[ci]) ** 2, axis=1))
        centers = centers[:actual_k]

        labels = np.zeros(n, dtype=np.int64)
        for _ in range(self.n_lloyd_iters):
            diff = Xs[:, None, :] - centers[None, :, :]
            dists = np.einsum("ijk,ijk->ij", diff, diff)
            new_labels = np.argmin(dists, axis=1).astype(np.int64)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for ci in range(actual_k):
                mask = labels == ci
                if np.any(mask):
                    centers[ci] = Xs[mask].mean(axis=0)

        self.last_centers = centers
        return resample(labels, np.asarray(w, dtype=np.float64), int(target_count), seed=seed, iteration=iteration)
