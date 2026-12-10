"""Fixed-size neighbourhood rough membership score Gamma (Definition 3.1, Eqs. 3-5).

The distance is d(x,z) = sum_f c_f(x,z) with c_f = |a_f(x)-a_f(z)| for a numerical
feature and 1[a_f(x) != a_f(z)] for a nominal one. At scale s, k_s = ceil(s(n-1)).
The k_s nearest objects form the neighbourhood, and ties at the boundary radius
receive the fractional weight (k_s - |I_s|)/|B_s|. gamma_s is the mean over objects of
(1 + |I_s cap [x]_D| + w_s |B_s cap [x]_D|)/(k_s+1), and Gamma averages gamma_s over S.

``gamma_score`` evaluates Gamma for the data in which column f is replaced by new
codes, starting from the integer distance matrix D of the observed data. It is exact:
counts are integers and the summands follow the definition. It is a direct O(n^2)
evaluation per shuffle; the band algorithm of Section 3.7 gives the same values faster.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

DEFAULT_SCALES = (0.02, 0.05, 0.10, 0.20, 0.30)


def k_of_scales(n, scales):
    return np.array(sorted(int(math.ceil(s * (n - 1))) for s in scales), dtype=np.int64)


@njit(cache=True)
def _cterm(a, b, nominal):
    if nominal:
        return 1 if a != b else 0
    return a - b if a >= b else b - a


@njit(parallel=True, cache=True)
def gamma_score(D, a_old, a_new, nominal, y, ks, maxd):
    """Gamma of the data whose column f (codes ``a_old`` inside ``D``) is replaced by ``a_new``.

    Pass ``a_new = a_old`` for the observed score.
    """
    n = D.shape[0]
    S = ks.shape[0]
    nchunk = 32
    out = np.zeros(n)
    for c in prange(nchunk):
        cnt = np.zeros(maxd + 1, np.int64)
        same = np.zeros(maxd + 1, np.int64)
        lo = (n * c) // nchunk
        hi = (n * (c + 1)) // nchunk
        for i in range(lo, hi):
            ai_o = a_old[i]
            ai_n = a_new[i]
            yi = y[i]
            for j in range(n):
                if j == i:
                    continue
                d = D[i, j] - _cterm(ai_o, a_old[j], nominal) + _cterm(ai_n, a_new[j], nominal)
                cnt[d] += 1
                if y[j] == yi:
                    same[d] += 1
            tot = 0.0
            cum = 0
            cums = 0
            s = 0
            d = 0
            while s < S:
                cd = cnt[d]
                while s < S and cum + cd >= ks[s]:
                    w = (ks[s] - cum) / cd
                    tot += (1.0 + cums + w * same[d]) / (ks[s] + 1.0)
                    s += 1
                cum += cd
                cums += same[d]
                d += 1
            out[i] = tot / S
            for j in range(n):
                if j == i:
                    continue
                d = D[i, j] - _cterm(ai_o, a_old[j], nominal) + _cterm(ai_n, a_new[j], nominal)
                cnt[d] = 0
                same[d] = 0
    return out.mean()


@njit(parallel=True, cache=True)
def distance_matrix(A, nominal):
    n, p = A.shape
    D = np.zeros((n, n), np.int32)
    for i in prange(n):
        for j in range(n):
            s = 0
            for f in range(p):
                s += _cterm(A[i, f], A[j, f], nominal[f])
            D[i, j] = s
    return D


def gamma_score_direct(A, nominal, y, scales=DEFAULT_SCALES):
    """Plain NumPy implementation of Definition 3.1, used by the tests."""
    A = np.asarray(A)
    y = np.asarray(y)
    n = A.shape[0]
    diff = np.abs(A[:, None, :] - A[None, :, :])
    diff[:, :, nominal] = (diff[:, :, nominal] > 0)
    D = diff.sum(2)
    vals = []
    for k in k_of_scales(n, scales):
        g = 0.0
        for i in range(n):
            d = np.delete(D[i], i)
            yy = np.delete(y, i)
            r = np.sort(d)[k - 1]
            inside = d < r
            bnd = d == r
            w = (k - inside.sum()) / bnd.sum()
            g += (1 + (inside & (yy == y[i])).sum() + w * (bnd & (yy == y[i])).sum()) / (k + 1)
        vals.append(g / n)
    return float(np.mean(vals))
