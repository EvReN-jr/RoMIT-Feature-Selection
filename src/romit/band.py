"""Band algorithm for the shuffle of one column (Section 3.7, Proposition 3.3).

For feature f write d_{-f} = d - c_f, which no shuffle of f changes, and let l_s(x) be the
k_s-th smallest value of d_{-f}(x, .). After any shuffle 0 <= c_f <= omega_f, so for every scale s
  * an object z with d_{-f}(x,z) <  l_s(x) - omega_f is strictly inside the neighbourhood of x,
  * an object z with d_{-f}(x,z) >  l_s(x) + omega_f is outside it,
  * only objects with |d_{-f}(x,z) - l_s(x)| <= omega_f (the band of x at scale s) can change status
    or lie on the boundary.
The radius after the shuffle lies in [l_s(x), l_s(x) + omega_f]. Per shuffle, only the band pairs are
re-evaluated: their new distances go into a histogram of 3*omega_f + 1 bins that starts at
l_s(x) - omega_f, and a cumulative walk from the fixed inside counts gives the radius, the inside
count, the boundary count and the same-class counts at every scale.

All counts are integers and the summand is formed with the same formula as in ``core.gamma_score``,
so the value is the same up to floating-point summation order (tests: |difference| < 1e-12).
Preparation costs O(n^2 + n * maxd) per feature, a shuffle costs O(band size).
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _cterm(a, b, nominal):
    if nominal:
        return 1 if a != b else 0
    return a - b if a >= b else b - a


@njit(cache=True)
def prepare_feature(D, a, nominal, y, ks, maxd, omega):
    """First pass of the band structure of one feature.

    Returns per row and scale the fixed inside counts (all, same class), the lower end l_s - omega of
    each histogram and the band offsets (CSR over row*S + s). ``off[-1]`` is the total band size, which
    decides whether the band evaluation pays off (``fill_band`` then gives the band members).
    """
    n = D.shape[0]
    S = ks.shape[0]
    fin = np.zeros((n, S), np.int64)
    fin_same = np.zeros((n, S), np.int64)
    lo = np.zeros((n, S), np.int64)
    cnt = np.zeros(n * S + 1, np.int64)
    hist = np.zeros(maxd + 1, np.int64)
    ell = np.zeros(S, np.int64)
    # pass 1: l_s per row, fixed counts and band sizes
    for i in range(n):
        ai = a[i]
        for j in range(n):
            if j != i:
                hist[D[i, j] - _cterm(ai, a[j], nominal)] += 1
        cum = 0
        s = 0
        d = 0
        while s < S:
            cum += hist[d]
            while s < S and cum >= ks[s]:
                ell[s] = d
                s += 1
            d += 1
        for d in range(maxd + 1):
            hist[d] = 0
        for s in range(S):
            lo[i, s] = ell[s] - omega
        for j in range(n):
            if j == i:
                continue
            dm = D[i, j] - _cterm(ai, a[j], nominal)
            sm = y[j] == y[i]
            for s in range(S):
                if dm < ell[s] - omega:
                    fin[i, s] += 1
                    if sm:
                        fin_same[i, s] += 1
                elif dm <= ell[s] + omega:
                    cnt[i * S + s + 1] += 1
    off = np.cumsum(cnt)
    return fin, fin_same, lo, off


@njit(cache=True)
def fill_band(D, a, nominal, y, omega, lo, off):
    """Second pass of ``prepare_feature``: the band members (column, d_{-f}, same class)."""
    n = D.shape[0]
    S = lo.shape[1]
    nb = off[-1]
    bj = np.empty(nb, np.int32)
    bd = np.empty(nb, np.int32)
    bs = np.empty(nb, np.bool_)
    pos = off[:-1].copy()
    # pass 2: band members
    for i in range(n):
        ai = a[i]
        for j in range(n):
            if j == i:
                continue
            dm = D[i, j] - _cterm(ai, a[j], nominal)
            for s in range(S):
                e = lo[i, s] + omega
                if dm >= e - omega and dm <= e + omega:
                    k = pos[i * S + s]
                    bj[k] = j
                    bd[k] = dm
                    bs[k] = y[j] == y[i]
                    pos[i * S + s] = k + 1
    return bj, bd, bs


@njit(parallel=True, cache=True)
def gamma_band(a_new, nominal, ks, omega, fin, fin_same, lo, off, bj, bd, bs):
    """Gamma of the data in which column f carries the codes ``a_new`` (band evaluation)."""
    n = fin.shape[0]
    S = ks.shape[0]
    nbin = 3 * omega + 2
    nchunk = 32
    out = np.zeros(n)
    for c in prange(nchunk):
        h = np.zeros(nbin, np.int64)
        hs = np.zeros(nbin, np.int64)
        r0 = (n * c) // nchunk
        r1 = (n * (c + 1)) // nchunk
        for i in range(r0, r1):
            ai = a_new[i]
            tot = 0.0
            for s in range(S):
                base = lo[i, s]
                for k in range(off[i * S + s], off[i * S + s + 1]):
                    b = bd[k] + _cterm(ai, a_new[bj[k]], nominal) - base
                    h[b] += 1
                    if bs[k]:
                        hs[b] += 1
                k_s = ks[s]
                cum = fin[i, s]
                cums = fin_same[i, s]
                for b in range(nbin):
                    cb = h[b]
                    if cum + cb >= k_s:
                        w = (k_s - cum) / cb
                        tot += (1.0 + cums + w * hs[b]) / (k_s + 1.0)
                        break
                    cum += cb
                    cums += hs[b]
                for b in range(nbin):
                    h[b] = 0
                    hs[b] = 0
            out[i] = tot / S
    return out.mean()
