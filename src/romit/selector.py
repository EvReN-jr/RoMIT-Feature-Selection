"""RoMIT selector (Algorithm 1 of the paper).

For every feature f the marginal null H_{0,f}: X_f independent of (X_{-f}, y) is tested
against the permutation distribution of the drop Gamma(X) - Gamma(X^{f<-pi}).
Permutations are drawn sequentially (Besag-Clifford) until h exceedances or R_max draws,
the first N draws give the ranking statistic mu_f, and the Benjamini-Hochberg step at
level q turns the p-values into a subset. An empty subset means "no detectable signal".

Optional variant (``grouped=True``, an analysis outside the paper's protocol): a feature f
whose most correlated neighbour g (|Spearman rho| >= tau on the codes) has a larger mean
drop is shuffled only within the strata of g's codes, which approximates the conditional
null X_f independent of y given X_g and reduces the selection of correlated proxies.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from .coding import JenksCoder
from .band import fill_band, gamma_band, prepare_feature
from .core import DEFAULT_SCALES, distance_matrix, gamma_score, k_of_scales

EPS = 1e-12
# band evaluation is used when the band holds at most this share of the ordered pairs (summed over the
# scales); above it the direct evaluation is faster (measured on the real datasets of the paper)
BAND_MAX_SHARE = 1.0


def benjamini_hochberg(p, q):
    p = np.asarray(p, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=int)
    order = np.argsort(p, kind="mergesort")
    ok = p[order] <= q * np.arange(1, m + 1) / m
    if not ok.any():
        return np.array([], dtype=int)
    j = np.max(np.nonzero(ok)[0])
    return np.sort(order[: j + 1])


def benjamini_yekutieli(p, q):
    m = len(p)
    return benjamini_hochberg(p, q / np.sum(1.0 / np.arange(1, m + 1)))


def sequential_pvalue(exc, h, N, r_max):
    """Sequential Monte Carlo p-value from the exceedance indicators of the drawn permutations.

    Follows the implementation described in Remark 3.2: the first N draws form a batch;
    if they hold h or more exceedances the value is (#exceedances)/N, otherwise the
    Besag-Clifford value h/L, or (1 + #exceedances)/(1 + R_max) if R_max draws pass.
    Any h no larger than the one used while drawing gives the exact value for that h.
    """
    exc = np.asarray(exc, dtype=bool)
    e_batch = int(exc[:N].sum())
    if e_batch >= h:
        return e_batch / N
    cum = np.cumsum(exc)
    hit = np.nonzero(cum >= h)[0]
    if len(hit):
        return h / (hit[0] + 1)
    return (1 + int(cum[-1])) / (1 + r_max)


def stratified_subsample(y, max_n, random_state=42):
    """Class-proportional subsample, as in the original pipeline."""
    n = len(y)
    if n <= max_n:
        return np.arange(n)
    rng = np.random.RandomState(random_state)
    frac = max_n / n
    parts = []
    for c in np.unique(y):
        idx = np.nonzero(y == c)[0]
        take = min(len(idx), max(1, int(round(len(idx) * frac))))
        parts.append(rng.choice(idx, size=take, replace=False))
    return np.sort(np.concatenate(parts))


class RoMIT:
    def __init__(self, scales=DEFAULT_SCALES, N=30, h=10, r_max=999, q=0.10, m=3000,
                 correction="bh", grouped=False, tau=0.5, random_state=0, coder_state=42, engine="band",
                 target_gvf=0.80, max_bins=7):
        self.scales = tuple(scales)
        self.N, self.h, self.r_max, self.q, self.m = N, h, r_max, q, m
        self.correction = correction
        self.grouped, self.tau = grouped, tau
        self.random_state, self.coder_state = random_state, coder_state
        self.target_gvf, self.max_bins = target_gvf, max_bins
        if engine not in ("band", "direct"):
            raise ValueError("engine must be 'band' or 'direct'")
        self.engine = engine   # 'band': Section 3.7 (default); 'direct': O(n^2) per shuffle, same values
        self._prep_f, self._prep = -1, None

    # ------------------------------------------------------------------ helpers
    def _perm(self, rng, f, strata):
        n = len(self.y_)
        if strata is None:
            return rng.permutation(n)
        perm = np.arange(n)
        for idx in strata:
            perm[idx] = idx[rng.permutation(len(idx))]
        return perm

    def _drop(self, f, perm):
        a = self.A_[:, f]
        if self.engine == "direct":
            g = gamma_score(self.D_, a, a[perm].copy(), self.nominal_[f], self.y_, self.ks_, self.maxd_)
            return self.G0_ - g
        if self._prep_f != f:   # band structure of the current feature, built once per feature
            om = int(self.omega_[f])
            fin, fin_same, lo, off = prepare_feature(self.D_, a, self.nominal_[f], self.y_, self.ks_,
                                                     self.maxd_, om)
            n = len(self.y_)
            if off[-1] > BAND_MAX_SHARE * n * (n - 1):
                self._prep = None   # the band covers most pairs: the direct evaluation is cheaper
            else:
                bj, bd, bs = fill_band(self.D_, a, self.nominal_[f], self.y_, om, lo, off)
                self._prep = (fin, fin_same, lo, off, bj, bd, bs)
            self._prep_f = f
        if self._prep is None:
            g = gamma_score(self.D_, a, a[perm].copy(), self.nominal_[f], self.y_, self.ks_, self.maxd_)
        else:
            g = gamma_band(a[perm].copy(), self.nominal_[f], self.ks_, int(self.omega_[f]), *self._prep)
        return self.G0_ - g

    def _test(self, f, rng, strata=None, first=None):
        """Draw permutations until the stopping rule; returns drops and exceedance flags."""
        drops = [] if first is None else list(first)
        while len(drops) < self.N:
            drops.append(self._drop(f, self._perm(rng, f, strata)))
        exc = [d <= EPS for d in drops]
        if sum(exc) < self.h:
            while len(drops) < self.r_max and sum(exc) < self.h:
                d = self._drop(f, self._perm(rng, f, strata))
                drops.append(d)
                exc.append(d <= EPS)
        return np.array(drops), np.array(exc)

    # ------------------------------------------------------------------ main
    def fit(self, X, y, nominal=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        coder = JenksCoder(target_gvf=self.target_gvf, max_bins=self.max_bins,
                           random_state=self.coder_state, nominal=nominal).fit(X)
        self.k_ = np.asarray(coder.k_)
        sub = stratified_subsample(y, self.m, self.coder_state)
        self.sub_ = sub
        self.A_ = np.ascontiguousarray(coder.transform(X[sub]))
        self.y_ = np.ascontiguousarray(np.unique(y[sub], return_inverse=True)[1].astype(np.int64))
        self.nominal_ = coder.is_nominal()
        omega = coder.omega()
        self.omega_ = np.asarray(omega, dtype=np.int64)
        self.maxd_ = int(omega.sum()) + 1
        self.D_ = distance_matrix(self.A_, self.nominal_)
        self._prep_f, self._prep = -1, None
        n, p = self.A_.shape
        self.ks_ = k_of_scales(n, self.scales)
        self.G0_ = gamma_score(self.D_, self.A_[:, 0], self.A_[:, 0], self.nominal_[0], self.y_,
                               self.ks_, self.maxd_)
        rngs = [np.random.default_rng([self.random_state, f]) for f in range(p)]
        self.mu_ = np.zeros(p)
        self.n_perm_ = np.zeros(p, dtype=int)
        self.exc_ = [None] * p
        self.conditioned_on_ = -np.ones(p, dtype=int)
        if not self.grouped:
            for f in range(p):
                drops, exc = self._test(f, rngs[f])
                self.mu_[f] = drops[: self.N].mean()
                self.exc_[f], self.n_perm_[f] = exc, len(exc)
        else:
            first = []
            for f in range(p):
                first.append([self._drop(f, self._perm(rngs[f], f, None)) for _ in range(self.N)])
                self.mu_[f] = np.mean(first[f])
            rho = np.abs(spearmanr(self.A_).correlation) if p > 2 else np.abs(
                np.corrcoef(self.A_.T))
            rho = np.nan_to_num(np.atleast_2d(rho))
            np.fill_diagonal(rho, 0)
            for f in range(p):
                g = int(np.argmax(rho[f])) if p > 1 else -1
                strata = None
                if g >= 0 and rho[f, g] >= self.tau and self.mu_[g] > self.mu_[f]:
                    codes = self.A_[:, g]
                    strata = [np.nonzero(codes == v)[0] for v in np.unique(codes)]
                    self.conditioned_on_[f] = g
                    drops, exc = self._test(f, np.random.default_rng([self.random_state, f, 1]), strata)
                else:
                    drops, exc = self._test(f, rngs[f], None, first=first[f])
                self.exc_[f], self.n_perm_[f] = exc, len(exc)
        self._prep_f, self._prep = -1, None   # free the band structure of the last feature
        self.select()
        return self

    def pvalues(self, h=None):
        h = self.h if h is None else h
        if h > self.h:
            raise ValueError("h larger than the value used while drawing")
        return np.array([sequential_pvalue(e, h, self.N, self.r_max) for e in self.exc_])

    def select(self, q=None, h=None, correction=None):
        q = self.q if q is None else q
        correction = self.correction if correction is None else correction
        self.pvalues_ = self.pvalues(h)
        rule = benjamini_hochberg if correction == "bh" else benjamini_yekutieli
        self.selected_ = rule(self.pvalues_, q)
        self.ranking_ = np.argsort(-self.mu_, kind="mergesort")
        return self.selected_
