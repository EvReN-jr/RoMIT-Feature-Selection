"""Jenks-type coding of numerical features (Section 3.1 of the paper).

Each numerical column is coded into k ordered classes by one-dimensional k-means
(the Jenks natural-breaks objective), with the smallest k <= 7 whose goodness of
variance fit GVF = 1 - SDCM/SDAM reaches 0.80. Columns with at most two distinct
values, and columns declared nominal, keep their categories.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


def _gvf(x, labels, centers):
    sdam = ((x - x.mean()) ** 2).sum()
    if sdam == 0:
        return 1.0
    sdcm = sum(((x[labels == i] - c) ** 2).sum() for i, c in enumerate(centers))
    return (sdam - sdcm) / sdam


class JenksCoder:
    """Fit on training data only; ``transform`` maps values to the nearest class centre."""

    def __init__(self, target_gvf=0.80, max_bins=7, random_state=42, nominal=None):
        self.target_gvf = target_gvf
        self.max_bins = max_bins
        self.random_state = random_state
        self.nominal = set(nominal or [])

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mode_, self.centers_, self.cats_, self.k_ = [], [], [], []
        for j in range(X.shape[1]):
            x = X[:, j]
            u = np.unique(x)
            if j in self.nominal or len(u) <= 2:
                self.mode_.append("nominal" if j in self.nominal else "binary")
                self.cats_.append(u)
                self.centers_.append(None)
                self.k_.append(len(u))
                continue
            best, kbest = u[:1], 1
            for k in range(2, min(self.max_bins + 1, len(u))):
                km = KMeans(n_clusters=k, random_state=self.random_state, n_init=5)
                lab = km.fit_predict(x.reshape(-1, 1))
                c = km.cluster_centers_.ravel()
                best, kbest = c, k
                if _gvf(x, lab, c) >= self.target_gvf:
                    break
            self.mode_.append("numerical")
            self.centers_.append(np.sort(best))
            self.cats_.append(None)
            self.k_.append(kbest)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        A = np.zeros(X.shape, dtype=np.int32)
        for j, mode in enumerate(self.mode_):
            if mode == "numerical":
                c = self.centers_[j]
                A[:, j] = np.abs(X[:, j][:, None] - c[None, :]).argmin(1)
            else:
                cats = self.cats_[j]
                A[:, j] = np.searchsorted(cats, X[:, j]).clip(0, len(cats) - 1)
        return A

    def omega(self):
        """Largest value of the distance term: k_f - 1 (numerical), 1 (binary or nominal)."""
        return np.array([k - 1 if m == "numerical" else 1 for m, k in zip(self.mode_, self.k_)],
                        dtype=np.int32)

    def is_nominal(self):
        return np.array([m == "nominal" for m in self.mode_], dtype=np.bool_)
