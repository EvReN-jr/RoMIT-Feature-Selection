"""The band evaluation (Section 3.7) gives the same score as the direct evaluation, and the selector
returns the same result with both engines."""
import numpy as np

from romit import RoMIT
from romit.band import fill_band, gamma_band, prepare_feature
from romit.core import distance_matrix, gamma_score, k_of_scales


def _data(seed, n=200, p=6, nominal_col=None):
    rng = np.random.default_rng(seed)
    A = rng.integers(0, 5, size=(n, p)).astype(np.int32)
    nom = np.zeros(p, dtype=np.bool_)
    if nominal_col is not None:
        A[:, nominal_col] = rng.integers(0, 3, size=n)
        nom[nominal_col] = True
    y = ((A[:, 0] + A[:, 1] + rng.integers(0, 3, size=n)) > 5).astype(np.int64)
    return A, nom, y


def test_band_equals_direct():
    for seed in range(4):
        A, nom, y = _data(seed, nominal_col=2)
        omega = np.where(nom, 1, A.max(0)).astype(np.int64)
        maxd = int(omega.sum()) + 1
        D = distance_matrix(A, nom)
        ks = k_of_scales(len(y), (0.02, 0.05, 0.10, 0.20, 0.30))
        rng = np.random.default_rng(seed)
        for f in range(A.shape[1]):
            a = A[:, f].copy()
            p1 = prepare_feature(D, a, nom[f], y, ks, maxd, int(omega[f]))
            prep = p1 + fill_band(D, a, nom[f], y, int(omega[f]), p1[2], p1[3])
            for _ in range(5):
                an = a[rng.permutation(len(a))].copy()
                g1 = gamma_score(D, a, an, nom[f], y, ks, maxd)
                g2 = gamma_band(an, nom[f], ks, int(omega[f]), *prep)
                assert abs(g1 - g2) < 1e-12


def test_engines_same_selection():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 8))
    y = (X[:, 0] + X[:, 1] * X[:, 2] + 0.5 * rng.normal(size=300) > 0).astype(int)
    a = RoMIT(random_state=3, engine="band").fit(X, y)
    b = RoMIT(random_state=3, engine="direct").fit(X, y)
    assert list(a.selected_) == list(b.selected_)
    assert list(a.n_perm_) == list(b.n_perm_)
    assert np.allclose(a.mu_, b.mu_, atol=1e-12)
