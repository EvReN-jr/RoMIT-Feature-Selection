import numpy as np

from romit import JenksCoder, RoMIT, benjamini_hochberg, gamma_score, gamma_score_direct
from romit.core import DEFAULT_SCALES, distance_matrix, k_of_scales
from romit.selector import sequential_pvalue


def _data(seed=0, n=80, p=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int)
    return X, y


def test_score_matches_definition():
    X, y = _data()
    A = JenksCoder().fit(X).transform(X)
    nom = np.zeros(A.shape[1], bool)
    D = distance_matrix(A, nom)
    ks = k_of_scales(len(y), DEFAULT_SCALES)
    g = gamma_score(D, A[:, 0].copy(), A[:, 0].copy(), False, y.astype(np.int64), ks, int(D.max()) + 7)
    assert abs(g - gamma_score_direct(A, nom, y)) < 1e-12


def test_shuffled_score_matches_definition():
    X, y = _data(1)
    A = JenksCoder().fit(X).transform(X)
    nom = np.zeros(A.shape[1], bool)
    D = distance_matrix(A, nom)
    ks = k_of_scales(len(y), DEFAULT_SCALES)
    perm = np.random.default_rng(3).permutation(len(y))
    for f in range(A.shape[1]):
        B = A.copy()
        B[:, f] = A[perm, f]
        g = gamma_score(D, A[:, f].copy(), A[perm, f].copy(), False, y.astype(np.int64), ks,
                        int(D.max()) + 7)
        assert abs(g - gamma_score_direct(B, nom, y)) < 1e-12


def test_nominal_term():
    X, y = _data(2)
    A = JenksCoder(nominal=[4]).fit(np.c_[X[:, :4], (X[:, 4] > 0).astype(float) * 3]).transform(
        np.c_[X[:, :4], (X[:, 4] > 0).astype(float) * 3])
    nom = np.array([False] * 4 + [True])
    D = distance_matrix(A, nom)
    ks = k_of_scales(len(y), DEFAULT_SCALES)
    g = gamma_score(D, A[:, 0].copy(), A[:, 0].copy(), False, y.astype(np.int64), ks, int(D.max()) + 7)
    assert abs(g - gamma_score_direct(A, nom, y)) < 1e-12


def test_bh():
    assert list(benjamini_hochberg([0.001, 0.02, 0.5], 0.1)) == [0, 1]
    assert list(benjamini_hochberg([0.5, 0.6], 0.1)) == []


def test_sequential_pvalue():
    exc = np.zeros(999, bool)
    assert sequential_pvalue(exc, 10, 30, 999) == 1 / 1000
    exc[:12] = True
    assert sequential_pvalue(exc[:30], 10, 30, 999) == 12 / 30
    exc = np.zeros(200, bool)
    exc[[40, 60, 70, 80, 90, 100, 110, 120, 130, 199]] = True
    assert sequential_pvalue(exc, 10, 30, 999) == 10 / 200


def test_selector_finds_signal_and_not_noise():
    X, y = _data(4, n=200, p=6)
    sel = RoMIT(random_state=1).fit(X, y)
    assert 0 in sel.selected_
    rng = np.random.default_rng(9)
    sel0 = RoMIT(random_state=1).fit(rng.normal(size=(200, 6)), rng.integers(0, 2, 200))
    assert len(sel0.selected_) <= 1
