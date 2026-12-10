"""Makale B çekirdeği için testler: tam eşitlik (kabuk vs yoğun), değişmezlikler, ölçek düzeltmesi, kural davranışı."""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mfnull  # noqa: E402


def _data(n=150, p=12, seed=0, classes=2, kmax=6):
    rng = np.random.RandomState(seed)
    X = rng.randint(1, kmax + 1, size=(n, p)).astype(float)
    y = ((X[:, 0] + X[:, 1] + rng.normal(0, 1.5, n)) > kmax + 1).astype(int)
    if classes > 2:
        y = np.digitize(X[:, 0] + rng.normal(0, 1, n), np.quantile(X[:, 0], np.linspace(0, 1, classes + 1)[1:-1]))
    return X, y


@pytest.mark.parametrize("seed,classes,nominal", [(0, 2, False), (1, 3, False), (2, 2, True), (3, 4, True)])
def test_shell_equals_dense(seed, classes, nominal):
    X, y = _data(seed=seed, classes=classes)
    nom = None
    if nominal:
        nom = np.zeros(X.shape[1], bool); nom[[2, 5]] = True
    E = mfnull._Engine(X, nom)
    m1, s1 = E.scores(y, range(X.shape[1]), 10, np.random.RandomState(5))
    m2, s2 = E.scores_dense(y, range(X.shape[1]), 10, np.random.RandomState(5))
    assert np.array_equal(m1, m2) and np.array_equal(s1, s2)


def test_shell_dense_fallback_path():
    X, y = _data(p=3, seed=4)   # küçük p: kabuk büyük → yoğun yola düşer, yine aynı olmalı
    E = mfnull._Engine(X)
    a = E.scores(y, range(3), 8, np.random.RandomState(1), shell_max=0.0)
    b = E.scores_dense(y, range(3), 8, np.random.RandomState(1))
    assert np.array_equal(a[0], b[0])


def test_constant_feature_zero():
    X, y = _data(seed=6)
    X[:, 4] = 3.0
    E = mfnull._Engine(X)
    mu, se = E.scores(y, [4], 15, np.random.RandomState(0))
    assert mu[0] == 0.0 and se[0] == 0.0


def test_label_relabel_invariance():
    X, y = _data(seed=7, classes=3)
    E = mfnull._Engine(X)
    a = E.scores(y, range(X.shape[1]), 6, np.random.RandomState(2))[0]
    b = E.scores(np.array([10, 20, 30])[y], range(X.shape[1]), 6, np.random.RandomState(2))[0]
    assert np.array_equal(a, b)


@pytest.mark.parametrize("kind", ["shift", "reflect"])
def test_isometric_recoding_invariance(kind):
    X, y = _data(seed=8)
    X2 = X.copy()
    X2[:, 3] = X[:, 3] + 5 if kind == "shift" else 7 - X[:, 3]
    a = mfnull._Engine(X).scores(y, range(X.shape[1]), 6, np.random.RandomState(3))[0]
    b = mfnull._Engine(X2).scores(y, range(X.shape[1]), 6, np.random.RandomState(3))[0]
    assert np.allclose(a, b, atol=0)


def test_scales_strictly_increasing_integer_distances():
    X, y = _data(p=2, kmax=3, seed=9)   # çok az farklı mesafe: eski kod ölçek düşürüyordu
    D = mfnull.pairwise(X, "l1")
    s = mfnull.filtration_scales(D)
    assert all(b > a for a, b in zip(s, s[1:]))
    assert len(s) == len(set(s))


def test_bounded_drop():
    X, y = _data(seed=10)
    E = mfnull._Engine(X)
    mu, _ = E.scores(y, range(X.shape[1]), 10, np.random.RandomState(0))
    assert np.all(np.abs(mu) <= 1)


@pytest.mark.parametrize("rule", ["R0", "R0f", "R0k", "R1", "R2", "R5", "R6", "R7"])
def test_rules_run_and_no_fallback(rule):
    rng = np.random.RandomState(11)
    X = rng.randint(1, 5, size=(120, 8)).astype(float); y = rng.randint(0, 2, 120)
    m = mfnull.MuFNull(rule=rule, n_rep=10, B=4, null_features=4).fit(X, y)
    assert m.support_idx_.dtype.kind == "i"
    if m.support_idx_.size == 0:
        assert m.no_signal_


def test_r7_pvalues_calibrated_under_null():
    """H0 altında (y ⟂ X) ardışık marjinal permütasyon p-değerleri süper-tekdüze olmalı."""
    pv = []
    for seed in range(5):
        rng = np.random.RandomState(100 + seed)
        X = rng.randint(1, 6, size=(100, 40)).astype(float); y = rng.randint(0, 2, 100)
        E = mfnull._Engine(X)
        mu, se, drops = E.scores(y, range(40), 30, np.random.RandomState(seed), keep=True)
        p, _ = E.seq_test(y, range(40), drops, np.random.RandomState(50 + seed))
        pv.extend(p)
    pv = np.array(pv)
    assert (pv <= 0.10).mean() <= 0.16 and (pv <= 0.05).mean() <= 0.10


def test_r7_detects_strong_signal():
    rng = np.random.RandomState(3)
    X = rng.randint(1, 6, size=(200, 10)).astype(float); y = (X[:, 0] >= 4).astype(int)
    m = mfnull.MuFNull(rule="R7").fit(X, y)
    assert 0 in m.support_idx_ and m.pvalues_[0] < 0.01
