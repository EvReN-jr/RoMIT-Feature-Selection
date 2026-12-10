"""B5 komşulukları: kaba kuvvet tanımla karşılaştırma ve temel özellikler."""
import os, sys, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mfnull


def brute_knn(D, y, q):
    n = len(y); k = max(1, math.ceil(q * (n - 1))); tot = 0.0
    for x in range(n):
        d = [(D[x, z], z) for z in range(n) if z != x]; r = sorted(v for v, _ in d)[k - 1]
        inside = [z for v, z in d if v < r]; at = [z for v, z in d if v == r]; w = (k - len(inside)) / len(at)
        tot += (1 + sum(y[z] == y[x] for z in inside) + w * sum(y[z] == y[x] for z in at)) / (k + 1)
    return tot / n


def brute_adapt(D, y, q):
    n = len(y); up = sorted(D[i, j] for i in range(n) for j in range(i + 1, n)); T = q * len(up)
    vals = sorted(set(up)); cum = 0
    for v in vals:
        c = up.count(v)
        if cum + c >= T - 1e-9: e, w = v, (T - cum) / c; break
        cum += c
    tot = 0.0
    for x in range(n):
        ins = [z for z in range(n) if z != x and D[x, z] < e]; at = [z for z in range(n) if z != x and D[x, z] == e]
        tot += (1 + sum(y[z] == y[x] for z in ins) + w * sum(y[z] == y[x] for z in at)) / (1 + len(ins) + w * len(at))
    return tot / n


def _data(seed=0, n=40, p=5):
    r = np.random.RandomState(seed); X = r.randint(1, 4, (n, p)).astype(float); y = r.randint(0, 3, n)
    D = np.abs(X[:, None, :] - X[None, :, :]).sum(2); return X, y, D


def test_knn_matches_brute():
    for s in range(3):
        X, y, D = _data(s); same = y[:, None] == y[None, :]
        g = mfnull.gamma_knn(D, same)
        for j, q in enumerate(mfnull.QUANTILES):
            assert abs(g[j] - brute_knn(D, y, q)) < 1e-10


def test_adapt_matches_brute():
    for s in range(3):
        X, y, D = _data(s); same = y[:, None] == y[None, :]
        g = mfnull.gamma_adapt(D, same)
        for j, q in enumerate(mfnull.QUANTILES):
            assert abs(g[j] - brute_adapt(D, y, q)) < 1e-10


def test_identity_drop_zero_and_range():
    X, y, D = _data(5, n=60, p=6); same = y[:, None] == y[None, :]
    for nb in ("N1", "N2"):
        E = mfnull._EngineB5(X, None, nb); b = E.base(same)
        assert np.all((b > 0) & (b <= 1))
        for i in range(X.shape[1]):
            assert abs(E.drop(i, X[:, i].copy(), same, b)) < 1e-12


def test_mufnull_runs():
    X, y, D = _data(7, n=80, p=6)
    for nb in ("N1", "N2"):
        m = mfnull.MuFNull(rule="R7", neigh=nb, rmax7=60).fit(X, y)
        assert m.pvalues_.shape == (6,) and np.all((m.pvalues_ > 0) & (m.pvalues_ <= 1))


def test_n2_fast_equals_dense():
    r = np.random.RandomState(3)
    for n, p in ((80, 6), (150, 12)):
        X = r.randint(1, 5, (n, p)).astype(float); y = r.randint(0, 3, n); same = y[:, None] == y[None, :]
        Ef = mfnull._EngineN2Fast(X); Ed = mfnull._EngineB5(X, None, "N2")
        bf, bd = Ef.base(same), Ed.base(same); assert np.allclose(bf, bd, atol=1e-12)
        for i in range(p):
            f = Ef.feature_eval(i, same, bf)
            for _ in range(5):
                xp = r.permutation(X[:, i])
                assert abs(f(xp) - Ed.drop(i, xp, same, bd)) < 1e-12


def test_n1_fast_equals_dense():
    r = np.random.RandomState(5)
    for n, p, nom in ((80, 6, None), (150, 12, None), (120, 8, np.array([1, 0, 0, 1, 0, 0, 0, 0], bool)), (300, 40, None)):
        X = r.randint(1, 6, (n, p)).astype(float); y = r.randint(0, 3, n); same = y[:, None] == y[None, :]
        Ef = mfnull._EngineN1Fast(X, nom); Ed = mfnull._EngineB5(X, nom, "N1")
        bf, bd = Ef.base(same), Ed.base(same); assert np.allclose(bf, bd, atol=1e-12, rtol=0)
        for i in range(p):
            f = Ef.feature_eval(i, same, bf)
            for _ in range(4):
                xp = r.permutation(X[:, i])
                assert abs(f(xp) - Ed.drop(i, xp, same, bd)) < 1e-12


def test_n1_fast_noninteger_falls_back():
    r = np.random.RandomState(2); X = r.rand(60, 4); y = r.randint(0, 2, 60); same = y[:, None] == y[None, :]
    Ef = mfnull._EngineN1Fast(X); Ed = mfnull._EngineB5(X, None, "N1"); b = Ed.base(same)
    assert not Ef.integer and np.allclose(Ef.base(same), b)
    xp = r.permutation(X[:, 1]); assert abs(Ef.feature_eval(1, same, b)(xp) - Ed.drop(1, xp, same, b)) < 1e-12


def test_mufnull_n1_fast_equals_dense_pvalues():
    r = np.random.RandomState(11); X = r.randint(1, 5, (90, 7)).astype(float); y = (X[:, 0] + r.rand(90) > 3).astype(int)
    a = mfnull.MuFNull(rule="R7", neigh="N1", rmax7=99).fit(X, y)
    orig = mfnull._EngineN1Fast.__init__
    try:
        def slow(self, X, nominal=None):
            orig(self, X, nominal); self.integer = False
        mfnull._EngineN1Fast.__init__ = slow
        b = mfnull.MuFNull(rule="R7", neigh="N1", rmax7=99).fit(X, y)
    finally:
        mfnull._EngineN1Fast.__init__ = orig
    assert np.array_equal(a.pvalues_, b.pvalues_) and np.allclose(a.mu_, b.mu_, atol=1e-12)
