"""Basit marjinal bağımsızlık testleri + BH (hakem isteği: marjinal testin doğal rakipleri).
  univariate_p : tek değişkenli ANOVA F testi (sınıflandırma), sabit sütun -> p = 1
  hsic_p       : HSIC, Gauss çekirdeği (medyan sezgisi) x için, delta çekirdeği y için, gama yaklaşımı (Gretton vd. 2008)
  dcor_p       : yanlılığı düzeltilmiş uzaklık korelasyonu t-testi (Székely & Rizzo 2013), y one-hot
Hepsi öznitelik başına bir p-değeri döndürür; seçim mfnull._bh ile q = 0.10.
"""
import numpy as np
from scipy import stats
from sklearn.feature_selection import f_classif


def bh(p, q=0.10):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    ok = np.where(p[o] <= q * np.arange(1, m + 1) / m)[0]
    return np.sort(o[:ok.max() + 1]) if ok.size else np.array([], int)


def univariate_p(X, y):
    with np.errstate(all="ignore"):
        _, p = f_classif(np.asarray(X, float), y)
    return np.nan_to_num(p, nan=1.0)


def _gauss_gram(x):
    x = (x - x.mean()) / (x.std() + 1e-12)
    d2 = (x[:, None] - x[None, :]) ** 2
    med = np.median(d2[np.triu_indices(len(x), 1)])
    if med <= 0:
        med = np.mean(d2) if np.mean(d2) > 0 else 1.0
    return np.exp(-d2 / med)


def hsic_p(X, y):
    X = np.asarray(X, float); n, p = X.shape
    L = (y[:, None] == y[None, :]).astype(float)
    Lc = L - L.mean(0) - L.mean(1)[:, None] + L.mean()
    L0 = L.copy(); np.fill_diagonal(L0, 0); muY = L0.sum() / n / (n - 1)
    out = np.ones(p)
    for j in range(p):
        if np.ptp(X[:, j]) == 0:
            continue
        K = _gauss_gram(X[:, j])
        Kc = K - K.mean(0) - K.mean(1)[:, None] + K.mean()
        stat = (Kc * Lc).sum() / n
        V = (Kc * Lc / 6) ** 2
        var = (V.sum() - np.trace(V)) / n / (n - 1)
        var = var * 72 * (n - 4) * (n - 5) / n / (n - 1) / (n - 2) / (n - 3)
        np.fill_diagonal(K, 0); muX = K.sum() / n / (n - 1)
        mh = (1 + muX * muY - muX - muY) / n
        if var <= 0 or mh <= 0:
            continue
        al = mh ** 2 / var; bet = var * n / mh
        out[j] = stats.gamma.sf(stat, al, scale=bet)
    return out


def _ucenter(D):
    n = len(D)
    a = D.sum(1) / (n - 2); t = D.sum() / ((n - 1) * (n - 2))
    U = D - a[:, None] - a[None, :] + t
    np.fill_diagonal(U, 0)
    return U


def dcor_p(X, y):
    X = np.asarray(X, float); n, p = X.shape
    Y = np.eye(len(np.unique(y)))[np.unique(y, return_inverse=True)[1]]
    B = _ucenter(np.sqrt(((Y[:, None, :] - Y[None, :, :]) ** 2).sum(-1)))
    bb = (B * B).sum()
    M = n * (n - 3) / 2
    out = np.ones(p)
    for j in range(p):
        x = X[:, j]
        if np.ptp(x) == 0:
            continue
        A = _ucenter(np.abs(x[:, None] - x[None, :]))
        aa = (A * A).sum(); ab = (A * B).sum()
        if aa <= 0 or bb <= 0:
            continue
        R = ab / np.sqrt(aa * bb)
        R = min(R, 1 - 1e-12)
        T = np.sqrt(M - 1) * R / np.sqrt(1 - R * R)
        out[j] = stats.t.sf(T, M - 1)
    return out


TESTS = {"Univariate-BH": univariate_p, "HSIC-BH": hsic_p, "dCor-BH": dcor_p}
