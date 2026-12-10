"""Makale B için ek rakipler (ön kayıt §5): model-X Gauss knockoff ve stability selection.
Paket bağımlılığı yok; scikit-learn üzerine standart tanımlar.
  knockoff_select : ikinci dereceden (eşit korelasyonlu) Gauss knockoff, Ledoit–Wolf kovaryansı,
                    W_j = |β_j| − |β̃_j| (L1-lojistik, CV ile C), knockoff+ eşiği (Barber & Candès 2015; Candès vd. 2018)
  stability_select: Meinshausen & Bühlmann (2010), yarım alt örnekler, L1-lojistik yol, π_thr = 0.6
Her ikisi de çok sınıflıyı destekler (multinomial L1); regresyonda LassoCV kullanılır.
"""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression, LassoCV, Lasso
from sklearn.preprocessing import StandardScaler


def _gauss_knockoffs(X, rng):
    """Eşit korelasyonlu ikinci dereceden Gauss knockoff'ları."""
    mu = X.mean(0)
    S = LedoitWolf().fit(X).covariance_
    sd = np.sqrt(np.diag(S)); C = S / np.outer(sd, sd)          # korelasyon matrisi
    lam_min = max(np.linalg.eigvalsh(C).min(), 1e-6)
    s = min(1.0, 2 * lam_min) * 0.999
    Cinv = np.linalg.inv(C)
    Z = (X - mu) / sd
    cond_mean = Z - s * Z @ Cinv                                   # Z − s·Z·C⁻¹
    cond_cov = 2 * s * np.eye(len(C)) - s * s * Cinv
    L = np.linalg.cholesky(cond_cov + 1e-9 * np.eye(len(C)))
    Zk = cond_mean + rng.standard_normal(Z.shape) @ L.T
    return Zk * sd + mu


def _knockoff_threshold(W, q, offset=0):
    """offset=1: knockoff+ (FDR denetimi; en az 1/q pozitif W gerektirir). offset=0: knockoff (değiştirilmiş FDR)."""
    ts = np.sort(np.abs(W[W != 0]))
    for t in ts:
        if (offset + (W <= -t).sum()) / max(1, (W >= t).sum()) <= q:
            return t
    return np.inf


def knockoff_select(X, y, q=0.10, seed=0, task="clf", offset=0):
    rng = np.random.RandomState(seed)
    X = StandardScaler().fit_transform(np.asarray(X, float))
    Xk = _gauss_knockoffs(X, rng)
    XX = np.hstack([X, Xk]); p = X.shape[1]
    if task == "clf":
        m = LogisticRegressionCV(Cs=10, penalty="l1", solver="saga", cv=5, max_iter=3000, random_state=seed, n_jobs=1).fit(XX, y)
        B = np.abs(m.coef_).max(0)
    else:
        B = np.abs(LassoCV(cv=5, random_state=seed, n_jobs=1).fit(XX, y).coef_)
    W = B[:p] - B[p:]
    t = _knockoff_threshold(W, q, offset)
    sel = np.where(W >= t)[0]
    return np.sort(sel), W


def stability_select(X, y, pi_thr=0.6, n_sub=50, seed=0, task="clf", n_lambda=12, ev=1.0):
    """Meinshausen & Bühlmann: yol yalnız ortalama seçim sayısı q ≤ sqrt(ev·(2π−1)·p) olan düzenleme
    değerleriyle sınırlanır ⇒ E[V] ≤ q²/((2π−1)p) ≤ ev."""
    rng = np.random.RandomState(seed)
    X = StandardScaler().fit_transform(np.asarray(X, float)); n, p = X.shape
    qmax = np.sqrt(ev * (2 * pi_thr - 1) * p)
    if task == "clf":
        grid = np.logspace(-3, 0.5, n_lambda)
    else:
        grid = LassoCV(cv=3, n_alphas=n_lambda, random_state=seed).fit(X, y).alphas_
    freq = np.zeros((n_lambda, p)); cnt = np.zeros(n_lambda)
    for b in range(n_sub):
        idx = rng.choice(n, n // 2, replace=False)
        for k in range(n_lambda):
            if task == "clf":
                m = LogisticRegression(C=grid[k], penalty="l1", solver="saga", max_iter=2000, random_state=seed).fit(X[idx], y[idx])
                nz = np.abs(m.coef_).max(0) > 1e-8
            else:
                nz = np.abs(Lasso(alpha=grid[k], max_iter=5000).fit(X[idx], y[idx]).coef_) > 1e-8
            freq[k] += nz; cnt[k] += nz.sum()
    ok = (cnt / n_sub) <= qmax
    if not ok.any():
        return np.array([], int), np.zeros(p)
    prob = (freq[ok] / n_sub).max(0)
    return np.sort(np.where(prob >= pi_thr)[0]), prob
