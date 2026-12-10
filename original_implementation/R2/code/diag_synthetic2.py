"""Teşhis-2: ε seçimi (hedef γ) ve çok-ölçekli Gamma-PFI. Geliştirme seti = sentetik veri (gerçek veriye bakılmaz)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from exp_common import Discretizer, set_threads
from casper_core import pairwise, eps_grid, gamma_pfi_mc, GAMMAS

def scores(Xd, y, gname, mode):
    D = pairwise(Xd); grid = eps_grid(D); g = GAMMAS[gname]
    curve = np.array([g(D, y, e) for e in grid])
    if mode.startswith("target"):
        tau = float(mode[6:]); eps_list = [grid[int(np.argmin(np.abs(curve - tau)))]]
    elif mode == "multiscale":
        eps_list = [e for e, c in zip(grid, curve) if 0.05 < c < 0.95] or [grid[int(np.argmin(np.abs(curve-0.5)))]]
    mus = [gamma_pfi_mc(Xd, y, e, gname, 30, np.random.RandomState(42))[0] for e in eps_list]
    return np.mean(mus, axis=0), len(eps_list)

MODES = ["target0.5", "target0.7", "target0.9", "multiscale"]
def one(p, seed):
    set_threads(1)
    X, y = make_classification(600, p, n_informative=5, n_redundant=0, n_repeated=0, shuffle=False, random_state=seed)
    Xtr = pd.DataFrame(X[:420], columns=[f"f{i}" for i in range(p)]); ytr = y[:420]
    truth = np.r_[np.ones(5), np.zeros(p-5)]; Xd = Discretizer().fit(Xtr).transform(Xtr).values.astype(float)
    out = dict(p=p, seed=seed)
    for gname in ("op", "tol"):
        for m in MODES:
            mu, k = scores(Xd, ytr, gname, m); out[f"{gname}|{m}"] = roc_auc_score(truth, mu); out[f"{gname}|{m}|nscales"] = k
    return out

rows = Parallel(n_jobs=4)(delayed(one)(p, s) for p in (10, 20, 50) for s in range(4))
D = pd.DataFrame(rows)
cols = [c for c in D.columns if c.count("|") == 1]
print(D.groupby("p")[cols].mean().round(3).T.to_string())
print(D.groupby("p")[[c for c in D.columns if c.endswith("nscales")]].mean().round(1).T.to_string())
