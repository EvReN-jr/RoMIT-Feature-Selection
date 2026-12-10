"""Teşhis-3: T(x) ile ince ızgara; ortalama kaba üyelik (graded); |μ| ve −μ kontrolleri. Geliştirme = sentetik."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from exp_common import Discretizer, set_threads
import casper_core as C


def run(Xd, y, g, rule):
    D = C.pairwise(Xd); dmax = int(D.max())
    grid = list(range(1, dmax)) if rule == "fine" else C.eps_grid(D)
    curve = np.array([C.GAMMAS[g](D, y, e) for e in grid])
    if g.startswith("mem"):
        # derecelendirilmiş ölçüt: en ince ölçekte trivially 1 -> tanecik birleşmeye başladıktan sonraki en yüksek değer
        ok = [i for i, e in enumerate(grid) if C.tolerance(D, e).sum(1).mean() >= 3]
        i = ok[int(np.argmax(curve[ok]))] if ok else int(np.argmax(curve))
    else:
        v = np.where(curve < 0.999)[0]; i = v[int(np.argmax(curve[v]))] if len(v) else int(np.argmax(curve))
    mu = C.gamma_pfi_mc(Xd, y, grid[i], g, 30, np.random.RandomState(42))[0]
    return mu, curve[i]

def one(p, seed):
    C.np.random.seed(0); set_threads(1)
    X, y = make_classification(600, p, n_informative=5, n_redundant=0, n_repeated=0, shuffle=False, random_state=seed)
    Xtr = pd.DataFrame(X[:420], columns=[f"f{i}" for i in range(p)]); ytr = y[:420]
    truth = np.r_[np.ones(5), np.zeros(p-5)]; Xd = Discretizer().fit(Xtr).transform(Xtr).values.astype(float)
    out = dict(p=p, seed=seed)
    for g, rule in (("op", "grid"), ("tol", "fine"), ("memT", "fine"), ("memN", "fine")):
        mu, gb = run(Xd, ytr, g, rule)
        out[f"{g}"] = roc_auc_score(truth, mu); out[f"{g}|abs"] = roc_auc_score(truth, np.abs(mu)); out[f"{g}|gb"] = gb
    return out

rows = Parallel(n_jobs=4)(delayed(one)(p, s) for p in (10, 20, 50, 100) for s in range(4))
D = pd.DataFrame(rows)
print(D.groupby("p")[[c for c in D.columns if c not in ("p", "seed")]].mean().round(3).T.to_string())
