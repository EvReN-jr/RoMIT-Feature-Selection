"""Teşhis: sentetik veride CASPER-t sıralama AUC'sini düşüren bileşen hangisi? (geliştirme seti; gerçek veriye bakılmaz)"""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from exp_common import Discretizer, set_threads
from casper_core import CasperSelector, pairwise, select_eps, gamma_op, gamma_tol, eps_grid

V = {"REF": ("jenks_km", dict()),
     "eps=coarsest": ("jenks_km", dict(eps_rule="coarsest")),
     "nbhd=ball": ("jenks_km", dict(gamma="tol")),
     "nbhd=ball+coarsest": ("jenks_km", dict(gamma="tol", eps_rule="coarsest")),
     "disc=none": ("none", dict()),
     "disc=none+ball": ("none", dict(gamma="tol")),
     "disc=ew": ("ew", dict()),
     "metric=Linf+ball": ("jenks_km", dict(gamma="tol", metric="linf"))}

def one(p, seed):
    set_threads(1)
    X, y = make_classification(600, p, n_informative=5, n_redundant=0, n_repeated=0, shuffle=False, random_state=seed)
    Xtr = pd.DataFrame(X[:420], columns=[f"f{i}" for i in range(p)]); ytr = y[:420]
    truth = np.r_[np.ones(5), np.zeros(p-5)]
    out = dict(p=p, seed=seed); discs = {}
    for name, (dm, kw) in V.items():
        if dm not in discs: discs[dm] = Discretizer(dm).fit(Xtr).transform(Xtr).values.astype(float)
        cs = CasperSelector(**kw).fit(discs[dm], ytr)
        out[name] = roc_auc_score(truth, cs.mu_); out[name+"_gb"] = cs.gamma_base_
    return out

rows = Parallel(n_jobs=4)(delayed(one)(p, s) for p in (10, 20, 50) for s in range(4))
D = pd.DataFrame(rows)
print(D.groupby("p")[[k for k in V]].mean().round(3).T.to_string())
print(D.groupby("p")[[k+"_gb" for k in V]].mean().round(3).T.to_string())
