"""Null kuralı seçenekleri — sentetik (geliştirme) kıyas. 4 aile × p (sonar-benzeri p=60 sabit) × 5 tohum."""
import time, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.datasets import make_classification
from exp_common import Discretizer, set_threads, save_rows
from casper_core import CasperVariant
from run_variants_synth import make

def make4(family, p, seed):
    if family == "sonarlike":
        X, y = make_classification(200, 60, n_informative=15, n_redundant=0, n_repeated=0, shuffle=False, class_sep=0.8, random_state=seed)
        truth = np.r_[np.ones(15), np.zeros(45)]
    else:
        X, y, truth = make(family, p, seed)
    perm = np.random.RandomState(1000 + seed).permutation(len(y))
    return X[perm], y[perm], truth

RULES = {"null(eski,30-alt-küme)": dict(rule="null"),
         "null2 %95": dict(rule="null2", n_null=10, null_features=10, n_rep_null=5),
         "null2 BH q=0.10": dict(rule="null2", n_null=10, null_features=10, n_rep_null=5, fdr=0.10),
         "null2 BH q=0.20": dict(rule="null2", n_null=10, null_features=10, n_rep_null=5, fdr=0.20)}

def one(family, p, seed):
    set_threads(1)
    X, y, truth = make4(family, p, seed)
    n = len(y); tr = np.arange(int(0.7 * n))
    Xtr = pd.DataFrame(X[tr]); ytr = y[tr]
    Xd = Discretizer().fit(Xtr).transform(Xtr).values.astype(float)
    t_true = set(np.where(truth == 1)[0]); rows = []
    for name, kw in RULES.items():
        t0 = time.time(); v = CasperVariant("CASPER-muF", **kw).fit(Xd, ytr); sec = time.time() - t0
        s = set(map(int, v.support_idx_)); tp = len(s & t_true)
        prec, rec = tp / max(1, len(s)), tp / len(t_true)
        rows.append(dict(family=family, p=X.shape[1], seed=seed, rule=name, K=len(s), precision=prec, recall=rec,
                         F1=0 if tp == 0 else 2 * prec * rec / (prec + rec), seconds=sec))
    print(family, p, seed, flush=True)
    return rows

tasks = [(f, p, s) for f in ("linear", "xor", "redundant") for p in (10, 50, 100) for s in range(4)] + [("sonarlike", 60, s) for s in range(6)]
out = Parallel(n_jobs=6)(delayed(one)(*t) for t in tasks)
D = pd.DataFrame([r for o in out for r in o]); save_rows(D.to_dict("records"), "variants", "null_rules_synth")
print(D.groupby("rule")[["F1", "precision", "recall", "K", "seconds"]].mean().round(3).to_string())
print(D.pivot_table(index="rule", columns="family", values="F1").round(3).to_string())
