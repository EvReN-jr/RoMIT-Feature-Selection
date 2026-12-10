# -*- coding: utf-8 -*-
"""DENEY V1 — Varyantların sentetik kıyası (geliştirme seti). 3 aile × p∈{10,20,50,100,200} × 5 tohum.
Ölçümler: sıralama AUC (gerçek=1), seçim kesinlik/duyarlılık/F1, K, RF test doğruluğu, süre."""
import time, argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from skrebate import ReliefF
from exp_common import Discretizer, set_threads, save_rows
from casper_core import CasperVariant
import baselines as B


def make(family, p, seed, n=600):
    rng = np.random.RandomState(seed)
    if family == "linear":
        X, y = make_classification(n, p, n_informative=5, n_redundant=0, n_repeated=0, shuffle=False, random_state=seed)
        truth = np.r_[np.ones(5), np.zeros(p - 5)]
    elif family == "xor":
        X = rng.uniform(-1, 1, (n, p)); y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
        flip = rng.rand(n) < 0.1; y[flip] = 1 - y[flip]
        truth = np.r_[np.ones(2), np.zeros(p - 2)]
    else:  # redundant
        X, y = make_classification(n, p, n_informative=3, n_redundant=3, n_repeated=0, shuffle=False, random_state=seed)
        truth = np.r_[np.ones(6), np.zeros(p - 6)]
    return X, y, truth


def one(family, p, seed):
    set_threads(1)
    X, y, truth = make(family, p, seed)
    # DÜZELTME: make_classification(shuffle=False) satırları sınıfa göre sıralı bırakır → satırlar karıştırılır
    perm = np.random.RandomState(1000 + seed).permutation(len(y)); X, y = X[perm], y[perm]
    tr, te = np.arange(420), np.arange(420, 600)
    Xtr = pd.DataFrame(X[tr], columns=[f"f{i}" for i in range(p)]); ytr, yte = y[tr], y[te]
    Xd = Discretizer().fit(Xtr).transform(Xtr).values.astype(float)
    rows = []
    rf = lambda idx: RandomForestClassifier(200, random_state=0, n_jobs=1).fit(X[tr][:, idx], ytr).score(X[te][:, idx], yte)
    def rec(method, score=None, sel=None, sec=np.nan):
        r = dict(family=family, p=p, seed=seed, method=method, seconds=sec)
        if score is not None:
            r["AUC"] = roc_auc_score(truth, np.nan_to_num(score))
        if sel is not None:
            s = set(map(int, sel)); t = set(np.where(truth == 1)[0])
            r.update(K=len(s), precision=len(s & t) / max(1, len(s)), recall=len(s & t) / len(t))
            r["F1"] = 0 if not (s & t) else 2 * r["precision"] * r["recall"] / (r["precision"] + r["recall"])
            r["acc_RF"] = rf(sorted(s))
        rows.append(r)
    for kind in ("CASPER-t", "CASPER-mu", "CASPER-muF", "CASPER-F"):
        t0 = time.time(); v = CasperVariant(kind).fit(Xd, ytr); sec = time.time() - t0
        rec(kind, v.mu_, v.support_idx_, sec)
        if kind in ("CASPER-mu", "CASPER-muF"):
            t0 = time.time(); vn = CasperVariant(kind, rule="null").fit(Xd, ytr)
            rec(kind + "+null", None, vn.support_idx_, time.time() - t0 + sec)
        if kind == "CASPER-muF":   # önerilen nihai kural (null2, %95)
            t0 = time.time(); vn = CasperVariant(kind, rule="null2", n_null=10, null_features=10, n_rep_null=5).fit(Xd, ytr)
            rec(kind + "+null2", None, vn.support_idx_, time.time() - t0)
    t0 = time.time(); rec("ANOVA", f_classif(X[tr], ytr)[0], None, time.time() - t0)
    t0 = time.time(); rec("MI", mutual_info_classif(X[tr], ytr, random_state=0), None, time.time() - t0)
    t0 = time.time(); rec("RF", RandomForestClassifier(200, random_state=0, n_jobs=1).fit(X[tr], ytr).feature_importances_, None, time.time() - t0)
    t0 = time.time(); rec("ReliefF", ReliefF(n_neighbors=50).fit(X[tr], ytr).feature_importances_, None, time.time() - t0)
    for nm, f in (("mRMR", B.mrmr), ("NRS(Hu)", B.nrs_hu), ("Boruta", B.boruta)):
        r, o, s = f(Xtr, ytr); sc = np.zeros(p); sc[r] = np.arange(p, 0, -1)
        rec(nm, sc, o, s)
    rec("ALL", None, list(range(p)))
    print(family, p, seed, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=6); a = ap.parse_args()
    tasks = [(f, p, s) for f in ("linear", "xor", "redundant") for p in (10, 20, 50, 100, 200) for s in range(5)]
    out = Parallel(n_jobs=a.jobs)(delayed(one)(*t) for t in tasks)
    save_rows([r for o in out for r in o], "variants", "synthetic_variants")


if __name__ == "__main__":
    main()
