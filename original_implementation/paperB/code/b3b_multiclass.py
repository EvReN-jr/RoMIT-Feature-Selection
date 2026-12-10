# -*- coding: utf-8 -*-
"""B3b (ön kayıt 12 Kasım 2026): donmuş CASPER-MP (R7), 6 çok sınıflı OpenML verisinde.
b3a_real.py ile aynı protokol; değerlendirici eval_mc.evaluate_mc; LASSO çok sınıfta saga.
Kullanım: python b3b_multiclass.py [ds ...] --jobs 12"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "R2", "code"))
import mfnull, eval_mc  # noqa: E402
from exp_common import folds, FoldPreprocessor, Discretizer, set_threads, CLASSIFIERS  # noqa: E402
import baselines as B  # noqa: E402
from casper_core import stratified_subsample  # noqa: E402

NEIGH = os.environ.get("NEIGH", "N0"); SUF = "" if NEIGH == "N0" else "_" + NEIGH  # ikinci tur: seçilen komşuluk
OUT = os.path.join(HERE, "..", "results", "b3b_multiclass" + SUF); os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(HERE, "..", "data", "openml")
SETS = {"vehicle": dict(name="vehicle", version=1), "segment": dict(name="segment", version=1),
        "satimage": dict(data_id=182), "waveform": dict(data_id=60), "mfeat10": dict(data_id=12), "usps10": dict(data_id=41082)}
METHOD = "muF+R7"


def load_mc(ds):
    from sklearn.datasets import fetch_openml
    d = fetch_openml(as_frame=True, data_home=DATA, parser="liac-arff", **SETS[ds])
    X = d.data.apply(pd.to_numeric, errors="coerce").astype(float)
    X.columns = [f"f{i}" for i in range(X.shape[1])]
    y = pd.factorize(d.target.astype(str), sort=True)[0].astype(int)
    return X.reset_index(drop=True), y


def rankers_mc(Xtr, ytr):
    """fast_classical ile aynı ayarlar; LASSO çok sınıfta saga (ön kayıt)."""
    from sklearn.feature_selection import f_classif, mutual_info_classif
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import MinMaxScaler
    from skrebate import ReliefF
    X = Xtr.values.astype(float); out = {}

    def put(name, fn):
        t = time.time(); s = np.nan_to_num(np.asarray(fn(), float)); out[name] = (list(np.argsort(-s, kind="stable")), None, time.time() - t)
    put("ANOVA", lambda: f_classif(X, ytr)[0])
    put("MI", lambda: mutual_info_classif(X, ytr, random_state=42))
    put("LASSO", lambda: np.abs(LogisticRegression(penalty="l1", solver="saga", max_iter=2000, random_state=42)
                                .fit(MinMaxScaler().fit_transform(X), ytr).coef_).max(0))
    put("RF", lambda: RandomForestClassifier(100, random_state=42, n_jobs=1).fit(X, ytr).feature_importances_)
    idx = stratified_subsample(ytr.astype(float), 3000, 42)
    put("ReliefF", lambda: ReliefF(n_neighbors=max(3, min(50, len(idx) - 1))).fit(X[idx], ytr[idx]).feature_importances_)
    try:
        out["mRMR"] = B.mrmr(Xtr, ytr)
    except Exception as e:
        print("mRMR hata", e, flush=True)
    return out


def rows_of(base, res, k):
    return [dict(base, Classifier=c, K=k, **{m: res[c][m] for m in ("ACCU", "F1_S", "AUC")}) for c in CLASSIFIERS]


def run_fold(ds, fi, tr, te, X, y):
    fm, fs = os.path.join(OUT, f"{ds}_f{fi}_metrics.csv"), os.path.join(OUT, f"{ds}_f{fi}_selection.csv")
    if os.path.exists(fm) and os.path.exists(fs):
        return
    set_threads(1)
    pp = FoldPreprocessor().fit(X.iloc[tr])
    Xtr = pp.transform(X.iloc[tr]).reset_index(drop=True); Xte = pp.transform(X.iloc[te]).reset_index(drop=True)
    ytr, yte = y[tr], y[te]; cols = list(Xtr.columns); p = len(cols)
    Xd = Discretizer().fit(Xtr).transform(Xtr).values.astype(float)
    cache, rows, sel = {}, [], []

    def ev(method, idx, kind, extra=None):
        base = dict(Dataset=ds, Fold=fi, Method=method, Kind=kind, **(extra or {}))
        key = tuple(sorted(int(i) for i in idx))
        if not key:
            r = eval_mc.majority(ytr, yte); return rows_of(base, {c: r for c in CLASSIFIERS}, 0)
        if key not in cache:
            c = [cols[i] for i in key]
            cache[key] = eval_mc.evaluate_mc(Xtr[c].values.astype(float), Xte[c].values.astype(float), ytr, yte)
        return rows_of(base, cache[key], len(key))

    rows += ev("ALL", range(p), "all")
    t0 = time.time(); m = mfnull.MuFNull(rule="R7", neigh=NEIGH, max_n=3000, random_state=42).fit(Xd, ytr); sec = time.time() - t0
    own = list(map(int, m.support_idx_)); K = len(own)
    sel.append(dict(Dataset=ds, Fold=fi, Method=METHOD, K=K, p=p, n_train=len(ytr), Seconds=sec,
                    n_perm=json.dumps(np.asarray(m.n_perm_).astype(int).tolist()), mu=json.dumps(np.round(m.mu_, 6).tolist()),
                    pvalues=json.dumps(np.round(m.pvalues_, 5).tolist()), Features=json.dumps([cols[i] for i in own])))
    rows += ev(METHOD, own, "own")
    rng = np.random.RandomState(900 + fi); acc = []
    for j in range(10):
        acc += ev("Random@" + METHOD, rng.choice(p, K, replace=False) if K else [], "random", dict(Draw=j))
    a = pd.DataFrame(acc).groupby(["Dataset", "Fold", "Method", "Kind", "Classifier", "K"], as_index=False)[["ACCU", "F1_S", "AUC"]].mean()
    rows += a.to_dict("records")
    for name, (r, _o, s) in rankers_mc(Xtr, ytr).items():
        top = [int(i) for i in list(r)[:K]]
        rows += ev(name, top, "matched_R7")
        sel.append(dict(Dataset=ds, Fold=fi, Method=name, K=K, p=p, n_train=len(ytr), Seconds=s, Features=json.dumps([cols[i] for i in top])))
    pd.DataFrame(rows).to_csv(fm, index=False); pd.DataFrame(sel).to_csv(fs, index=False)
    print(f"[{ds}] fold {fi} p={p} K={K} {sec:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("datasets", nargs="*", default=list(SETS))
    ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--folds", type=int, default=0)
    a = ap.parse_args(); tasks = []
    for ds in a.datasets:
        X, y = load_mc(ds); F = list(folds(X, y))
        tasks += [(ds, i + 1, tr, te, X, y) for i, (tr, te) in enumerate(F[:a.folds] if a.folds else F)]
    Parallel(n_jobs=a.jobs)(delayed(run_fold)(*t) for t in tasks)
    print("=== b3b tamam", flush=True)


if __name__ == "__main__":
    main()
