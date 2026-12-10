# -*- coding: utf-8 -*-
"""B3a (ön kayıt 12 Kasım 2026): donmuş CASPER-muF + R7, Makale A'nın 16 gerçek veri setinde.
Her dış katta: kendi K'sı, Random@K (10 çekim), eşlenik K'da ANOVA/MI/LASSO/RF/ReliefF/mRMR.
Boş seçim -> çoğunluk sınıfı (değerlendiricinin 'boşsa hepsi' geri dönüşü devre dışı).
Kat başına dosya yazılır (kesintide kaldığı yerden sürer).
Kullanım: python b3a_real.py [ds ...] --jobs 12
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "R2", "code"))
import mfnull  # noqa: E402
from exp_common import (load, folds, FoldPreprocessor, Discretizer, evaluate, eval_rows,  # noqa: E402
                        set_threads, MAIN9, HIGHDIM, CLASSIFIERS)
import baselines as B  # noqa: E402

NEIGH = os.environ.get("NEIGH", "N0"); SUF = "" if NEIGH == "N0" else "_" + NEIGH  # ikinci tur: seçilen komşuluk
OUT = os.path.join(HERE, "..", "results", "b3a_real" + SUF + os.environ.get("RESSUF", "")); os.makedirs(OUT, exist_ok=True)
METHOD = "muF+R7"


def majority_rows(base, ytr, yte):
    vals, cnt = np.unique(ytr, return_counts=True); c = vals[np.argmax(cnt)]
    pred = np.full(len(yte), c)
    acc = float((pred == yte).mean()); f1 = float(f1_score(yte, pred, zero_division=0))
    return [dict(base, Classifier=clf, K=0, ACCU=acc, F1_S=f1, AUC=0.5) for clf in CLASSIFIERS]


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
            return majority_rows(base, ytr, yte)
        if key not in cache:
            cache[key] = evaluate(Xtr, Xte, ytr, yte, [cols[i] for i in key])
        res, k = cache[key]
        return eval_rows(base, res, k)

    t0 = time.time(); m = mfnull.MuFNull(rule="R7", neigh=NEIGH, max_n=3000, random_state=42).fit(Xd, ytr); sec = time.time() - t0
    own = list(map(int, m.support_idx_)); K = len(own)
    sel.append(dict(Dataset=ds, Fold=fi, Method=METHOD, K=K, p=p, n_train=len(ytr), Seconds=sec,
                    n_perm=json.dumps(np.asarray(m.n_perm_).astype(int).tolist()),
                    mu=json.dumps(np.round(m.mu_, 6).tolist()), pvalues=json.dumps(np.round(m.pvalues_, 5).tolist()),
                    Features=json.dumps([cols[i] for i in own])))
    rows += ev(METHOD, own, "own")
    # Random@K
    rng = np.random.RandomState(900 + fi); acc = []
    for j in range(10):
        idx = rng.choice(p, K, replace=False) if K else []
        acc += ev("Random@" + METHOD, idx, "random", dict(Draw=j))
    a = pd.DataFrame(acc).groupby(["Dataset", "Fold", "Method", "Kind", "Classifier", "K"], as_index=False)[["ACCU", "F1_S", "AUC"]].mean()
    rows += a.to_dict("records")
    # eşlenik K
    rankers = dict(B.fast_classical(Xtr, ytr))
    try:
        rankers["mRMR"] = B.mrmr(Xtr, ytr)
    except Exception as e:
        print(f"[{ds} f{fi}] mRMR hata: {e}", flush=True)
    for name, (r, _o, s) in rankers.items():
        top = [int(i) for i in list(r)[:K]]
        rows += ev(name, top, "matched_R7")
        sel.append(dict(Dataset=ds, Fold=fi, Method=name, K=K, p=p, n_train=len(ytr), Seconds=s, Features=json.dumps([cols[i] for i in top])))
    pd.DataFrame(rows).to_csv(fm, index=False); pd.DataFrame(sel).to_csv(fs, index=False)
    print(f"[{ds}] fold {fi} p={p} K={K} {sec:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("datasets", nargs="*", default=MAIN9 + HIGHDIM)
    ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--folds", type=int, default=0, help="test için ilk n kat")
    a = ap.parse_args()
    tasks = []
    for ds in a.datasets:
        X, y = load(ds)
        F = list(folds(X, y))
        if a.folds:
            F = F[:a.folds]
        tasks += [(ds, i + 1, tr, te, X, y) for i, (tr, te) in enumerate(F)]
    Parallel(n_jobs=a.jobs)(delayed(run_fold)(*t) for t in tasks)
    print("=== b3a tamam", flush=True)


if __name__ == "__main__":
    main()
