# -*- coding: utf-8 -*-
"""B3c (ön kayıt 12 Kasım 2026): (a) karışık tip (credit-g, colic, hepatitis, sick), (b) etiket gürültüsü (%0/10/20).
Ön işleme R2/code/run_mixed_noise.py ile aynı (load_mixed, prep_mixed). Kat başına dosya.
Kullanım: python b3c_mixed_noise.py --jobs 12"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "R2", "code"))
import mfnull  # noqa: E402
from exp_common import load, folds, FoldPreprocessor, Discretizer, evaluate, eval_rows, set_threads, jaccard, SMALL, CLASSIFIERS  # noqa: E402
from run_mixed_noise import load_mixed, prep_mixed, MIXED  # noqa: E402
import baselines as B  # noqa: E402
from sklearn.feature_selection import mutual_info_classif, f_classif  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

NEIGH = os.environ.get("NEIGH", "N0"); SUF = "" if NEIGH == "N0" else "_" + NEIGH  # ikinci tur: seçilen komşuluk
OUT = os.path.join(HERE, "..", "results", "b3c" + SUF); os.makedirs(OUT, exist_ok=True)
NOISE_SETS = SMALL + ["banknote"]


def majority_rows(base, ytr, yte):
    vals, cnt = np.unique(ytr, return_counts=True); pred = np.full(len(yte), vals[np.argmax(cnt)])
    return [dict(base, Classifier=c, K=0, ACCU=float((pred == yte).mean()), F1_S=float(f1_score(yte, pred, zero_division=0)), AUC=0.5) for c in CLASSIFIERS]


def mixed_fold(name, fi, tr, te, X, nom, y):
    f = os.path.join(OUT, f"mixed_{name}_f{fi}.csv")
    if os.path.exists(f): return
    set_threads(1)
    Xtr, Xd, oh_tr, oh_te, groups = prep_mixed(X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True), nom)
    ytr, yte = y[tr], y[te]; cols = list(X.columns); p = len(cols); rows = []
    t0 = time.time(); m = mfnull.MuFNull(rule="R7", neigh=NEIGH, nominal=nom, random_state=42).fit(Xd.values.astype(float), ytr); sec = time.time() - t0
    own = list(map(int, m.support_idx_)); K = len(own)

    def ev(meth, idx, extra=None):
        base = dict(Dataset=name, Fold=fi, Method=meth, p=p, Kown=K, Seconds=sec, **(extra or {}))
        if not idx: return majority_rows(base, ytr, yte)
        try:
            res, _ = evaluate(oh_tr, oh_te, ytr, yte, [k for i in idx for k in groups[cols[i]]])
        except Exception as e:  # ör. LDA: eğitim katında sabit sütunlar (kod hatası notu, 12 Kasım)
            print(f"[mixed {name} f{fi}] {meth} değerlendirilemedi: {e}", flush=True)
            return None
        return eval_rows(base, res, len(idx))
    def evn(meth, idx, extra=None):
        r = ev(meth, idx, extra)
        return r if r is not None else [dict(Dataset=name, Fold=fi, Method=meth, p=p, Kown=K, Classifier=c, K=len(idx)) for c in CLASSIFIERS]
    rows += evn("ALL", list(range(p)))
    rows += evn("muF+R7", own, dict(Features=json.dumps([cols[i] for i in own])))
    rk = {"MI": np.argsort(-mutual_info_classif(Xtr.values, ytr, discrete_features=nom, random_state=42), kind="stable"),
          "RF": np.argsort(-RandomForestClassifier(200, random_state=42, n_jobs=1).fit(Xtr.values, ytr).feature_importances_, kind="stable"),
          "mRMR": np.asarray(B.mrmr(Xtr, ytr)[0])}
    for k_, r in rk.items():
        rows += evn(k_, [int(i) for i in r[:K]])
    rng = np.random.RandomState(900 + fi); acc = []; redraws = 0
    for j in range(10):
        for _t in range(20):
            r = ev("Random@muF+R7", list(rng.choice(p, K, replace=False)) if K else [], dict(Draw=j))
            if r is not None: break
            redraws += 1
        acc += r or []
    a = pd.DataFrame(acc).groupby(["Dataset", "Fold", "Method", "Classifier", "K"], as_index=False)[["ACCU", "F1_S", "AUC"]].mean()
    rows += [dict(x, redraws=redraws) for x in a.to_dict("records")]
    pd.DataFrame(rows).to_csv(f, index=False); print(f"[mixed {name}] f{fi} K={K}/{p} redraws={redraws}", flush=True)


def noise_fold(ds, fi, tr, te, X, y):
    f = os.path.join(OUT, f"noise_{ds}_f{fi}.csv")
    if os.path.exists(f): return
    set_threads(1)
    pp = FoldPreprocessor().fit(X.iloc[tr])
    Xtr = pp.transform(X.iloc[tr]).reset_index(drop=True); Xte = pp.transform(X.iloc[te]).reset_index(drop=True)
    yte = y[te]; cols = list(Xtr.columns); Xd = Discretizer().fit(Xtr).transform(Xtr).values.astype(float)
    rows, ref = [], {}
    for flip in (0.0, 0.1, 0.2):
        ytr = y[tr].copy()
        if flip:
            msk = np.random.RandomState(100 * fi + int(flip * 100)).rand(len(ytr)) < flip; ytr[msk] = 1 - ytr[msk]
        m = mfnull.MuFNull(rule="R7", neigh=NEIGH, random_state=42).fit(Xd, ytr); K = len(m.support_idx_)
        sets = {"muF+R7": sorted(map(int, m.support_idx_))}
        if flip == 0.0: ref["K"] = K
        Kc = ref["K"]
        sets["ANOVA"] = sorted(np.argsort(-np.nan_to_num(f_classif(Xtr.values, ytr)[0]), kind="stable")[:Kc].tolist())
        sets["RF"] = sorted(np.argsort(-RandomForestClassifier(100, random_state=42, n_jobs=1).fit(Xtr.values, ytr).feature_importances_, kind="stable")[:Kc].tolist())
        sets["mRMR"] = sorted(B.mrmr(Xtr, ytr)[0][:Kc])
        for meth, idx in sets.items():
            if flip == 0.0: ref[meth] = idx
            base = dict(Dataset=ds, Fold=fi, Method=meth, flip=flip, Jaccard_vs_clean=jaccard(idx, ref[meth]) if (idx or ref[meth]) else 1.0)
            if not idx:
                rows += majority_rows(base, ytr, yte)
            else:
                res, k = evaluate(Xtr, Xte, ytr, yte, [cols[i] for i in idx]); rows += eval_rows(base, res, k)
    pd.DataFrame(rows).to_csv(f, index=False); print(f"[noise {ds}] f{fi}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--only", default=None)
    ap.add_argument("--folds", type=int, default=0); a = ap.parse_args(); T = []
    for name in MIXED:
        if a.only and a.only != name: continue
        X, nom, y = load_mixed(name); F = list(folds(X, y))
        T += [(mixed_fold, (name, i + 1, tr, te, X, nom, y)) for i, (tr, te) in enumerate(F[:a.folds] if a.folds else F)]
    for ds in NOISE_SETS:
        if a.only and a.only != ds: continue
        X, y = load(ds); F = list(folds(X, y))
        T += [(noise_fold, (ds, i + 1, tr, te, X, y)) for i, (tr, te) in enumerate(F[:a.folds] if a.folds else F)]
    Parallel(n_jobs=a.jobs)(delayed(fn)(*args) for fn, args in T)
    print("=== b3c tamam", flush=True)


if __name__ == "__main__":
    main()
