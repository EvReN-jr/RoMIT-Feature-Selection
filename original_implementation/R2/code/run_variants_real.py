# -*- coding: utf-8 -*-
"""
DENEY V2 — Varyantların gerçek verilerde kıyası (varyantlar sentetik geliştirme setinde DONDURULDUKTAN sonra, bir kez).
Her dış katta (aynı kat-içi ön işleme): CASPER-t, CASPER-μ, CASPER-μF, CASPER-F (t-marjı) ve CASPER-μ/μF + null kuralı.
Değerlendirme: (i) kendi K'sı; (ii) CASPER-t'nin K'sında eşlenik (yalnız sıralama kalitesi); (iii) her varyantın kendi K'sında
Rastgele-K (10 çekim) — kardinalite ötesi katkı. Kaydedilenler: K, süre, μ̂, p-değerleri (null), seçilen öznitelikler.
Yüksek boyutta (p>100) topolojik aşama ≤1500 nesneyle (belgelendi).
"""
import json, time, argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from exp_common import load, folds, FoldPreprocessor, Discretizer, evaluate, eval_rows, set_threads, save_rows, MAIN9, HIGHDIM
from casper_core import CasperVariant

VARS = [("CASPER-t", "tstat"), ("CASPER-mu", "tstat"), ("CASPER-muF", "tstat"), ("CASPER-F", "tstat"),
        ("CASPER-muF", "null"), ("CASPER-muF", "null2")]
VARS_HD = [("CASPER-t", "tstat"), ("CASPER-mu", "tstat"), ("CASPER-muF", "tstat"),
           ("CASPER-muF", "null2")]   # p>100: eski 'null' ve CASPER-F (n^3 x 5 ölçek, kat başına ~1 sa) atlanır


NULL2 = dict(n_null=10, null_features=10, n_rep_null=5)


def run_fold(ds, fi, tr, te, X, y, vars_=None, hd_maxn=1500):
    set_threads(1)
    pp = FoldPreprocessor().fit(X.iloc[tr])
    Xtr = pp.transform(X.iloc[tr]).reset_index(drop=True); Xte = pp.transform(X.iloc[te]).reset_index(drop=True)
    ytr, yte = y[tr], y[te]; cols = list(Xtr.columns); p = len(cols)
    Xd = Discretizer().fit(Xtr).transform(Xtr).values.astype(float)
    max_n = hd_maxn if p > 100 else 3000
    cache, rows, sel = {}, [], []

    def ev(method, idx, kind, extra=None):
        key = tuple(sorted(int(i) for i in idx))
        if key not in cache:
            cache[key] = evaluate(Xtr, Xte, ytr, yte, [cols[i] for i in key])
        res, k = cache[key]
        rows.extend(eval_rows(dict(Dataset=ds, Fold=fi, Method=method, Kind=kind, **(extra or {})), res, k))

    ev("ALL", range(p), "all")
    Kref, rng = None, np.random.RandomState(900 + fi)
    for kind, rule in (vars_ or (VARS_HD if p > 100 else VARS)):
        name = kind + ({"null": "+null", "null2": "+null2"}.get(rule, ""))
        if Kref is None and name != "CASPER-t":
            Kref = len(CasperVariant("CASPER-t", max_n=max_n).fit(Xd, ytr).support_idx_)
        t0 = time.time(); v = CasperVariant(kind, rule=rule, max_n=max_n, **(NULL2 if rule == "null2" else {})).fit(Xd, ytr); sec = time.time() - t0
        own = list(map(int, v.support_idx_))
        if name == "CASPER-t":
            Kref = len(own)
        sel.append(dict(Dataset=ds, Fold=fi, Method=name, K=len(own), p=p, Seconds=sec, eps=json.dumps(list(map(float, v.eps_))),
                        mu=json.dumps(np.round(v.mu_, 6).tolist()),
                        pvalues=json.dumps(np.round(getattr(v, "pvalues_", np.full(p, np.nan)), 4).tolist()),
                        Features=json.dumps([cols[i] for i in own])))
        ev(name, own, "own")
        if rule == "tstat":
            ev(name, list(v.ranking_[:Kref]), "matched")
        accs = []
        for j in range(10):
            idx = rng.choice(p, len(own), replace=False)
            key = tuple(sorted(idx))
            if key not in cache:
                cache[key] = evaluate(Xtr, Xte, ytr, yte, [cols[i] for i in key])
            res, k = cache[key]
            accs += eval_rows(dict(Dataset=ds, Fold=fi, Method="Random@" + name, Kind="random", Draw=j), res, k)
        a = pd.DataFrame(accs).groupby(["Dataset", "Fold", "Method", "Kind", "Classifier", "K"], as_index=False)[["ACCU", "F1_S", "AUC"]].mean()
        rows.extend(a.to_dict("records"))
    print(f"[{ds}] fold {fi}", flush=True)
    return rows, sel


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("datasets", nargs="*", default=MAIN9 + HIGHDIM)
    ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--vars", default=None, help="ör. CASPER-muF:null2")
    ap.add_argument("--exp", default="variants_real")
    ap.add_argument("--hd_maxn", type=int, default=1500, help="p>100 için topolojik aşama alt örneği"); a = ap.parse_args()
    vars_ = [tuple(v.split(":")) for v in a.vars.split(",")] if a.vars else None
    for ds in a.datasets:   # veri seti başına kaydet (çökmede yalnız o veri seti kaybolur)
        X, y = load(ds)
        out = Parallel(n_jobs=a.jobs)(delayed(run_fold)(ds, i + 1, tr, te, X, y, vars_, a.hd_maxn) for i, (tr, te) in enumerate(folds(X, y)))
        save_rows([r for o in out for r in o[0]], a.exp, f"{ds}_metrics")
        save_rows([s for o in out for s in o[1]], a.exp, f"{ds}_selection")
        print(f"=== {ds} kaydedildi", flush=True)
    print("=== variants_real tamam", flush=True)


if __name__ == "__main__":
    main()
