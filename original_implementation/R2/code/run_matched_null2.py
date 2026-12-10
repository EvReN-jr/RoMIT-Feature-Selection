# -*- coding: utf-8 -*-
"""
EK DENEY (9 Kasım 2026) — Yüksek boyutta klasik seçiciler, CASPER-μF+null2'nin K'sında (eşlenik K).
Ölçüt sonuçlardan önce 00_kararlar.md'ye yazıldı.

Her dış katta (variants_real_full ile AYNI katlar, AYNI kat-içi ön işleme, AYNI 8 sınıflandırıcı):
  K   = o katta μF+null2'nin seçtiği öznitelik sayısı (results/<src>/<ds>_selection.csv)
  (i)  μF+null2'nin kayıtlı kümesi yeniden değerlendirilir (doğrulama: p, öznitelik adları ve doğruluk kayıtlı koşuyla aynı olmalı)
  (ii) ANOVA, MI, LASSO, RF, ReliefF (baselines.fast_classical) ve mRMR eğitim katında sıralar, ilk K öznitelik değerlendirilir.
Çıktı: results/matched_null2/<ds>_{metrics,selection}.csv
Kullanım: python run_matched_null2.py [ds ...] --jobs 10 [--src variants_real_full]
"""
import os, json, time, argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from exp_common import load, folds, FoldPreprocessor, evaluate, eval_rows, set_threads, save_rows, RESULTS, HIGHDIM
import baselines as B

METHOD = "CASPER-muF+null2"


def run_fold(ds, fi, tr, te, X, y, ref):
    set_threads(2)
    pp = FoldPreprocessor().fit(X.iloc[tr])
    Xtr = pp.transform(X.iloc[tr]).reset_index(drop=True); Xte = pp.transform(X.iloc[te]).reset_index(drop=True)
    ytr, yte = y[tr], y[te]; cols = list(Xtr.columns); p = len(cols)
    K = int(ref["K"]); feats = json.loads(ref["Features"])
    check = dict(p_same=int(p == int(ref["p"])), feats_present=int(all(f in cols for f in feats)), K_same=int(len(feats) == K))
    rows, sel = [], []

    def ev(method, names, kind, sec=np.nan):
        res, k = evaluate(Xtr, Xte, ytr, yte, names)
        rows.extend(eval_rows(dict(Dataset=ds, Fold=fi, Method=method, Kind=kind), res, k))
        sel.append(dict(Dataset=ds, Fold=fi, Method=method, Kind=kind, K=len(names), p=p, Seconds=sec, Features=json.dumps(list(names)), **check))

    # (i) doğrulama: kayıtlı μF+null2 kümesi
    ev(METHOD, [f for f in feats if f in cols], "recheck")
    # (ii) klasik seçiciler, eşlenik K
    rankers = dict(B.fast_classical(Xtr, ytr))
    try:
        rankers["mRMR"] = B.mrmr(Xtr, ytr)
    except Exception as e:
        print(f"[{ds} f{fi}] mRMR hata: {e}", flush=True)
    for m, (r, _o, s) in rankers.items():
        ev(m, [cols[i] for i in r[:K]], "matched_null2", s)
    print(f"[{ds}] fold {fi} bitti (p={p}, K={K}, kontrol={check})", flush=True)
    return rows, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=HIGHDIM)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--src", default="variants_real_full")
    ap.add_argument("--exp", default="matched_null2")
    a = ap.parse_args()
    for ds in a.datasets:
        S = pd.read_csv(os.path.join(RESULTS, a.src, f"{ds}_selection.csv"))
        S = S[S.Method == METHOD].set_index("Fold")
        X, y = load(ds)
        F = folds(X, y)
        out = Parallel(n_jobs=a.jobs)(delayed(run_fold)(ds, i + 1, tr, te, X, y, S.loc[i + 1].to_dict()) for i, (tr, te) in enumerate(F))
        save_rows([r for o in out for r in o[0]], a.exp, f"{ds}_metrics")
        save_rows([s for o in out for s in o[1]], a.exp, f"{ds}_selection")
        print(f"=== {ds} kaydedildi", flush=True)
    print("=== matched_null2 tamam", flush=True)


if __name__ == "__main__":
    main()
