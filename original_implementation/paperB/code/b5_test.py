"""İkinci tur sentetik TEST seti (ön kayıt 12 Kasım, B5 "Sonra"): tohumlar 200–204, bütün aileler
(corrblocks, heteroscale, blocksig, manyclass dahil). B5'te seçilen komşulukla BİR KEZ koşulur.
Komşuluk results/b5_choice.json'dan okunur; N0 (ilk tur) ve rakipler aynı görevlerde referans olarak koşulur.
Kullanım: NJOBS=14 python b5_test.py"""
import os, sys, time, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mfnull, synth_b, baselines_b  # noqa: E402
from b4_synth_test import sel_metrics  # noqa: E402
from exp_common import Discretizer, set_threads  # noqa: E402
import baselines as B  # noqa: E402  (R2/code)

RES = os.path.join(HERE, "..", "results"); OUT = os.path.join(RES, "b5_synth_test"); os.makedirs(OUT, exist_ok=True)
CF = os.path.join(RES, "b5_choice.json")
CHOICE = json.load(open(CF))["choice"] if os.path.exists(CF) else None


def one(family, p, n, seed):
    f = os.path.join(OUT, f"{family}_p{p}_n{n}_s{seed}.csv")
    if os.path.exists(f):
        return
    set_threads(1)
    X, y, truth = synth_b.make(family, p, seed, n)
    tr = np.arange(int(0.7 * len(y))); Xtr, ytr = X[tr], y[tr]
    Xd = Discretizer().fit(pd.DataFrame(Xtr)).transform(pd.DataFrame(Xtr)).values.astype(float)
    rows = []

    def add(method, score=None, sel=None, sec=np.nan):
        r = dict(family=family, p=p, n=n, seed=seed, method=method, seconds=sec)
        if score is not None and truth.sum() > 0:
            r["AUC"] = roc_auc_score(truth, np.nan_to_num(np.asarray(score, float), nan=-1e9))
        if sel is not None:
            r.update(sel_metrics(sel, truth, p)); r["sel"] = json.dumps(sorted(map(int, sel)))
        rows.append(r)

    for nb in dict.fromkeys([CHOICE, "N0"]):
        t0 = time.time(); m = mfnull.MuFNull(rule="R7", neigh=nb).fit(Xd, ytr)
        add(f"R7-{nb}", m.mu_, m.support_idx_, time.time() - t0)
        rows[-1]["pvalues"] = json.dumps(np.round(m.pvalues_, 5).tolist())
    t0 = time.time(); m0 = mfnull.MuFNull(rule="R0").fit(Xd, ytr); add("muF+R0(null2)", None, m0.support_idx_, time.time() - t0)
    t0 = time.time(); rf = RandomForestClassifier(500, random_state=0, n_jobs=1).fit(Xtr, ytr); add("RF", rf.feature_importances_, None, time.time() - t0)
    try:
        from skrebate import ReliefF
        t0 = time.time(); r = ReliefF(n_neighbors=max(3, min(50, len(ytr) - 1))).fit(Xtr, ytr)
        add("ReliefF", r.feature_importances_, None, time.time() - t0)
    except Exception as e:
        print("hata ReliefF", e, flush=True)
    try:
        t0 = time.time(); order = list(B.mrmr(pd.DataFrame(Xtr), ytr)[0])
        sc = np.zeros(p); sc[order] = np.arange(p, 0, -1)[:len(order)]; add("mRMR", sc, None, time.time() - t0)
    except Exception as e:
        print("hata mRMR", e, flush=True)
    try:
        from boruta import BorutaPy
        t0 = time.time()
        bp = BorutaPy(RandomForestClassifier(n_jobs=1, class_weight="balanced", max_depth=5, random_state=42),
                      n_estimators="auto", random_state=42, max_iter=50, verbose=0).fit(Xtr, ytr)
        add("Boruta", None, np.where(bp.support_)[0], time.time() - t0)
    except Exception as e:
        print("hata Boruta", e, flush=True)
    t0 = time.time(); s, _ = baselines_b.knockoff_select(Xtr, ytr); add("knockoff", None, s, time.time() - t0)
    t0 = time.time(); s, _ = baselines_b.knockoff_select(Xtr, ytr, offset=1); add("knockoff+", None, s, time.time() - t0)
    t0 = time.time(); s, _ = baselines_b.stability_select(Xtr, ytr); add("stabsel", None, s, time.time() - t0)
    pd.DataFrame(rows).to_csv(f, index=False)
    print("ok", family, p, n, seed, flush=True)


if __name__ == "__main__":
    assert CHOICE in ("N0", "N1", "N2"), f"b5_choice.json geçersiz: {CHOICE}"
    T = synth_b.b5_test_tasks(); T.sort(key=lambda t: -t[1] * t[2])
    print("komşuluk:", CHOICE, "görev:", len(T), flush=True)
    Parallel(n_jobs=int(os.environ.get("NJOBS", 14)))(delayed(one)(*t) for t in T)
    print("=== b5_test tamam", flush=True)
