"""Sentetik TEST seti (ön kayıt §5): tohumlar 100–104 + corrblocks/heteroscale. Tasarım dondurulduktan sonra BİR KEZ koşulur.
Kullanım: RULE=<B1'de seçilen kural> python b4_synth_test.py
Sıralama yöntemleri → sıralama AUC; kendi kümesini seçenler → precision/recall/F1/FDP (saf gürültüde FSR)."""
import os, sys, time, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mfnull, synth_b, baselines_b  # noqa: E402
from exp_common import Discretizer, set_threads  # noqa: E402
import baselines as B  # noqa: E402  (R2/code)
from casper_core import CasperSelector  # noqa: E402

RULE = os.environ.get("RULE")
OUT = os.path.join(HERE, "..", "results", "b4_synth_test"); os.makedirs(OUT, exist_ok=True)


def sel_metrics(s, truth, p):
    t = set(np.where(truth == 1)[0]); s = set(map(int, s)); tp = len(s & t)
    prec = tp / len(s) if s else np.nan; rec = tp / len(t) if t else np.nan
    f1 = (0.0 if tp == 0 else 2 * prec * rec / (prec + rec)) if t else np.nan
    return dict(K=len(s), TP=tp, FP=len(s) - tp, precision=prec, recall=rec, F1=f1,
                FDP=(len(s) - tp) / len(s) if s else 0.0, FSR=(len(s) - tp) / (p - len(t)))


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

    t0 = time.time(); m = mfnull.MuFNull(rule=RULE).fit(Xd, ytr); add(f"muF+{RULE}", m.mu_, m.support_idx_, time.time() - t0)
    t0 = time.time(); m0 = mfnull.MuFNull(rule="R0").fit(Xd, ytr); add("muF+R0(null2)", None, m0.support_idx_, time.time() - t0)
    t0 = time.time(); cs = CasperSelector().fit(Xd, ytr); add("CASPER-t", cs.mu_, cs.support_idx_, time.time() - t0)
    t0 = time.time(); rf = RandomForestClassifier(500, random_state=0, n_jobs=1).fit(Xtr, ytr); add("RF", rf.feature_importances_, None, time.time() - t0)
    for name, fn in (("ReliefF", lambda: B.fast_classical(pd.DataFrame(Xtr), ytr)["ReliefF"]), ("mRMR", lambda: B.mrmr(pd.DataFrame(Xtr), ytr))):
        try:
            t0 = time.time(); out = fn(); order = out[0] if isinstance(out, tuple) else out
            order = list(order); sc = np.zeros(p); sc[order] = np.arange(p, 0, -1); add(name, sc, None, time.time() - t0)
        except Exception as e:
            print("hata", name, e, flush=True)
    try:  # BorutaPy doğrudan: R2 sarmalayıcısındaki "boşsa en iyi 1" geri dönüşü YOK (saf gürültüde adil FSR)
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
    assert RULE, "RULE ortam değişkeni gerekli (B1'de seçilen kural)"
    T = synth_b.test_tasks(); T.sort(key=lambda t: -t[1] * t[2])
    Parallel(n_jobs=int(os.environ.get("NJOBS", 14)))(delayed(one)(*t) for t in T)
