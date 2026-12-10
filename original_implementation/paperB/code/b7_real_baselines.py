"""B7 (hakem turu, protokol dışı ek analiz): kendi kümesini seçen rakipler gerçek veride.
Yöntemler: Univariate-BH, HSIC-BH, dCor-BH, Boruta, knockoff, knockoff+, stabsel ve kaba küme reduct'ları
(QuickReduct: Jenks kodlarında Pawlak γ, Jensen & Shen 2004; NRS: Hu vd. 2008 komşuluk reduct'ı δ=0.15; FRFS: Cornelis vd. 2010).
B3a ile aynı veri setleri, aynı dış katlar, aynı kat içi önişleme ve değerlendirici. Seçiciler, RoMIT gibi,
en fazla 3000 tabakalı eğitim örneğinde koşar; sınıflandırıcılar bütün eğitim katında eğitilir.
Görev = (veri seti, kat, yöntem); dosya başına bir görev (kesintide kaldığı yerden sürer).
Çıktı: results/b7_real/<ds>_f<fold>_<method>_{metrics,selection}.csv
Kullanım: python b7_real_baselines.py [ds ...] --jobs 120"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mfnull, indep_tests, baselines_b  # noqa: E402
from exp_common import (load, folds, FoldPreprocessor, Discretizer, evaluate, eval_rows, set_threads, MAIN9, HIGHDIM)  # noqa: E402
from casper_core import stratified_subsample  # noqa: E402
from b3a_real import majority_rows  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "b7_real" + os.environ.get("RESSUF", "")); os.makedirs(OUT, exist_ok=True)
METHODS = ["Univariate-BH", "HSIC-BH", "dCor-BH", "Boruta", "knockoff", "knockoff+", "stabsel", "QuickReduct", "NRS", "FRFS"]
_DATA = {}


def data(ds):
    if ds not in _DATA:
        X, y = load(ds); _DATA[ds] = (X, y, list(folds(X, y)))
    return _DATA[ds]


def nrs_own(Xs, ys, delta=0.15):
    """Hu vd. (2008) ileri açgözlü komşuluk reduct'ı; R2/code/baselines.nrs_hu ile aynı ölçüt, kazanç <= 0 olunca durur."""
    from sklearn.preprocessing import MinMaxScaler
    from casper_core import gamma_tol
    X = MinMaxScaler().fit_transform(Xs); n, p = X.shape
    Dsel = np.zeros((n, n)); sel, rem, gprev = [], list(range(p)), 0.0
    while rem:
        best = None
        for f in rem:
            Df = np.maximum(Dsel, np.abs(X[:, f][:, None] - X[:, f][None, :]))
            g = gamma_tol(Df, ys, delta)
            if best is None or g > best[0]:
                best = (g, f, Df)
        if best[0] <= gprev + 1e-9:
            break
        sel.append(best[1]); rem.remove(best[1]); Dsel = best[2]; gprev = best[0]
    return np.array(sel if sel else [], int)


def select(method, Xs, ys):
    if method == "QuickReduct":
        import baselines as RB
        Xd = Discretizer().fit(pd.DataFrame(Xs)).transform(pd.DataFrame(Xs)).values
        return np.array(RB.quickreduct(Xd, ys)[1], int)
    if method == "NRS":
        return nrs_own(Xs, ys)
    if method == "FRFS":
        from frlearn.feature_preprocessors import FRFS
        from sklearn.preprocessing import MinMaxScaler
        sub = stratified_subsample(ys.astype(float), 1500, 42)
        X = MinMaxScaler().fit_transform(Xs[sub]); sel = FRFS()(X, ys[sub])
        return np.array(sorted({int(round(v)) for v in sel(np.arange(X.shape[1], dtype=float)[None, :])[0]}), int)
    if method in indep_tests.TESTS:
        return indep_tests.bh(indep_tests.TESTS[method](Xs, ys), 0.10)
    if method == "Boruta":
        from boruta import BorutaPy
        from sklearn.ensemble import RandomForestClassifier
        bp = BorutaPy(RandomForestClassifier(n_jobs=1, class_weight="balanced", max_depth=5, random_state=42),
                      n_estimators="auto", random_state=42, max_iter=50, verbose=0).fit(Xs, ys)
        return np.where(bp.support_)[0]
    if method == "knockoff":
        return baselines_b.knockoff_select(Xs, ys)[0]
    if method == "knockoff+":
        return baselines_b.knockoff_select(Xs, ys, offset=1)[0]
    if method == "stabsel":
        return baselines_b.stability_select(Xs, ys)[0]
    raise ValueError(method)


def run(ds, fi, method):
    tag = method.replace("+", "plus")
    fm, fs = os.path.join(OUT, f"{ds}_f{fi}_{tag}_metrics.csv"), os.path.join(OUT, f"{ds}_f{fi}_{tag}_selection.csv")
    if os.path.exists(fm) and os.path.exists(fs):
        return
    set_threads(1)
    X, y, F = data(ds); tr, te = F[fi - 1]
    pp = FoldPreprocessor().fit(X.iloc[tr])
    Xtr = pp.transform(X.iloc[tr]).reset_index(drop=True); Xte = pp.transform(X.iloc[te]).reset_index(drop=True)
    ytr, yte = y[tr], y[te]; cols = list(Xtr.columns); p = len(cols)
    sub = stratified_subsample(ytr.astype(float), 3000, 42)
    Xs, ys = Xtr.values[sub].astype(float), ytr[sub]
    t0 = time.time(); err = ""
    try:
        s = sorted(int(i) for i in select(method, Xs, ys))
    except Exception as e:  # yöntem çökerse boş seçim olarak kaydedilir, hata metni saklanır
        s, err = [], repr(e)[:300]
    sec = time.time() - t0
    base = dict(Dataset=ds, Fold=fi, Method=method, Kind="own")
    if s:
        res, k = evaluate(Xtr, Xte, ytr, yte, [cols[i] for i in s]); rows = eval_rows(base, res, k)
    else:
        rows = majority_rows(base, ytr, yte)
    pd.DataFrame(rows).to_csv(fm, index=False)
    pd.DataFrame([dict(Dataset=ds, Fold=fi, Method=method, K=len(s), p=p, n_train=len(ytr), Seconds=sec, Error=err,
                       Features=json.dumps([cols[i] for i in s]))]).to_csv(fs, index=False)
    print(f"[{ds}] f{fi} {method} K={len(s)}/{p} {sec:.0f}s {err}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("datasets", nargs="*", default=MAIN9 + HIGHDIM)
    ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--folds", type=int, default=0)
    ap.add_argument("--methods", default=",".join(METHODS))
    a = ap.parse_args(); ms = a.methods.split(",")
    T = []
    for ds in a.datasets:
        nf = len(data(ds)[2]) if not a.folds else a.folds
        T += [(ds, fi, m) for fi in range(1, nf + 1) for m in ms]
    # pahalı yöntemler (knockoff, stabsel, Boruta) önce
    order = {"NRS": 0, "knockoff": 0, "knockoff+": 0, "stabsel": 1, "Boruta": 2, "FRFS": 2, "QuickReduct": 2}
    T.sort(key=lambda t: order.get(t[2], 3))
    Parallel(n_jobs=a.jobs, batch_size=1)(delayed(run)(*t) for t in T)
    print("=== b7 tamam", flush=True)


if __name__ == "__main__":
    main()
