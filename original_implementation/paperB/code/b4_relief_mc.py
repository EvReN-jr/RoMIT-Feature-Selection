"""Kod hatası tamamlaması (12 Kasım 2026): b4_synth_test'te çok sınıflı görevlerde ReliefF, fast_classical içindeki
liblinear LASSO hatası yüzünden hesaplanamadı. Burada ReliefF aynı ayarlarla (skrebate, n_neighbors=min(50, n-1),
≤3000 tabakalı alt örnek, tohum 42) yalnız eksik görevler için hesaplanır. Çıktı: results/b4_synth_test_relief_mc.csv"""
import os, sys, glob, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import synth_b  # noqa: E402
from casper_core import stratified_subsample  # noqa: E402
from skrebate import ReliefF  # noqa: E402
RES = os.path.join(HERE, "..", "results")
D = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(RES, "b4_synth_test", "*.csv")))
have = set(map(tuple, D[D.method == "ReliefF"][["family", "p", "n", "seed"]].values.tolist()))
tasks = [t for t in map(tuple, D[D.family != "noise"][["family", "p", "n", "seed"]].drop_duplicates().values.tolist()) if t not in have]
rows = []
for fam, p, n, seed in tasks:
    X, y, truth = synth_b.make(fam, int(p), int(seed), int(n))
    tr = np.arange(int(0.7 * len(y))); Xtr, ytr = X[tr], y[tr]
    idx = stratified_subsample(ytr.astype(float), 3000, 42)
    t0 = time.time(); s = ReliefF(n_neighbors=max(3, min(50, len(idx) - 1))).fit(Xtr[idx], ytr[idx]).feature_importances_
    rows.append(dict(family=fam, p=p, n=n, seed=seed, method="ReliefF", seconds=time.time() - t0, AUC=roc_auc_score(truth, s)))
    print("ok", fam, p, n, seed, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RES, "b4_synth_test_relief_mc.csv"), index=False)
