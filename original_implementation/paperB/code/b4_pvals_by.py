"""Ön kayıtlı duyarlılık (01_tasarim Önerme B6 / ön kayıt): BH yerine BY. R7 test setinde p-değerleri kaydedilerek
yeniden koşulur (deterministik; seçimler b4_synth_test ile aynı olmalı). Çıktı: results/b4_pvals/*.json"""
import os, sys, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mfnull, synth_b  # noqa: E402
from exp_common import Discretizer, set_threads  # noqa: E402
OUT = os.path.join(HERE, "..", "results", "b4_pvals"); os.makedirs(OUT, exist_ok=True)

def one(fam, p, n, seed):
    f = os.path.join(OUT, f"{fam}_p{p}_n{n}_s{seed}.json")
    if os.path.exists(f): return
    set_threads(1)
    X, y, truth = synth_b.make(fam, p, seed, n); tr = np.arange(int(0.7 * len(y)))
    Xd = Discretizer().fit(pd.DataFrame(X[tr])).transform(pd.DataFrame(X[tr])).values.astype(float)
    m = mfnull.MuFNull(rule="R7").fit(Xd, y[tr])
    json.dump(dict(family=fam, p=p, n=n, seed=seed, truth=truth.astype(int).tolist(), pvalues=m.pvalues_.tolist(),
                   n_perm=np.asarray(m.n_perm_).astype(int).tolist(), mu=m.mu_.tolist(), sel=m.support_idx_.tolist()), open(f, "w"))

if __name__ == "__main__":
    Parallel(n_jobs=int(os.environ.get("NJOBS", 12)))(delayed(one)(*t) for t in synth_b.test_tasks())
