"""Büyük-n kontrolü (ön kayıt 10 Kasım): R7 seçimleri m ∈ {1500, 3000, tam} için."""
import os, sys, time, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import b1_dev, mfnull  # noqa: E402
from exp_common import Discretizer, set_threads  # noqa: E402
OUT = os.path.join(HERE, "..", "results", "b1d_largen"); os.makedirs(OUT, exist_ok=True)

def one(family, seed, m):
    f = os.path.join(OUT, f"{family}_s{seed}_m{m}.csv")
    if os.path.exists(f): return
    set_threads(1)
    X, y, truth = b1_dev.make(family, 50, seed, n=8000)
    tr = np.arange(5600)
    Xd = Discretizer().fit(pd.DataFrame(X[tr])).transform(pd.DataFrame(X[tr])).values.astype(float)
    t0 = time.time(); r = mfnull.MuFNull(rule="R7", max_n=m).fit(Xd, y[tr]); sec = time.time() - t0
    t = set(np.where(truth == 1)[0]); s = set(map(int, r.support_idx_)); tp = len(s & t)
    prec = tp / len(s) if s else np.nan; rec = tp / len(t)
    pd.DataFrame([dict(family=family, seed=seed, m=m, K=len(s), TP=tp, F1=0.0 if tp == 0 else 2*prec*rec/(prec+rec),
                       seconds=sec, sel=json.dumps(sorted(s)))]).to_csv(f, index=False)
    print("ok", family, seed, m, round(sec), flush=True)

if __name__ == "__main__":
    T = [(f, s, m) for m in (5600, 3000, 1500) for f in ("linear", "redundant", "xor") for s in range(3)]
    Parallel(n_jobs=int(os.environ.get("NJOBS", 3)))(delayed(one)(*t) for t in T)
