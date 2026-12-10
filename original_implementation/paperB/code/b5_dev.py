"""B5 (ikinci tur, ön kayıt 12 Kasım): N0/N1/N2 komşulukları, R7 testi, 5 null tohumu. Geliştirme seti (tohum 0–4)."""
import os, sys, time, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import synth_b, mfnull  # noqa: E402
from b1c_dev import met  # noqa: E402
from exp_common import Discretizer, set_threads  # noqa: E402
OUT = os.path.join(HERE, "..", "results", "b5_dev"); os.makedirs(OUT, exist_ok=True)


def one(family, p, n, seed):
    f = os.path.join(OUT, f"{family}_p{p}_n{n}_s{seed}.csv")
    if os.path.exists(f):
        return
    set_threads(1)
    X, y, truth = synth_b.make(family, p, seed, n)
    tr = np.arange(int(0.7 * len(y)))
    Xd = Discretizer().fit(pd.DataFrame(X[tr])).transform(pd.DataFrame(X[tr])).values.astype(float)
    t = set(np.where(truth == 1)[0]); rows = []
    for nb in ("N0", "N1", "N2"):
        for k in range(5):
            t0 = time.time(); m = mfnull.MuFNull(rule="R7", neigh=nb); m.rs_null_offset = k; m.fit(Xd, y[tr])
            rows.append(dict(family=family, p=p, n=n, seed=seed, null_seed=k, rule=nb, seconds=time.time() - t0,
                             mu_neg_frac=float((m.mu_[list(t)] <= 0).mean()) if t else np.nan, **met(m.support_idx_, t, p)))
    pd.DataFrame(rows).to_csv(f, index=False); print("ok", family, p, n, seed, flush=True)


if __name__ == "__main__":
    T = synth_b.b5_dev_tasks(); T.sort(key=lambda t: -t[1] * t[2])
    Parallel(n_jobs=int(os.environ.get("NJOBS", 14)))(delayed(one)(*t) for t in T)
