"""B1c: R0f, R0k (aynı çekimler) ve R7 — her biri 5 null tohumuyla. Geliştirme seti. R0 tohumları B1/B1b'den."""
import os, sys, time, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import b1_dev, mfnull  # noqa: E402
from exp_common import Discretizer, set_threads  # noqa: E402
OUT = os.path.join(HERE, "..", "results", "b1c_dev"); os.makedirs(OUT, exist_ok=True)


def met(s, t, p):
    s = set(map(int, s)); tp = len(s & t)
    prec = tp / len(s) if s else np.nan; rec = tp / len(t) if t else np.nan
    return dict(K=len(s), TP=tp, precision=prec, recall=rec,
                F1=(0.0 if tp == 0 else 2 * prec * rec / (prec + rec)) if t else np.nan,
                FDP=(len(s) - tp) / len(s) if s else 0.0, FSR=(len(s) - tp) / (p - len(t)), sel=json.dumps(sorted(s)))


def one(family, p, n, seed):
    f = os.path.join(OUT, f"{family}_p{p}_n{n}_s{seed}.csv")
    if os.path.exists(f):
        return
    set_threads(1)
    X, y, truth = b1_dev.make(family, p, seed, n)
    tr = np.arange(int(0.7 * len(y)))
    Xd = Discretizer().fit(pd.DataFrame(X[tr])).transform(pd.DataFrame(X[tr])).values.astype(float)
    t = set(np.where(truth == 1)[0]); rows = []
    for k in range(5):
        t0 = time.time(); m = mfnull.MuFNull(rule="R0k"); m.rs_null_offset = k; m.fit(Xd, y[tr]); sec = time.time() - t0
        pooled = float(np.quantile(m.null_, 0.95))
        base = dict(family=family, p=p, n=n, seed=seed, null_seed=k, seconds=sec)
        rows.append({**base, "rule": "R0k", **met(m.support_idx_, t, p)})
        rows.append({**base, "rule": "R0f", **met(np.where(m.mu_ > pooled)[0], t, p)})
        t0 = time.time(); m7 = mfnull.MuFNull(rule="R7"); m7.rs_null_offset = k; m7.fit(Xd, y[tr])
        rows.append({**base, "rule": "R7", "seconds": time.time() - t0, **met(m7.support_idx_, t, p)})
    pd.DataFrame(rows).to_csv(f, index=False); print("ok", family, p, n, seed, flush=True)


if __name__ == "__main__":
    T = b1_dev.tasks(); T.sort(key=lambda t: -t[1] * t[2])
    Parallel(n_jobs=int(os.environ.get("NJOBS", 15)))(delayed(one)(*t) for t in T)
