"""B1b: R0 için N (μ̂ permütasyon sayısı) ve B (etiket permütasyonu) duyarlılığı + B varyansı. Geliştirme seti."""
import os, sys, time, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import b1_dev, mfnull  # noqa: E402
from exp_common import Discretizer, set_threads  # noqa: E402
OUT = os.path.join(HERE, "..", "results", "b1b_dev"); os.makedirs(OUT, exist_ok=True)
CONF = [("N30_B20", 30, 20, 0), ("N30_B50", 30, 50, 0), ("N100_B10", 100, 10, 0)] + \
       [(f"N30_B10_rs{k}", 30, 10, k) for k in (1, 2, 3, 4)]   # B varyansı: farklı null tohumları


def one(family, p, n, seed):
    f = os.path.join(OUT, f"{family}_p{p}_n{n}_s{seed}.csv")
    if os.path.exists(f):
        return
    set_threads(1)
    X, y, truth = b1_dev.make(family, p, seed, n)
    tr = np.arange(int(0.7 * len(y)))
    Xd = Discretizer().fit(pd.DataFrame(X[tr])).transform(pd.DataFrame(X[tr])).values.astype(float)
    t = set(np.where(truth == 1)[0]); rows = []
    for name, N, B, k in CONF:
        t0 = time.time()
        m = mfnull.MuFNull(rule="R0", n_rep=N, B=B)
        if k:   # yalnız null tohumunu değiştir: μ̂ aynı kalsın
            m.rs_null_offset = k
        m.fit(Xd, y[tr]); sec = time.time() - t0
        s = set(map(int, m.support_idx_)); tp = len(s & t)
        prec = tp / len(s) if s else np.nan; rec = tp / len(t) if t else np.nan
        rows.append(dict(family=family, p=p, n=n, seed=seed, conf=name, K=len(s), TP=tp, precision=prec, recall=rec,
                         F1=(0.0 if tp == 0 else 2 * prec * rec / (prec + rec)) if t else np.nan,
                         FDP=(len(s) - tp) / len(s) if s else 0.0, FSR=(len(s) - tp) / (p - len(t)),
                         seconds=sec, sel=json.dumps(sorted(s))))
    pd.DataFrame(rows).to_csv(f, index=False); print("ok", family, p, n, seed, flush=True)


if __name__ == "__main__":
    T = b1_dev.tasks(); T.sort(key=lambda t: -t[1] * t[2])
    Parallel(n_jobs=int(os.environ.get("NJOBS", 15)))(delayed(one)(*t) for t in T)
