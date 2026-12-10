"""B8 (hakem turu, protokol dışı ek analiz): etiket permütasyonu ve gölge kuralları (R3, R4, R6) için
B1c'deki tohum bazında güvenilirlik turu. Geliştirme seti (tohumlar 0-4), 5 null tohumu, aynı kodlama.
Görev = (aile, p, n, tohum, kural, null tohumu). Çıktı: results/b8_reliability/<...>.csv; b1c_dev ile aynı sütunlar.
Kullanım: python b8_reliability_lp.py --jobs 120"""
import os, sys, time, argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import b1_dev, mfnull  # noqa: E402
from b1c_dev import met  # noqa: E402
from exp_common import Discretizer, set_threads  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "b8_reliability"); os.makedirs(OUT, exist_ok=True)
RULES = ["R3", "R4", "R6"]


def one(family, p, n, seed, rule, k):
    f = os.path.join(OUT, f"{family}_p{p}_n{n}_s{seed}_{rule}_k{k}.csv")
    if os.path.exists(f):
        return
    set_threads(1)
    X, y, truth = b1_dev.make(family, p, seed, n)
    tr = np.arange(int(0.7 * len(y)))
    Xd = Discretizer().fit(pd.DataFrame(X[tr])).transform(pd.DataFrame(X[tr])).values.astype(float)
    t = set(np.where(truth == 1)[0])
    t0 = time.time(); m = mfnull.MuFNull(rule=rule); m.rs_null_offset = k; m.fit(Xd, y[tr])
    row = dict(family=family, p=p, n=n, seed=seed, null_seed=k, rule=rule, seconds=time.time() - t0, **met(m.support_idx_, t, p))
    pd.DataFrame([row]).to_csv(f, index=False); print("ok", family, p, n, seed, rule, k, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--rules", default=",".join(RULES))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    T = [t + (r, k) for t in b1_dev.tasks() for r in a.rules.split(",") for k in range(5)]
    cost = {"R3": 3, "R4": 2, "R6": 1}
    T.sort(key=lambda t: -t[1] * t[2] * cost[t[4]])
    if a.limit:
        T = T[-a.limit:]
    Parallel(n_jobs=a.jobs, batch_size=1)(delayed(one)(*t) for t in T)
    print("=== b8 tamam", flush=True)
