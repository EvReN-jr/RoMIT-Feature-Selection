"""B10 (hakem turu, protokol dışı ek analiz): son tasarım (R7, N1) ikinci sentetik test setinde (tohumlar 200-204)
R_max = 9999 ile. Amaç: BY'nin (ve büyük p'de BH'nin) p-değeri çözünürlüğüyle (1/1000) karışmasını ayırmak.
Aynı veri, kodlama ve rastgele durum; yalnız rmax7 değişir. Çıktı: results/b10_highres/<family>_p<p>_n<n>_s<seed>.csv
Kullanım: python b10_highres.py --jobs 120"""
import os, sys, time, json, argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mfnull, synth_b  # noqa: E402
from b4_synth_test import sel_metrics  # noqa: E402
from exp_common import Discretizer, set_threads  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "b10_highres"); os.makedirs(OUT, exist_ok=True)


def one(family, p, n, seed):
    f = os.path.join(OUT, f"{family}_p{p}_n{n}_s{seed}.csv")
    if os.path.exists(f):
        return
    set_threads(1)
    X, y, truth = synth_b.make(family, p, seed, n)
    tr = np.arange(int(0.7 * len(y))); Xtr, ytr = X[tr], y[tr]
    Xd = Discretizer().fit(pd.DataFrame(Xtr)).transform(pd.DataFrame(Xtr)).values.astype(float)
    t0 = time.time(); m = mfnull.MuFNull(rule="R7", neigh="N1", rmax7=9999).fit(Xd, ytr)
    r = dict(family=family, p=p, n=n, seed=seed, method="R7-N1-R9999", seconds=time.time() - t0, **sel_metrics(m.support_idx_, truth, p))
    r["sel"] = json.dumps(sorted(map(int, m.support_idx_))); r["pvalues"] = json.dumps(np.round(m.pvalues_, 6).tolist())
    r["n_perm"] = json.dumps(np.asarray(m.n_perm_).astype(int).tolist())
    pd.DataFrame([r]).to_csv(f, index=False); print("ok", family, p, n, seed, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=12); a = ap.parse_args()
    T = synth_b.b5_test_tasks(); T.sort(key=lambda t: -t[1] * t[2])
    Parallel(n_jobs=a.jobs, batch_size=1)(delayed(one)(*t) for t in T)
    print("=== b10 tamam", flush=True)
