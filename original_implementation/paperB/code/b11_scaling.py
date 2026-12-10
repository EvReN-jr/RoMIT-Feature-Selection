"""B11 (hakem turu, protokol dışı ek analiz): son tasarımın (R7, N1, BH q=0.10) n ve p ile ölçeklenmesi.
linear (5 bilgili) ve xor (2 bilgili) aileleri, n in {200, 600, 1500, 3000}, p in {50, 200, 1000}, 5 tohum (300-304); p=1000, n=3000 maliyet nedeniyle çıkarıldı.
Ayrıca p=200, n=600'da R_max in {499, 1999} duyarlılığı. Güç, FDP, süre, K kaydedilir.
Çıktı: results/b11_scaling/<family>_p<p>_n<n>_s<seed>_R<rmax>.csv
Kullanım: python b11_scaling.py --jobs 120"""
import os, sys, time, json, argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mfnull, b1_dev  # noqa: E402
from b4_synth_test import sel_metrics  # noqa: E402
from exp_common import Discretizer, set_threads  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "b11_scaling"); os.makedirs(OUT, exist_ok=True)


def one(family, p, n, seed, rmax):
    f = os.path.join(OUT, f"{family}_p{p}_n{n}_s{seed}_R{rmax}.csv")
    if os.path.exists(f):
        return
    set_threads(1)
    X, y, truth = b1_dev.make(family, p, seed, n)
    tr = np.arange(int(0.7 * len(y))); Xtr, ytr = X[tr], y[tr]
    Xd = Discretizer().fit(pd.DataFrame(Xtr)).transform(pd.DataFrame(Xtr)).values.astype(float)
    t0 = time.time(); m = mfnull.MuFNull(rule="R7", neigh="N1", rmax7=rmax).fit(Xd, ytr)
    r = dict(family=family, p=p, n=n, seed=seed, rmax=rmax, seconds=time.time() - t0, **sel_metrics(m.support_idx_, truth, p))
    r["sel"] = json.dumps(sorted(map(int, m.support_idx_))); r["pvalues"] = json.dumps(np.round(m.pvalues_, 6).tolist())
    r["total_perm"] = int(np.asarray(m.n_perm_).sum())
    pd.DataFrame([r]).to_csv(f, index=False); print("ok", family, p, n, seed, rmax, f"{r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=12); a = ap.parse_args()
    S = range(300, 305)
    T = [(fam, p, n, s, 999) for fam in ("linear", "xor") for p in (50, 200, 1000) for n in (200, 600, 1500, 3000) for s in S if not (p == 1000 and n == 3000)]
    T += [(fam, 200, 600, s, rm) for fam in ("linear", "xor") for s in S for rm in (499, 1999)]
    T.sort(key=lambda t: -t[1] * t[2] * t[2])
    Parallel(n_jobs=a.jobs, batch_size=1)(delayed(one)(*t) for t in T)
    print("=== b11 tamam", flush=True)
