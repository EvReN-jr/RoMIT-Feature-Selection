"""B6 (hakem turu, protokol dışı ek analiz): basit marjinal testler + BH ve kaba küme reduct'ları (QuickReduct, NRS, FRFS),
iki sentetik test setinde
(test 1: tohumlar 100-104, test 2: tohumlar 200-204), aynı eğitim bölmesi (ilk %70, ham sürekli değerler).
Çıktı: results/b6_synth_extra/<set>_<family>_p<p>_n<n>_s<seed>.csv
Kullanım: python b6_synth_extra.py --jobs 120"""
import os, sys, time, json, argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import synth_b, indep_tests  # noqa: E402
from b4_synth_test import sel_metrics  # noqa: E402
from exp_common import set_threads  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "b6_synth_extra"); os.makedirs(OUT, exist_ok=True)


def one(tset, family, p, n, seed):
    f = os.path.join(OUT, f"{tset}_{family}_p{p}_n{n}_s{seed}.csv")
    if os.path.exists(f):
        return
    set_threads(1)
    X, y, truth = synth_b.make(family, p, seed, n)
    tr = np.arange(int(0.7 * len(y))); Xtr, ytr = X[tr], y[tr]
    rows = []
    for name, fn in indep_tests.TESTS.items():
        t0 = time.time(); pv = fn(Xtr, ytr); s = indep_tests.bh(pv, 0.10); sec = time.time() - t0
        r = dict(set=tset, family=family, p=p, n=n, seed=seed, method=name, seconds=sec, **sel_metrics(s, truth, p))
        r["sel"] = json.dumps(sorted(map(int, s))); r["pvalues"] = json.dumps(np.round(pv, 6).tolist())
        rows.append(r)
    import b7_real_baselines as B7
    for name in ("QuickReduct", "NRS", "FRFS"):
        t0 = time.time()
        try:
            s = B7.select(name, np.asarray(Xtr, float), ytr); err = ""
        except Exception as e:
            s, err = np.array([], int), repr(e)[:200]
        r = dict(set=tset, family=family, p=p, n=n, seed=seed, method=name, seconds=time.time() - t0, error=err,
                 **sel_metrics(s, truth, p))
        r["sel"] = json.dumps(sorted(map(int, s))); rows.append(r)
    pd.DataFrame(rows).to_csv(f, index=False)
    print("ok", tset, family, p, n, seed, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    T = [("test1",) + t for t in synth_b.test_tasks()] + [("test2",) + t for t in synth_b.b5_test_tasks()]
    T.sort(key=lambda t: -t[2] * t[3])
    if a.limit:
        T = T[-a.limit:]
    Parallel(n_jobs=a.jobs)(delayed(one)(*t) for t in T)
    print("=== b6 tamam", flush=True)
