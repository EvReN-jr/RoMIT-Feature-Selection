"""RoMIT with the band engine on the first outer fold of every real dataset (pipeline of run_real_competitors).
Records time, selection and per-feature exceedance sequences; compares the selection with the recorded
direct-engine run in results/real.

Usage: python run_band_real.py DATADIR OUT_JSONL [--jobs K] [--folds 0]
"""
import argparse
import glob
import json
import os
import sys
import time

from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NAMES = ["madelon", "philippine", "usps", "madeline", "mfeat", "hillvalley", "ozone", "magic", "htru2",
         "phoneme", "banknote", "sonar", "parkinson", "kanser", "diabet", "cyron"]


def one(datadir, name, fold):
    os.environ["NUMBA_NUM_THREADS"] = "1"
    import numpy as np
    from sklearn.model_selection import RepeatedStratifiedKFold
    from romit import RoMIT
    from run_real_competitors import FoldPreprocessor, load
    X, y = load(datadir, name)
    tr, _ = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(X, y))[fold]
    pre = FoldPreprocessor().fit(X.iloc[tr])
    Xtr, ytr = pre.transform(X.iloc[tr]).values, y[tr]
    t0 = time.time()
    sel = RoMIT(random_state=42 + fold).fit(Xtr, ytr)
    dt = time.time() - t0
    return dict(dataset=name, fold=fold, p=Xtr.shape[1], time=dt, selected=sorted(int(v) for v in sel.selected_),
                n_perm=[int(v) for v in sel.n_perm_], pvalues=[float(v) for v in sel.pvalues_],
                exc=["".join("1" if e else "0" for e in ex) for ex in sel.exc_])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datadir")
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--folds", default="0")
    a = ap.parse_args()
    folds = [int(v) for v in a.folds.split(",")]
    t0 = time.time()
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one)(a.datadir, n, f) for n in NAMES for f in folds)
    rec = {}
    for f in glob.glob(os.path.join(HERE, "..", "results", "real", "*.jsonl")):
        for r in map(json.loads, open(f)):
            if r.get("method") == "RoMIT":
                rec[(r["dataset"], r["fold"])] = r
    with open(a.out, "w") as fh:
        for r in res:
            o = rec.get((r["dataset"], r["fold"]))
            r["recorded_selected"] = o["selected"] if o else None
            r["recorded_time"] = o["time_select"] if o else None
            fh.write(json.dumps(r) + "\n")
            same = (o is not None and sorted(o["selected"]) == r["selected"])
            print(f"{r['dataset']:10s} p={r['p']:3d} k={len(r['selected']):3d} band {r['time']:7.1f}s | recorded "
                  f"{(o or {}).get('time_select', float('nan')):7.1f}s | same selection: {same}", flush=True)
    print(f"wall {time.time() - t0:.0f}s")
