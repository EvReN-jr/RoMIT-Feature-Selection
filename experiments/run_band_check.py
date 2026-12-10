"""Band engine on the 135 protocol tasks: same selections as the direct engine? how fast?
Also stores the per-feature exceedance sequences, used to estimate adaptive allocation savings.

Usage: python run_band_check.py OUT_JSONL [--jobs K] [--engine band|direct]
"""
import argparse
import json
import os
import sys
import time

from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(__file__))


def one(seed, idx, engine):
    os.environ["NUMBA_NUM_THREADS"] = "1"
    import numpy as np
    from romit import RoMIT
    from synth import split, tasks
    t = tasks(seed)[idx]
    X, y = split(t, seed)
    t0 = time.time()
    sel = RoMIT(random_state=seed, h=20, engine=engine).fit(X, y)
    dt = time.time() - t0
    s = sel.select(q=0.10, h=10)
    return dict(seed=seed, name=t["name"], family=t["family"], p=X.shape[1], engine=engine, time=dt,
                selected=[int(v) for v in s], mu=np.round(sel.mu_, 12).tolist(),
                n_perm=[int(v) for v in sel.n_perm_],
                exc=["".join("1" if e else "0" for e in ex) for ex in sel.exc_])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--engine", default="band")
    a = ap.parse_args()
    from synth import task_list
    work = [(s, i) for s in (200, 201, 202, 203, 204) for i in range(len(task_list(s)))]
    work.sort(key=lambda w: -task_list(w[0])[w[1]][1] * task_list(w[0])[w[1]][2])   # largest first
    t0 = time.time()
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one)(s, i, a.engine) for s, i in work)
    with open(a.out, "w") as fh:
        for r in res:
            fh.write(json.dumps(r) + "\n")
    print(f"done {len(res)} tasks, wall {time.time() - t0:.0f}s, sum of task times {sum(r['time'] for r in res):.0f}s")
