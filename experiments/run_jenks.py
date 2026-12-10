"""E3 (ONKAYIT_kucuk.md): RoMIT under three Jenks codings on the 135 protocol tasks of one seed.

Usage: python run_jenks.py VARIANT SEED OUT_JSONL   (VARIANT in gvf070, gvf090, k5)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
VARIANTS = {"gvf070": dict(target_gvf=0.70), "gvf090": dict(target_gvf=0.90), "k5": dict(max_bins=5)}

if __name__ == "__main__":
    import numpy as np
    from romit import RoMIT
    from synth import metrics, split, tasks
    var, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    done = set()
    if os.path.exists(out):
        done = {r["name"] for r in map(json.loads, open(out))}
    for t in tasks(seed):
        if t["name"] in done:
            continue
        X, y = split(t, seed)
        t0 = time.time()
        sel = RoMIT(random_state=seed, **VARIANTS[var]).fit(X, y)
        s = [int(v) for v in sel.select(q=0.10, h=10)]
        rec = dict(variant=var, seed=seed, family=t["family"], name=t["name"], p=X.shape[1], time=time.time() - t0,
                   mean_k=float(np.mean(sel.k_)), selected=s, relevant=[int(v) for v in t["relevant"]],
                   **metrics(s, t))
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(seed, t["name"], len(s), flush=True)
