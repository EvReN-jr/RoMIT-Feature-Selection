"""RoMIT on the second synthetic test set (seeds 200-204) with sensitivity variants.

Usage: [SEEDS=200,201] [FAMILIES=Noise,Linear] python run_synthetic_romit.py CONFIG OUTDIR
CONFIG: default (h drawn up to 20, so h in {5,10,20} and q in {0.05,0.10,0.20} are exact),
        S_small, S_large, S_single, grouped.
"""
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from romit import RoMIT  # noqa: E402
from synth import metrics, split, tasks  # noqa: E402

CONFIGS = {
    "default": dict(h=20),
    "S_small": dict(scales=(0.02, 0.05, 0.10)),
    "S_large": dict(scales=(0.10, 0.20, 0.30)),
    "S_single": dict(scales=(0.10,)),
    "grouped": dict(grouped=True),
}

if __name__ == "__main__":
    cfg, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    tag = os.environ.get("OUTTAG", "")
    out = os.path.join(outdir, f"romit_{cfg}{tag}.jsonl")
    done = set()
    for f in glob.glob(os.path.join(outdir, f"romit_{cfg}*.jsonl")):
        done |= {(r["seed"], r["name"]) for r in map(json.loads, open(f))}
    seeds = [int(v) for v in os.environ.get("SEEDS", "200,201,202,203,204").split(",")]
    fams = os.environ.get("FAMILIES")
    fams = set(fams.split(",")) if fams else None
    for seed in seeds:
        for t in tasks(seed):
            if (seed, t["name"]) in done or (fams and t["family"] not in fams):
                continue
            X, y = split(t, seed)
            t0 = time.time()
            sel = RoMIT(random_state=seed, **CONFIGS[cfg]).fit(X, y)
            dt = time.time() - t0
            rows = []
            hs = (5, 10, 20) if cfg == "default" else (10,)
            qs = (0.05, 0.10, 0.20) if cfg == "default" else (0.10,)
            for h in hs:
                for q in qs:
                    s = sel.select(q=q, h=h)
                    rows.append(dict(h=h, q=q, correction="bh", selected=s.tolist(), **metrics(s, t)))
                s = sel.select(q=0.10, h=h, correction="by")
                rows.append(dict(h=h, q=0.10, correction="by", selected=s.tolist(), **metrics(s, t)))
            rec = dict(seed=seed, family=t["family"], name=t["name"], p=X.shape[1], time=dt,
                       n_perm=int(sel.n_perm_.sum()), mu=sel.mu_.round(6).tolist(),
                       relevant=t["relevant"], conditioned=sel.conditioned_on_.tolist(), results=rows)
            with open(out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(cfg, seed, t["name"], f"{dt:.1f}s", flush=True)
