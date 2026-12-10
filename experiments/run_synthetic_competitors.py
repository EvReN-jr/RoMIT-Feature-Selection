"""Recent selectors on the second synthetic test set (seeds 200-204).

Usage: python run_synthetic_competitors.py OUTDIR [METHOD ...]
"""
import glob
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(__file__))
from competitors import METHODS  # noqa: E402
from synth import metrics, split, tasks  # noqa: E402

if __name__ == "__main__":
    outdir = sys.argv[1]
    methods = sys.argv[2:] or list(METHODS)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"competitors{os.environ.get('OUTTAG', '')}.jsonl")
    done = set()
    for f in glob.glob(os.path.join(outdir, "competitors*.jsonl")):
        done |= {(r["seed"], r["name"], r["method"]) for r in map(json.loads, open(f))}
    for seed in [int(v) for v in os.environ.get("SEEDS", "200,201,202,203,204").split(",")]:
        for t in tasks(seed):
            X, y = split(t, seed)
            for m in methods:
                if (seed, t["name"], m) in done:
                    continue
                t0 = time.time()
                try:
                    s = [int(i) for i in METHODS[m](X, y, seed)]
                    err = None
                except Exception as e:  # recorded, counted as an empty selection
                    s, err = [], repr(e)[:300]
                    traceback.print_exc()
                rec = dict(seed=seed, family=t["family"], name=t["name"], method=m, time=time.time() - t0,
                           selected=s, error=err, **metrics(s, t))
                with open(out, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(m, seed, t["name"], f"{rec['time']:.1f}s", rec["n_sel"], err or "", flush=True)
