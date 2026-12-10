"""RoMIT against CASPER-t on the second synthetic test set.

Compares the two selectors in two respects:
  * the score  (rough membership on fixed-size neighbourhoods vs dependency degree at one
    tolerance threshold), judged by the AUC of the ranking against the relevant features and
    by F1 of the top-K features at RoMIT's own subset size K;
  * the rule   (per-feature permutation test + Benjamini-Hochberg vs the quartile/t rule),
    judged by FSR on noise-only tasks, FDP and F1 of the returned subsets.

Usage: python compare_casper_synthetic.py RESULTS_DIR OUT_JSONL
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
try:
    from casper import CasperT  # noqa: E402
except ImportError:
    sys.exit("CASPER-t is not installed: install the package 'casper' from "
             "https://github.com/EvReN-jr/CASPER-t-Feature-Selection")
from synth import metrics, split, tasks  # noqa: E402

RES, OUT = sys.argv[1], sys.argv[2]
SEEDS = [int(v) for v in os.environ.get("SEEDS", "200,201,202,203,204").split(",")]

romit = {}
for line in open(os.path.join(RES, "synthetic", "romit_default.jsonl")):
    r = json.loads(line)
    sel = [x for x in r["results"] if x["h"] == 10 and abs(x["q"] - 0.10) < 1e-9 and x["correction"] == "bh"][0]
    romit[(r["seed"], r["name"])] = (np.array(r["mu"]), sel["selected"])

done = set()
if os.path.exists(OUT):
    done = {(r["seed"], r["name"]) for r in map(json.loads, open(OUT))}


def auc(score, rel, p):
    y = np.zeros(p, int)
    y[list(rel)] = 1
    return float(roc_auc_score(y, score)) if 0 < y.sum() < p else float("nan")


for seed in SEEDS:
    for t in tasks(seed):
        if (seed, t["name"]) in done:
            continue
        X, y = split(t, seed)
        p = X.shape[1]
        t0 = time.time()
        cs = CasperT(random_state=42).fit(np.asarray(X, float), np.asarray(y))
        tc = time.time() - t0
        mu, rsel = romit[(seed, t["name"])]
        K = len(rsel)
        dg = np.asarray(cs.delta_gamma_)
        top_c = list(np.argsort(-dg, kind="stable")[:K]) if K else []
        top_r = list(np.argsort(-mu, kind="stable")[:K]) if K else []
        rec = dict(seed=seed, family=t["family"], name=t["name"], p=p, K_romit=K,
                   K_casper=int(cs.support_.sum()), eps_star=float(cs.eps_star_), time_casper=tc,
                   auc_romit=auc(mu, t["relevant"], p), auc_casper=auc(dg, t["relevant"], p),
                   casper=metrics(list(np.nonzero(cs.support_)[0]), t), romit=metrics(rsel, t),
                   casper_topK=metrics(top_c, t), romit_topK=metrics(top_r, t))
        with open(OUT, "a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        print(seed, t["name"], K, rec["K_casper"], f"{rec['auc_romit']:.3f} {rec['auc_casper']:.3f}", flush=True)
