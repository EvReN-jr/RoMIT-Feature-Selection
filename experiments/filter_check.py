"""E1 (ONKAYIT_kucuk.md): can a permutation of a column change the decision of the correlation filter?

For every dataset and training fold, winsorise as in FoldPreprocessor, and for every column kept by the filter draw
999 permutations and record the largest |Pearson rho| between the permuted column and every other column.
Usage: python filter_check.py DATADIR OUT_JSONL DATASET [DATASET ...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    from sklearn.model_selection import RepeatedStratifiedKFold
    from run_real_competitors import FoldPreprocessor, load
    datadir, out = sys.argv[1], sys.argv[2]
    R = 999
    with open(out, "a") as fh:
        for name in sys.argv[3:]:
            X, y = load(datadir, name)
            folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(X, y))
            for fold, (tr, _) in enumerate(folds):
                Xtr = X.iloc[tr]
                pre = FoldPreprocessor().fit(Xtr)
                W = pre._clip(Xtr).values.astype(float)
                kept = [i for i, c in enumerate(Xtr.columns) if c not in pre.drop]
                sd = W.std(0)
                Z = np.where(sd > 0, (W - W.mean(0)) / np.where(sd > 0, sd, 1), 0.0)
                n = Z.shape[0]
                rng = np.random.default_rng([42, fold])
                worst, over = 0.0, 0
                for f in kept:
                    if sd[f] == 0:
                        continue
                    others = np.delete(Z, f, axis=1)
                    P = np.stack([Z[rng.permutation(n), f] for _ in range(R)], axis=1)   # n x R
                    rho = np.abs(others.T @ P) / n                                         # (p-1) x R
                    mx = rho.max(0)
                    worst = max(worst, float(mx.max()))
                    over += int((mx > 0.98).sum())
                rec = dict(dataset=name, fold=fold, n=n, p=W.shape[1], kept=len(kept), perms=R * len(kept),
                           max_abs_rho=worst, n_over_098=over)
                fh.write(json.dumps(rec) + "\n")
                print(rec, flush=True)
