"""E2 (ONKAYIT_kucuk.md): re-evaluate the recorded real-data selections with accuracy and balanced accuracy.

Usage: python run_balanced.py DATADIR OUT_JSONL DATASET
Reads every record of results/real/*.jsonl for DATASET, rebuilds the fold, evaluates the same columns with the
seven classifiers and writes accuracy (check against the record) and balanced accuracy.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def evaluate_both(Xtr, Xte, ytr, yte, cols):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import MinMaxScaler
    from romit.selector import stratified_subsample
    from run_real_competitors import SCALED, models
    if len(cols) == 0:
        maj = np.bincount(ytr).argmax()
        pred = np.full(len(yte), maj)
        return 100 * np.mean(yte == pred), 100 * balanced_accuracy_score(yte, pred)
    A, B = Xtr[:, cols], Xte[:, cols]
    idx = stratified_subsample(ytr, 4000, 42)
    A, ya = A[idx], ytr[idx]
    sc = MinMaxScaler().fit(A)
    As, Bs = sc.transform(A), sc.transform(B)
    acc, bal = [], []
    for name, m in models(ya).items():
        tr, te = (As, Bs) if name in SCALED else (A, B)
        m.fit(tr, ya)
        pr = m.predict(te)
        acc.append(np.mean(pr == yte))
        bal.append(balanced_accuracy_score(yte, pr))
    return 100 * float(np.mean(acc)), 100 * float(np.mean(bal))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    from sklearn.model_selection import RepeatedStratifiedKFold
    from run_real_competitors import FoldPreprocessor, load
    datadir, out, name = sys.argv[1], sys.argv[2], sys.argv[3]
    recs = {}
    for f in sorted(glob.glob(os.path.join(HERE, "..", "results", "real", "*.jsonl"))):
        for r in map(json.loads, open(f)):
            if r["dataset"] == name and not r.get("error"):
                recs[(r["fold"], r["method"])] = r
    X, y = load(datadir, name)
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42).split(X, y))
    with open(out, "w") as fh:
        for fold, (tr, te) in enumerate(folds):
            pre = FoldPreprocessor().fit(X.iloc[tr])
            Xtr, Xte = pre.transform(X.iloc[tr]).values, pre.transform(X.iloc[te]).values
            for (f, m), r in sorted(recs.items()):
                if f != fold:
                    continue
                acc, bal = evaluate_both(Xtr, Xte, y[tr], y[te], r["selected"])
                fh.write(json.dumps(dict(dataset=name, fold=fold, method=m, k=len(r["selected"]), acc=acc, bal=bal,
                                         acc_recorded=r["acc"])) + "\n")
                print(name, fold, m, f"{acc:.2f} ({r['acc']:.2f}) bal {bal:.2f}", flush=True)
