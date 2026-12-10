"""Recent selectors on the sixteen binary datasets, with the folds, preprocessing and
classifiers of the paper (Section 5.6): 2 x stratified 5-fold CV (seed 42), winsorisation
and correlation filter fitted on the training fold, selection on a stratified subsample of
at most 3000 training objects, seven classifiers trained on at most 4000 objects, a fold
without selection scored by the majority class of the training fold.

Usage: [FOLDS=0,1,2,3,4] [METHODS=ALL,GrootCV] python run_real_competitors.py DATADIR OUTDIR DATASET [DATASET ...]
DATADIR holds <name>.parquet files with a label column (see LABELS).
"""
import glob
import json
import os
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from sklearn import svm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(__file__))
from competitors import METHODS  # noqa: E402
from romit.selector import stratified_subsample  # noqa: E402

warnings.filterwarnings("ignore")
LABELS = ["target", "Result_of_Treatment", "status", "Risk_Class"]
EXCLUDE = ["id", "ID", "Unnamed: 0", "index", "patient_id", "name"]
SCALED = ("GBC", "SVC", "LOGREG", "LDA")
FULL_FOLD = ("RoMIT", "CASPER-t")


def load(datadir, name):
    df = pd.read_parquet(os.path.join(datadir, f"{name}.parquet"))
    df = df.drop(columns=[c for c in EXCLUDE if c in df.columns])
    lab = [c for c in LABELS if c in df.columns][0]
    y = pd.factorize(df.pop(lab), sort=True)[0]
    return df.astype(float), y


class FoldPreprocessor:
    """Winsorisation at 1.5 IQR and |rho| > 0.98 filter, fitted on the training fold."""

    def fit(self, X, iqr=1.5, corr=0.98, min_unique=11):
        self.cont = [c for c in X.columns if X[c].nunique() >= min_unique]
        self.bounds = {}
        for c in self.cont:
            q1, q3 = X[c].quantile(0.25), X[c].quantile(0.75)
            self.bounds[c] = (q1 - iqr * (q3 - q1), q3 + iqr * (q3 - q1))
        Xw = self._clip(X)
        cm = Xw.corr().abs().values
        cols, var = list(X.columns), Xw.var().values
        drop = set()
        for j in range(len(cols)):
            for i in range(j):
                if cm[i, j] > corr and cols[i] not in drop and cols[j] not in drop:
                    drop.add(cols[j] if var[j] <= var[i] else cols[i])
        self.drop = sorted(drop)
        return self

    def _clip(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds.items():
            X[c] = X[c].clip(lo, hi)
        return X

    def transform(self, X):
        return self._clip(X).drop(columns=self.drop)


def models(ytr, seed=42):
    neg, pos = np.sum(ytr == 0), np.sum(ytr == 1)
    return {
        "GBC": GradientBoostingClassifier(random_state=seed),
        "GNB": GaussianNB(),
        "LDA": LinearDiscriminantAnalysis(),
        "LOGREG": LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced"),
        "RFC": RandomForestClassifier(random_state=seed, class_weight="balanced", n_jobs=1),
        "SVC": svm.SVC(kernel="rbf", C=1.0, random_state=seed, class_weight="balanced"),
        "XGBC": XGBClassifier(eval_metric="logloss", verbosity=0, random_state=seed, n_jobs=1,
                              scale_pos_weight=(neg / pos) if pos else 1),
    }


def evaluate(Xtr, Xte, ytr, yte, cols):
    """Mean accuracy (%) of the seven classifiers; majority class if nothing is selected."""
    if len(cols) == 0:
        maj = np.bincount(ytr).argmax()
        return 100 * np.mean(yte == maj)
    A, B = Xtr[:, cols], Xte[:, cols]
    idx = stratified_subsample(ytr, 4000, 42)
    A, ya = A[idx], ytr[idx]
    sc = MinMaxScaler().fit(A)
    As, Bs = sc.transform(A), sc.transform(B)
    accs = []
    for name, m in models(ya).items():
        tr, te = (As, Bs) if name in SCALED else (A, B)
        m.fit(tr, ya)
        accs.append(np.mean(m.predict(te) == yte))
    return 100 * float(np.mean(accs))


if __name__ == "__main__":
    datadir, outdir, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    methods = os.environ.get("METHODS", "ALL,MVR knockoff,GrootCV,Powershap,Leshy,Boruta").split(",")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"real_competitors{os.environ.get('OUTTAG', '')}.jsonl")
    done = set()
    for f in glob.glob(os.path.join(outdir, "real_competitors*.jsonl")):
        done |= {(r["dataset"], r["fold"], r["method"]) for r in map(json.loads, open(f))}
    for name in names:
        X, y = load(datadir, name)
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
        keep = [int(v) for v in os.environ.get("FOLDS", "0,1,2,3,4,5,6,7,8,9").split(",")]
        for fold, (tr, te) in enumerate(cv.split(X, y)):
            if fold not in keep:
                continue
            pre = FoldPreprocessor().fit(X.iloc[tr])
            Xtr = pre.transform(X.iloc[tr]).values
            Xte = pre.transform(X.iloc[te]).values
            ytr, yte = y[tr], y[te]
            sub = stratified_subsample(ytr, 3000, 42)
            for m in methods:
                if (name, fold, m) in done:
                    continue
                t0 = time.time()
                err = None
                try:
                    if m == "ALL":
                        cols = list(range(Xtr.shape[1]))
                    elif m in FULL_FOLD:
                        # RoMIT and CASPER-t fit their Jenks codes on the whole training fold
                        # and draw their own stratified subsample of at most 3000 objects.
                        cols = sorted(int(i) for i in METHODS[m](Xtr, ytr, 42 + fold))
                    else:
                        cols = sorted(int(i) for i in METHODS[m](Xtr[sub], ytr[sub], 42 + fold))
                except Exception as e:
                    cols, err = [], repr(e)[:300]
                    traceback.print_exc()
                tsel = time.time() - t0
                acc = evaluate(Xtr, Xte, ytr, yte, cols)
                rec = dict(dataset=name, fold=fold, method=m, p=Xtr.shape[1], k=len(cols), acc=acc,
                           time_select=tsel, error=err, selected=cols)
                with open(out, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(name, fold, m, f"k={len(cols)} acc={acc:.2f} t={tsel:.1f}s", err or "", flush=True)
