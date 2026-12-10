"""Recent subset-producing feature selectors used for comparison (analysis outside the protocol).

All wrappers take a training matrix X (n x p), labels y and a seed, and return the
indices of the selected features. Settings were fixed before any result was seen and
follow the package defaults unless stated.

* Powershap (Verhaeghe et al., ECML PKDD 2022): power-calculated Shapley test against a
  random uniform feature; LightGBM model, automatic mode.
* shap-select (Kraev et al., 2024) was tried and dropped: its logistic regression on
  validation-set Shapley values separated the classes perfectly on the synthetic tasks
  and returned undefined standard errors, so it selected nothing.
* GrootCV (ARFS package, Bury 2023): all-relevant selection with shadow features and
  cross-validated LightGBM Shapley importances (5 folds x 5 repetitions).
* Leshy (ARFS package): Boruta-type all-relevant selection with Shapley importances.
* MVR knockoffs (Spector and Janson, Ann. Statist. 2022): Gaussian model-X knockoffs that
  minimise reconstructability, lasso coefficient-difference statistic, target FDR 0.10;
  offset 0 (as for the knockoffs of the paper) and offset 1 (knockoff+).
* Boruta (Kursa and Rudnicki 2010): as in the paper, for reference.
* CASPER-t (the implementation in ``casper/``, also at
  https://github.com/EvReN-jr/CASPER-t-Feature-Selection): package defaults.
"""
from __future__ import annotations

import importlib.util
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def _df(X):
    return pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])


def _idx(names):
    return sorted(int(str(c)[1:]) for c in names)


def _lgbm(seed, n_classes, n_estimators=250):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=n_estimators, random_state=seed, verbose=-1, n_jobs=1)


def powershap_select(X, y, seed=0):
    from powershap import PowerShap
    n_classes = len(np.unique(y))
    sel = PowerShap(model=_lgbm(seed, n_classes), automatic=True, stratify=True,
                    show_progress=False, verbose=False)
    sel.fit(_df(X), y)
    return list(np.nonzero(sel._get_support_mask())[0])


def shapselect_select(X, y, seed=0):
    from shap_select import shap_select
    from sklearn.model_selection import train_test_split
    n_classes = len(np.unique(y))
    Xd = _df(X)
    tr, va = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed)
    model = _lgbm(seed, n_classes).fit(Xd.iloc[tr], y[tr])
    vdf = Xd.iloc[va].copy()
    vdf["target"] = y[va]
    task = "binary" if n_classes == 2 else "multiclass"
    res = shap_select(model, vdf, "target", feature_names=list(Xd.columns), task=task, threshold=0.05)
    col = [c for c in res.columns if "selected" in c.lower()][0]
    name = [c for c in res.columns if "feature" in c.lower()][0]
    chosen = res.loc[res[col] == 1, name].tolist()
    return _idx(chosen)


def grootcv_select(X, y, seed=0):
    from arfs.feature_selection import GrootCV
    n_classes = len(np.unique(y))
    obj = "binary" if n_classes == 2 else "multiclass"
    params = {"random_state": seed, "verbose": -1, "num_threads": 1}
    if n_classes > 2:
        params["num_class"] = n_classes
    sel = GrootCV(objective=obj, cutoff=1, n_folds=5, n_iter=5, silent=True, lgbm_params=params)
    sel.fit(_df(X), pd.Series(y))
    return _idx(sel.selected_features_)


def leshy_select(X, y, seed=0):
    from arfs.feature_selection import Leshy
    n_classes = len(np.unique(y))
    est = _lgbm(seed, n_classes, n_estimators=100)
    sel = Leshy(est, n_estimators=100, importance="shap", max_iter=50, random_state=seed, verbose=0)
    sel.fit(_df(X), pd.Series(y))
    return _idx(sel.selected_features_)


def _knockoff_threshold(W, q, offset):
    ts = np.sort(np.abs(W[W != 0]))
    for t in ts:
        if (offset + np.sum(W <= -t)) / max(1, np.sum(W >= t)) <= q:
            return t
    return np.inf


def mvr_knockoff_select(X, y, seed=0, q=0.10, offset=0):
    from knockpy import KnockoffFilter
    np.random.seed(seed)
    Xs = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    kf = KnockoffFilter(ksampler="gaussian", fstat="lasso", knockoff_kwargs={"method": "mvr"})
    kf.forward(X=Xs, y=y.astype(float), fdr=q, shrinkage="ledoitwolf")
    W = np.asarray(kf.W)
    t = _knockoff_threshold(W, q, offset)
    return list(np.nonzero(W >= t)[0])


def boruta_select(X, y, seed=0, max_iter=50, max_depth=5):
    from boruta import BorutaPy
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(max_depth=max_depth, class_weight="balanced", n_jobs=1, random_state=seed)
    b = BorutaPy(rf, n_estimators="auto", max_iter=max_iter, random_state=seed, verbose=0)
    b.fit(X, y)
    return list(np.nonzero(b.support_)[0])


def casper_select(X, y, seed=0):
    """CASPER-t, package defaults: kappa=1.5, N=30, Jenks k<=7, GVF 0.80, m=3000."""
    from casper import CasperT
    sel = CasperT(random_state=42).fit(np.asarray(X, float), np.asarray(y))
    return list(np.nonzero(sel.support_)[0])


def romit_select(X, y, seed=0):
    """RoMIT with the defaults of the paper (S, N=30, h=10, R_max=999, q=0.10, m=3000)."""
    from romit import RoMIT
    sel = RoMIT(random_state=seed).fit(np.asarray(X, float), np.asarray(y))
    return list(sel.select())


METHODS = {
    "RoMIT": romit_select,
    "CASPER-t": casper_select,
    "Powershap": powershap_select,
    "GrootCV": grootcv_select,
    "Leshy": leshy_select,
    "MVR knockoff": mvr_knockoff_select,
    "MVR knockoff+": lambda X, y, seed=0: mvr_knockoff_select(X, y, seed, offset=1),
    "Boruta": boruta_select,
    # sensitivity of Boruta to its settings (rev9 review, M6)
    "Boruta-100": lambda X, y, seed=0: boruta_select(X, y, seed, max_iter=100),
    "Boruta-100-full": lambda X, y, seed=0: boruta_select(X, y, seed, max_iter=100, max_depth=None),
}

if importlib.util.find_spec("casper") is None:
    # without the package every CASPER-t run would be recorded as an empty selection
    del METHODS["CASPER-t"]
    print("note: package 'casper' is not installed, CASPER-t is skipped", file=sys.stderr)
