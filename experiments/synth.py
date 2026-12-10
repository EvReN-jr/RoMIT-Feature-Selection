"""Synthetic families of Table 3 (second test set: 11 families, 27 tasks per seed, seeds 200-204).

The generators are the ones used in the protocol run of the paper (original code:
paperB/code/b1_dev.py `make`, paperB/code/synth_b.py `make` and `make_b5`), copied here unchanged,
so the tasks are identical to those of the protocol run. The training part is the first 70% of
the rows after the generator's row permutation, as in the protocol run.
An earlier re-implementation of the generators, which rebuilt some label models differently,
is kept in synth_regen.py for reference.
Every task returns (X, y, relevant, independent_noise, family, name).
"""
from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification

FAMILY_NAMES = {"linear": "Linear", "xor": "XOR", "redundant": "Redundant", "sonarlike": "Sonar-like",
                "manyweak": "Many-weak", "multiclass": "Three-class", "noise": "Noise",
                "corrblocks": "Correlated blocks", "heteroscale": "Heteroscale",
                "blocksig": "Block signal", "manyclass": "Many-class"}


# ---------------------------------------------------------------- original generators (unchanged)
def _make_b1(family, p, seed, n=600):
    rng = np.random.RandomState(seed)
    if family == "linear":
        X, y = make_classification(n, p, n_informative=5, n_redundant=0, n_repeated=0, shuffle=False, random_state=seed)
        truth = np.r_[np.ones(5), np.zeros(p - 5)]
    elif family == "xor":
        X = rng.uniform(-1, 1, (n, p)); y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
        flip = rng.rand(n) < 0.1; y[flip] = 1 - y[flip]
        truth = np.r_[np.ones(2), np.zeros(p - 2)]
    elif family == "redundant":
        X, y = make_classification(n, p, n_informative=3, n_redundant=3, n_repeated=0, shuffle=False, random_state=seed)
        truth = np.r_[np.ones(6), np.zeros(p - 6)]
    elif family == "sonarlike":
        X, y = make_classification(200, 60, n_informative=15, n_redundant=0, n_repeated=0, shuffle=False,
                                   class_sep=0.8, random_state=seed)
        truth = np.r_[np.ones(15), np.zeros(45)]
    elif family == "manyweak":
        X, y = make_classification(400, 100, n_informative=20, n_redundant=0, n_repeated=0, shuffle=False,
                                   class_sep=0.6, random_state=seed)
        truth = np.r_[np.ones(20), np.zeros(80)]
    elif family == "multiclass":
        X, y = make_classification(n, p, n_informative=5, n_redundant=0, n_repeated=0, n_classes=3,
                                   n_clusters_per_class=1, shuffle=False, random_state=seed)
        truth = np.r_[np.ones(5), np.zeros(p - 5)]
    elif family == "noise":
        X = rng.normal(size=(n, p)); y = rng.randint(0, 2, n)
        truth = np.zeros(p)
    else:
        raise ValueError(family)
    perm = np.random.RandomState(1000 + seed).permutation(len(y))
    return X[perm], y[perm], truth


def _make_b5(family, p, seed, n):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, p))
    if family == "blocksig":
        Z = rng.normal(size=(n, 4))
        for b in range(4):
            for j in range(5):
                X[:, 5 * b + j] = 0.8 * Z[:, b] + 0.6 * rng.normal(size=n)
        y = (Z[:, 0] - Z[:, 1] + rng.normal(0, 0.7, n) > 0).astype(int)
        truth = np.zeros(p); truth[:10] = 1
    else:
        C = rng.normal(0, 1.5, (6, 3)); y = rng.randint(0, 6, n); Z = C[y] + 0.8 * rng.normal(size=(n, 3))
        for b in range(3):
            for j in range(3):
                X[:, 3 * b + j] = np.sqrt(0.7) * Z[:, b] + np.sqrt(0.3) * rng.normal(size=n)
        truth = np.zeros(p); truth[:9] = 1
    perm = np.random.RandomState(1000 + seed).permutation(n)
    return X[perm], y[perm], truth


def make(family, p, seed, n=600):
    if family in ("blocksig", "manyclass"):
        return _make_b5(family, p, seed, n)
    if family not in ("corrblocks", "heteroscale"):
        return _make_b1(family, p, seed, n)
    rng = np.random.RandomState(seed)
    if family == "corrblocks":
        X = rng.normal(size=(n, p))
        for b in range(4):
            z = rng.normal(size=n)
            for j in range(10):
                X[:, 10 * b + j] = 0.8 * z + 0.6 * rng.normal(size=n)
        inf = [0, 10, 20, 30]
        lin = X[:, inf] @ np.array([1.0, -1.0, 0.8, -0.8])
        y = (lin + rng.normal(0, 0.7, n) > 0).astype(int)
        truth = np.zeros(p); truth[inf] = 1
    else:
        X = rng.normal(size=(n, p))
        X[:, 0] = rng.lognormal(0, 1, n)
        X[:, 1] = rng.exponential(1, n)
        X[:, 2] = rng.randint(0, 2, n)
        X[:, 3] = rng.randint(0, 3, n)
        lin = 0.8 * np.log(X[:, 0]) - 0.8 * (X[:, 1] - 1) + 0.9 * (X[:, 2] - .5) * 2 + 0.6 * (X[:, 3] - 1) + 0.7 * X[:, 4]
        y = (lin + rng.normal(0, 0.8, n) > 0).astype(int)
        truth = np.r_[np.ones(5), np.zeros(p - 5)]
    perm = np.random.RandomState(1000 + seed).permutation(n)
    return X[perm], y[perm], truth


def task_list(seed):
    """synth_b.b5_test_tasks for one seed, in the original order."""
    T = []
    for f in ("linear", "xor", "redundant"):
        T += [(f, p, 600) for p in (10, 50, 200)]
    T += [("sonarlike", 60, 200), ("manyweak", 100, 400)]
    T += [("multiclass", p, 600) for p in (20, 100)]
    T += [("noise", p, n) for p in (10, 50, 200) for n in (200, 600)]
    T += [("corrblocks", p, 600) for p in (50, 200)]
    T += [("heteroscale", p, 600) for p in (20, 100)]
    T += [("blocksig", p, 600) for p in (20, 60)] + [("manyclass", p, 900) for p in (20, 60)]
    return T


# columns that are independent of every other column and of y (for FDP restricted to true H_{0,f})
_N_DEPENDENT = {"corrblocks": 40, "blocksig": 20, "manyclass": 9}


def tasks(seed):
    out = []
    for fam, p, n in task_list(seed):
        X, y, truth = make(fam, p, seed, n)
        p_eff = X.shape[1]
        relevant = np.where(truth == 1)[0].tolist()
        start = _N_DEPENDENT.get(fam, len(relevant))
        indep = list(range(start, p_eff))
        out.append(dict(family=FAMILY_NAMES[fam], name=f"{fam}_p{p_eff}_n{len(y)}", X=X, y=y,
                        relevant=relevant, indep=indep))
    return out


def split(task, seed):
    """Training part as in the protocol run: the first 70% of the (already permuted) rows."""
    n_tr = int(0.7 * len(task["y"]))
    return task["X"][:n_tr], task["y"][:n_tr]


def metrics(selected, task):
    S = set(int(i) for i in selected)
    R = set(task["relevant"])
    p = task["X"].shape[1]
    if not R:
        return dict(n_sel=len(S), fsr=len(S) / p, fdp=np.nan, f1=np.nan, fdp_indep=np.nan, tp=0)
    tp = len(S & R)
    fdp = (len(S) - tp) / len(S) if S else 0.0
    fdp_ind = len(S & set(task["indep"])) / len(S) if S else 0.0
    f1 = 2 * tp / (len(S) + len(R))
    return dict(n_sel=len(S), fsr=np.nan, fdp=fdp, f1=f1, fdp_indep=fdp_ind, tp=tp)
