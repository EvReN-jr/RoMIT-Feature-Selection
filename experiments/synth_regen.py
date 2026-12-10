"""Synthetic families of Table 3 (second test set: 11 families, 27 tasks per seed).

The generators follow the descriptions in the paper. They are a re-implementation, so
individual tasks differ from those of the original runs while the designs are the same.
Every task returns (X, y, relevant, independent_noise, family, name).
"""
from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification


def _mc(seed, n, p, inf, **kw):
    X, y = make_classification(n_samples=n, n_features=p, n_informative=inf, n_redundant=kw.pop("red", 0),
                               n_repeated=0, shuffle=False, random_state=seed, **kw)
    return X, y


def _shuffle_cols(rng, X, relevant, indep):
    p = X.shape[1]
    perm = rng.permutation(p)
    inv = np.argsort(perm)
    return X[:, perm], sorted(inv[list(relevant)].tolist()), sorted(inv[list(indep)].tolist())


def tasks(seed):
    out = []
    rng = np.random.default_rng(seed)

    def add(fam, name, X, y, relevant, indep):
        Xs, rel, ind = _shuffle_cols(rng, X, relevant, indep)
        out.append(dict(family=fam, name=name, X=Xs, y=y, relevant=rel, indep=ind))

    s = seed * 100
    for p in (10, 50, 200):                                   # Linear
        X, y = _mc(s + p, 600, p, 5, flip_y=0.01, class_sep=1.0)
        add("Linear", f"linear_p{p}", X, y, range(5), range(5, p))
    for p in (10, 50, 200):                                   # XOR
        X = rng.uniform(-1, 1, size=(600, p))
        y = (X[:, 0] * X[:, 1] > 0).astype(int)
        flip = rng.random(600) < 0.10
        y[flip] = 1 - y[flip]
        add("XOR", f"xor_p{p}", X, y, [0, 1], range(2, p))
    for p in (10, 50, 200):                                   # Redundant
        X, y = _mc(s + 7 + p, 600, p, 3, red=3)
        add("Redundant", f"red_p{p}", X, y, range(6), range(6, p))
    X, y = _mc(s + 11, 200, 60, 15, class_sep=0.8)            # Sonar-like
    add("Sonar-like", "sonar_like", X, y, range(15), range(15, 60))
    X, y = _mc(s + 13, 400, 100, 20, class_sep=0.6)           # Many-weak
    add("Many-weak", "many_weak", X, y, range(20), range(20, 100))
    for p in (20, 100):                                       # Three-class
        X, y = _mc(s + 17 + p, 600, p, 5, n_classes=3, n_clusters_per_class=1)
        add("Three-class", f"three_p{p}", X, y, range(5), range(5, p))
    for p in (10, 50, 200):                                   # Noise
        for n in (200, 600):
            X = rng.normal(size=(n, p))
            y = rng.integers(0, 2, n)
            add("Noise", f"noise_p{p}_n{n}", X, y, [], range(p))
    for p in (50, 200):                                       # Correlated blocks
        n = 600
        F = rng.normal(size=(n, 4))
        blocks = np.repeat(F, 10, axis=1) * 0.8 + 0.6 * rng.normal(size=(n, 40))
        X = np.c_[blocks, rng.normal(size=(n, p - 40))]
        gen = [0, 10, 20, 30]
        eta = 1.2 * X[:, gen].sum(1)
        y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
        add("Correlated blocks", f"cb_p{p}", X, y, gen, range(40, p))
    for p in (20, 100):                                       # Heteroscale
        n = 600
        Z = np.c_[rng.lognormal(0, 1, n), rng.exponential(1, n), rng.integers(0, 2, n),
                  rng.integers(0, 3, n), rng.normal(size=n)]
        Zs = (Z - Z.mean(0)) / Z.std(0)
        eta = Zs @ np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
        X = np.c_[Z, rng.normal(size=(n, p - 5))]
        add("Heteroscale", f"het_p{p}", X, y, range(5), range(5, p))
    for p in (20, 60):                                        # Block signal
        n = 600
        F = rng.normal(size=(n, 4))
        X = np.c_[np.repeat(F, 5, axis=1) * 0.8 + 0.6 * rng.normal(size=(n, 20)), rng.normal(size=(n, p - 20))]
        y = (F[:, 0] + F[:, 1] + 0.5 * rng.normal(size=n) > 0).astype(int)
        add("Block signal", f"block_p{p}", X, y, range(10), range(20, p))
    for p in (20, 60):                                        # Many-class
        n = 900
        F = rng.normal(size=(n, 3))
        X = np.c_[np.repeat(F, 3, axis=1) + 0.5 * rng.normal(size=(n, 9)), rng.normal(size=(n, p - 9))]
        t = np.digitize(F[:, 1] + F[:, 2], np.quantile(F[:, 1] + F[:, 2], [1 / 3, 2 / 3]))
        y = 3 * (F[:, 0] > 0).astype(int) + t
        add("Many-class", f"six_p{p}", X, y, range(9), range(9, p))
    return out


def split(task, seed):
    """Stratified 70/30 split; selection uses the training part only."""
    from sklearn.model_selection import train_test_split
    tr, _ = train_test_split(np.arange(len(task["y"])), train_size=0.7, stratify=task["y"], random_state=seed)
    return task["X"][tr], task["y"][tr]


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
