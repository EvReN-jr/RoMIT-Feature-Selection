"""B1 — null kuralı geliştirme deneyi (ön kayıt §2–§4). YALNIZ sentetik geliştirme seti (tohumlar 0–4).
Çıktı: paperB/results/b1_dev/<task>.csv (görev başına; yarıda kalırsa kaldığı yerden devam eder)."""
import os, sys, time, json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.datasets import make_classification

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mfnull  # noqa: E402  (R2/code yolunu da ekler)
from exp_common import Discretizer, set_threads  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "b1_dev"); os.makedirs(OUT, exist_ok=True)
RULES = ["R0", "R1", "R2", "R3", "R4"]


def make(family, p, seed, n=600):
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


def tasks(seeds=range(5)):
    T = []
    for s in seeds:
        for f in ("linear", "xor", "redundant"):
            T += [(f, p, 600, s) for p in (10, 50, 200)]
        T += [("sonarlike", 60, 200, s), ("manyweak", 100, 400, s)]
        T += [("multiclass", p, 600, s) for p in (20, 100)]
        T += [("noise", p, n, s) for p in (10, 50, 200) for n in (200, 600)]
    return T


def one(family, p, n, seed, rules=RULES, outdir=OUT):
    name = f"{family}_p{p}_n{n}_s{seed}"
    f = os.path.join(outdir, name + ".csv")
    if os.path.exists(f):
        return
    set_threads(1)
    X, y, truth = make(family, p, seed, n)
    tr = np.arange(int(0.7 * len(y)))
    Xtr = pd.DataFrame(X[tr]); ytr = y[tr]
    Xd = Discretizer().fit(Xtr).transform(Xtr).values.astype(float)
    t_true = set(np.where(truth == 1)[0]); rows = []
    for r in rules:
        t0 = time.time(); m = mfnull.MuFNull(rule=r).fit(Xd, ytr); sec = time.time() - t0
        s = set(map(int, m.support_idx_)); tp = len(s & t_true)
        prec = tp / len(s) if s else np.nan; rec = tp / len(t_true) if t_true else np.nan
        rows.append(dict(family=family, p=p, n=n, seed=seed, rule=r, K=len(s), TP=tp, FP=len(s) - tp,
                         precision=prec, recall=rec, F1=(0.0 if tp == 0 else 2 * prec * rec / (prec + rec)) if t_true else np.nan,
                         FDP=(len(s) - tp) / len(s) if s else 0.0, FSR=(len(s) - tp) / (p - len(t_true)),
                         no_signal=bool(m.no_signal_), seconds=sec, sel=json.dumps(sorted(s))))
    pd.DataFrame(rows).to_csv(f, index=False)
    print("ok", name, flush=True)


if __name__ == "__main__":
    T = tasks()
    T.sort(key=lambda t: -t[1] * t[2])  # pahalılar önce
    Parallel(n_jobs=int(os.environ.get("NJOBS", 14)))(delayed(one)(*t) for t in T)
    D = pd.concat(pd.read_csv(os.path.join(OUT, x)) for x in os.listdir(OUT))
    D.to_csv(os.path.join(OUT, "..", "b1_dev_all.csv"), index=False)
