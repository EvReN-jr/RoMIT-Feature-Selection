"""B9 (hakem turu, protokol dışı ek analiz): son tasarımın (R7, sabit boyutlu sınıflar N1, BH q=0.10)
H0_f'ye göre FDR/FWER Monte Carlo çalışması.
  global : bütün öznitelikler bağımsız ve y'den bağımsız (karışık marjinaller: normal, lognormal, üstel, ikili,
           3 düzeyli, düzgün); y 2 veya 3 sınıf. Burada FDR = FWER.
  partial: sinyal + bağımsız gürültü (linear, xor, multiclass, heteroscale aileleri, yeni tohumlar 1000+);
           gürültü sütunları H0_f'yi tam sağlar. V = seçilen gürültü sayısı.
  corrnoise: corrblocks yapısı (4 blok x 10, blok içi korelasyon 0.8) ama y bütün X'ten bağımsız. Blok üyeleri için H0_f
           yanlış ama hiçbiri ilgili değil; ölçülen, ilgisiz ama birbirine bağlı özniteliklerin seçilme oranı.
Çıktı: results/b9_null_mc/<scenario>_<config>_r<rep>.csv (tek satır; global'de gürültü p-değerleri de saklanır).
Kullanım: python b9_null_mc.py --jobs 120 [--reps 1000]"""
import os, sys, time, json, argparse
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mfnull, synth_b  # noqa: E402
from exp_common import Discretizer, set_threads  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "b9_null_mc"); os.makedirs(OUT, exist_ok=True)
GLOBAL = [(p, n, c) for p in (10, 50, 200) for n in (200, 600) for c in (2, 3)]
CORRNOISE = [(50, 600), (200, 600)]
PARTIAL = [("linear", 50, 600), ("xor", 50, 600), ("multiclass", 100, 600), ("heteroscale", 100, 600)]


def global_data(p, n, c, seed):
    rng = np.random.RandomState(seed)
    gens = [lambda: rng.normal(size=n), lambda: rng.lognormal(0, 1, n), lambda: rng.exponential(1, n),
            lambda: rng.randint(0, 2, n).astype(float), lambda: rng.randint(0, 3, n).astype(float), lambda: rng.uniform(size=n)]
    X = np.column_stack([gens[j % 6]() for j in range(p)])
    return X, rng.randint(0, c, n), np.zeros(p)


def one(scen, cfg, r):
    name = f"{scen}_{'_'.join(map(str, cfg))}_r{r}"
    f = os.path.join(OUT, name + ".csv")
    if os.path.exists(f):
        return
    set_threads(1)
    if scen == "global":
        X, y, truth = global_data(*cfg, seed=50000 + r)
    elif scen == "corrnoise":
        p, n = cfg; X, _, _ = synth_b.make("corrblocks", p, 3000 + r, n)
        y = np.random.RandomState(70000 + r).randint(0, 2, n); truth = np.zeros(p)
    else:
        fam, p, n = cfg; X, y, truth = synth_b.make(fam, p, 1000 + r, n)
    m_ = int(0.7 * len(y)); Xtr, ytr = X[:m_], y[:m_]
    Xd = Discretizer().fit(pd.DataFrame(Xtr)).transform(pd.DataFrame(Xtr)).values.astype(float)
    t0 = time.time(); m = mfnull.MuFNull(rule="R7", neigh="N1").fit(Xd, ytr); sec = time.time() - t0
    s = set(map(int, m.support_idx_)); null = np.where(truth == 0)[0]
    V = len(s & set(null.tolist())); R = len(s)
    row = dict(scenario=scen, config="_".join(map(str, cfg)), rep=r, p=X.shape[1], m0=len(null), R=R, V=V,
               FDP=V / R if R else 0.0, any_false=int(V > 0), TP=R - V, n_signal=int(truth.sum()), seconds=sec)
    if scen == "corrnoise":
        row["V_block"] = len([j for j in s if j < 40]); row["V_indep"] = len([j for j in s if j >= 40])
    if scen == "global":
        row["pvalues"] = json.dumps(np.round(m.pvalues_, 5).tolist())
        row["n_perm"] = json.dumps(np.asarray(m.n_perm_).astype(int).tolist())
    pd.DataFrame([row]).to_csv(f, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()
    T = ([("global", c, r) for c in GLOBAL for r in range(a.reps)] + [("partial", c, r) for c in PARTIAL for r in range(a.reps // 2)]
         + [("corrnoise", c, r) for c in CORRNOISE for r in range(a.reps // 2)])
    T.sort(key=lambda t: -(t[1][1] if t[0] == "partial" else t[1][0]))
    Parallel(n_jobs=a.jobs, batch_size=4)(delayed(one)(*t) for t in T)
    print("=== b9 tamam", flush=True)
