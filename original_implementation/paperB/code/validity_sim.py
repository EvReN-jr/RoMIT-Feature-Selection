"""Tek öznitelik geçerliliği (betimsel; ön kayıt 12 Kasım). Her tekrarda bir gürültü sütununun kodları rastgele
yeniden düzenlenir (H0_f kesin doğru), R=99 permütasyonla p hesaplanır.
(a) yarıçaplar gözlenen veriden (uygulamadaki gibi); (b) yarıçaplar f'nin düzeninden bağımsız referanstan:
D_{-f} + E|c_f| (yuvarlanmış). Çıktı: results/validity_sim.csv"""
import os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import synth_b, mfnull  # noqa: E402
from exp_common import Discretizer, set_threads  # noqa: E402

def rep(fam, p, n, seed, r):
    set_threads(1)
    X, y, truth = synth_b.make(fam, p, seed, n); m = int(.7 * len(y)); ys = y[:m]
    Xd = Discretizer().fit(pd.DataFrame(X[:m])).transform(pd.DataFrame(X[:m])).values.astype(float)
    i = int(np.where(truth == 0)[0][0]); rng = np.random.RandomState(10000 + r)
    codes = Xd[:, i].copy(); M = Xd.copy(); M[:, i] = rng.permutation(codes)
    same = ys[:, None] == ys[None, :]
    E = mfnull._Engine(M); b = E.base(same); f = E.feature_eval(i, same, b)
    d = np.array([f(rng.permutation(codes)) for _ in range(99)]); pa = (1 + (d <= 0).sum()) / 100
    Dm = E.D - np.abs(M[:, i][:, None] - M[:, i][None, :]); ref = np.round(Dm + np.abs(codes[:, None] - codes[None, :]).mean())
    E.scales = mfnull.filtration_scales(ref); b2 = E.base(same); f2 = E.feature_eval(i, same, b2)
    d2 = np.array([f2(rng.permutation(codes)) for _ in range(99)]); pb = (1 + (d2 <= 0).sum()) / 100
    return dict(family=fam, p=p, seed=seed, rep=r, p_observed_radii=pa, p_reference_radii=pb)

if __name__ == "__main__":
    T = [(f, p, n, s, r) for (f, p, n) in (("linear", 50, 600), ("multiclass", 100, 600), ("sonarlike", 60, 200))
         for s in (100, 101) for r in range(100)]
    out = Parallel(n_jobs=int(os.environ.get("NJOBS", 10)))(delayed(rep)(*t) for t in T)
    pd.DataFrame(out).to_csv(os.path.join(HERE, "..", "results", "validity_sim.csv"), index=False)
    print("tamam", flush=True)
