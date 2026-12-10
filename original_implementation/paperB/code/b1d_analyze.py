"""Büyük-n kontrolü analizi (ön kayıt 10 Kasım): m=3000 seçimi tam veriye (m=5600) karşı ortalama Jaccard ≥ 0,80
ve |F1 farkı| ≤ 0,05 ise varsayılan korunur. Çıktı: results/b1d_summary.md"""
import os, glob, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
D = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(RES, "b1d_largen", "*.csv")))
D["S"] = D.sel.apply(lambda s: set(json.loads(s)))
full = D[D.m == 5600].set_index(["family", "seed"])
rows = []
for m in sorted(D.m.unique()):
    for _, r in D[D.m == m].iterrows():
        f = full.loc[(r.family, r.seed)]
        u = r.S | f.S
        rows.append(dict(m=m, family=r.family, seed=r.seed, K=r.K, F1=r.F1, seconds=r.seconds,
                         Jaccard_vs_full=len(r.S & f.S) / len(u) if u else 1.0, dF1=r.F1 - f.F1))
T = pd.DataFrame(rows)
S = T.groupby("m").agg(Jaccard=("Jaccard_vs_full", "mean"), dF1=("dF1", "mean"), absdF1_max=("dF1", lambda v: v.abs().max()),
                       F1=("F1", "mean"), K=("K", "mean"), sec=("seconds", "median"), n=("K", "size"))
r3 = S.loc[3000] if 3000 in S.index else None
ok = None if r3 is None else bool(r3.Jaccard >= 0.80 and abs(r3.dF1) <= 0.05)
with open(os.path.join(RES, "b1d_summary.md"), "w") as fh:
    fh.write("# Büyük-n kontrolü (n=8000, eğitim 5600)\n\n" + S.round(3).to_markdown() + "\n\n" + T.round(3).to_markdown(index=False)
             + f"\n\n**Ölçüt (m=3000):** {'sağlandı, varsayılan korunur' if ok else ('sağlanmadı' if ok is not None else 'eksik')}\n")
print(S.round(3).to_string()); print("ölçüt:", ok)
