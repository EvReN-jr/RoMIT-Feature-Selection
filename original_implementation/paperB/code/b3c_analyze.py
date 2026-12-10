# -*- coding: utf-8 -*-
"""B3c analizi (ön kayıt 12 Kasım 2026; betimsel). Çıktı: results/b3c_summary.md"""
import os, sys, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "R2", "code"))
from stats_utils import nb_corrected_t, bh  # noqa: E402
NEIGH = os.environ.get("NEIGH", "N0"); SUF = "" if NEIGH == "N0" else "_" + NEIGH  # ikinci tur: seçilen komşuluk
RES = os.path.join(HERE, "..", "results"); IN = os.path.join(RES, "b3c" + SUF)
out = ["# B3c özeti\n"]
mf = glob.glob(os.path.join(IN, "mixed_*.csv"))
if mf:
    D = pd.concat(pd.read_csv(f) for f in mf); D = D[D.Classifier != "HYBRID"]
    A = D.groupby(["Dataset", "Fold", "Method"], as_index=False).ACCU.mean(); A["ACCU"] *= 100
    W = A.pivot_table(index=["Dataset", "Fold"], columns="Method", values="ACCU")
    K = D[D.Method == "muF+R7"].groupby(["Dataset", "Fold"]).K.first().groupby("Dataset").mean()
    P = D.groupby("Dataset").p.first()
    rows, nb = [], []
    for ds in W.index.get_level_values(0).unique():
        w = W.xs(ds); r = {"Veri": ds, "p": int(P[ds]), "K": K[ds], "K/p": K[ds] / P[ds]}
        for c in ["ALL", "muF+R7", "Random@muF+R7", "MI", "RF", "mRMR"]: r[c] = w[c].mean()
        rows.append(r)
        for c in ["ALL", "Random@muF+R7", "MI", "RF", "mRMR"]:
            d = (w["muF+R7"] - w[c]).dropna().values; nb.append(dict(Veri=ds, vs=c, fark=d.mean(), p_NB=nb_corrected_t(d)[1]))
    NB = pd.DataFrame(nb); NB["q_BH"] = bh(NB.p_NB.values)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "b3c_mixed_table" + SUF + ".csv"), index=False); NB.to_csv(os.path.join(RES, "b3c_mixed_nb" + SUF + ".csv"), index=False)
    out += ["## Karışık tip\n", pd.DataFrame(rows).round(3).to_markdown(index=False), "\n", NB.round(4).to_markdown(index=False), "\n"]
nf = glob.glob(os.path.join(IN, "noise_*.csv"))
if nf:
    D = pd.concat(pd.read_csv(f) for f in nf); D = D[D.Classifier != "HYBRID"]
    G = D.groupby(["Dataset", "Fold", "Method", "flip"], as_index=False).agg(ACCU=("ACCU", "mean"), K=("K", "first"), J=("Jaccard_vs_clean", "first"))
    G["ACCU"] *= 100
    T = G.groupby(["Method", "flip"]).agg(ACCU=("ACCU", "mean"), K=("K", "mean"), Jaccard=("J", "mean")).reset_index()
    Kd = G[G.Method == "muF+R7"].groupby(["Dataset", "flip"]).K.mean().unstack()
    T.to_csv(os.path.join(RES, "b3c_noise_table" + SUF + ".csv"), index=False)
    out += ["## Etiket gürültüsü (6 veri ortalaması)\n", T.round(3).to_markdown(index=False), "\n", "### R7 K, veri × gürültü\n", Kd.round(2).to_markdown(), "\n",
            f"Beklenti (i) K artmamalı: %20'de K ≤ %0'da K olan veri sayısı = {int((Kd[0.2] <= Kd[0.0]).sum())}/{len(Kd)}\n"]
open(os.path.join(RES, "b3c_summary" + SUF + ".md"), "w").write("\n".join(out)); print("\n".join(out))
