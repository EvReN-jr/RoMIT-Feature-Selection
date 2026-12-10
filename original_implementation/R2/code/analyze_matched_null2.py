# -*- coding: utf-8 -*-
"""
EK DENEY analizi — ön kayıtlı ölçüt (00_kararlar.md, 9 Kasım 2026 ~13:30).
Girdi: results/matched_null2/*_metrics.csv (klasikler, eşlenik K) + results/<src>/*_metrics.csv (μF+null2 kendi K'sı, ALL, Rastgele@null2).
Çıktı: results/tables/T_mn2_*.md ve mn2_stats.json
"""
import os, json, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from exp_common import RESULTS, PRETTY, HIGHDIM
from stats_utils import nb_corrected_t, bh, bayes_signed_rank

SRC = sys.argv[1] if len(sys.argv) > 1 else "variants_real_full"
TAB = os.path.join(RESULTS, "tables"); os.makedirs(TAB, exist_ok=True)
M0 = "CASPER-muF+null2"
CLASSIC = ["ANOVA", "MI", "LASSO", "RF", "ReliefF", "mRMR"]


def md(df, name, ff=".3f"):
    open(os.path.join(TAB, name + ".md"), "w").write(df.to_markdown(index=False, floatfmt=ff))


def favg(M):
    return M[M.Classifier != "HYBRID"].groupby(["Dataset", "Fold", "Method", "Kind"], as_index=False).ACCU.mean().assign(ACCU=lambda d: d.ACCU * 100)


A, V, CHK = [], [], []
for ds in HIGHDIM:
    f = os.path.join(RESULTS, "matched_null2", f"{ds}_metrics.csv")
    if not os.path.exists(f):
        continue
    A.append(favg(pd.read_csv(f)))
    V.append(favg(pd.read_csv(os.path.join(RESULTS, SRC, f"{ds}_metrics.csv"))))
    CHK.append(pd.read_csv(os.path.join(RESULTS, "matched_null2", f"{ds}_selection.csv")))
A, V, CHK = pd.concat(A), pd.concat(V), pd.concat(CHK)
dsets = [d for d in HIGHDIM if d in set(A.Dataset)]

# --- doğrulama: yeniden değerlendirilen μF+null2 = kayıtlı
own = V[(V.Method == M0) & (V.Kind == "own")].set_index(["Dataset", "Fold"]).ACCU
rec = A[(A.Method == M0) & (A.Kind == "recheck")].set_index(["Dataset", "Fold"]).ACCU
chk = dict(max_abs_diff=float((rec - own.reindex(rec.index)).abs().max()), p_same=int(CHK.p_same.min()),
           feats_present=int(CHK.feats_present.min()), K_same=int(CHK.K_same.min()), n_folds=int(len(rec)))

# --- veri × yöntem tablosu
allv = V[V.Method == "ALL"].set_index(["Dataset", "Fold"]).ACCU
rnd = V[(V.Method == "Random@" + M0)].set_index(["Dataset", "Fold"]).ACCU
K = CHK[CHK.Method == M0].groupby("Dataset").K.mean()
P = CHK[CHK.Method == M0].groupby("Dataset").p.first()
rows, comp = [], []
for ds in dsets:
    o = own.xs(ds)
    r = {"Veri": PRETTY[ds], "p": int(P[ds]), "K (ort.)": K[ds], "ALL": allv.xs(ds).mean(), "μF+null2": o.mean()}
    for m in CLASSIC:
        a = A[(A.Dataset == ds) & (A.Method == m) & (A.Kind == "matched_null2")].set_index("Fold").ACCU
        r[m] = a.mean()
        d = (o - a.reindex(o.index)).dropna()
        comp.append(dict(Dataset=ds, Method=m, delta=d.mean(), p_NB=nb_corrected_t(d.values)[1]))
    r["Rastgele"] = rnd.xs(ds).mean()
    rows.append(r)
T = pd.DataFrame(rows)
rk = T[["μF+null2"] + CLASSIC + ["Rastgele"]].rank(axis=1, ascending=False)
T.loc[len(T)] = {"Veri": "Ortalama sıra", **rk.mean().to_dict()}
md(T, "T_mn2_acc", ".2f")

C = pd.DataFrame(comp); C["q_BH"] = bh(C.p_NB.values)
Cw = C.pivot(index="Dataset", columns="Method", values="delta").reindex(dsets)[CLASSIC]
Cq = C.pivot(index="Dataset", columns="Method", values="q_BH").reindex(dsets)[CLASSIC]
det = C.assign(Veri=C.Dataset.map(PRETTY))[["Veri", "Method", "delta", "p_NB", "q_BH"]]
md(det, "T_mn2_detail", ".4f")

# --- veri setleri arası (ön kayıtlı karar kuralı)
summ = []
for m in CLASSIC:
    d = Cw[m].values
    wp = wilcoxon(d).pvalue if np.any(np.abs(d) > 1e-12) else np.nan
    a = T.iloc[:-1]["μF+null2"].values; b = T.iloc[:-1][m].values
    pb = bayes_signed_rank(a, b, rope=1.0)
    if d.mean() > 0 and wp < 0.05 and pb[0] >= 0.95:
        verdict = "üstün"
    elif (d.mean() < 0 and wp < 0.05) or pb[2] >= 0.95:
        verdict = "geride"
    else:
        verdict = "rekabetçi / ayrışmıyor"
    summ.append({"Yöntem": m, "ort. Δ (null2−yöntem)": d.mean(), "ortanca Δ": np.median(d), "K/E/K (±0,5)": f"{(d>0.5).sum()}/{(abs(d)<=0.5).sum()}/{(d<-0.5).sum()}",
                 "Wilcoxon p": wp, "P(null2 iyi)": pb[0], "P(ROPE)": pb[1], "P(yöntem iyi)": pb[2], "Karar (ön kayıtlı kural)": verdict})
S = pd.DataFrame(summ); md(S, "T_mn2_summary", ".3f")

# --- tek veri iddiası: bütün klasiklere karşı q_BH<0,05
single = {PRETTY[ds]: bool((Cq.loc[ds] < 0.05).all() and (Cw.loc[ds] > 0).all()) for ds in dsets}
# --- ikincil: en iyi klasiğe göre
best = pd.DataFrame({"Veri": [PRETTY[d] for d in dsets], "en iyi klasik": [Cw.loc[d].idxmin() for d in dsets],
                     "null2 − en iyi klasik": [Cw.loc[d].min() for d in dsets]})
md(best, "T_mn2_best", ".2f")
json.dump(dict(check=chk, single_dataset_claim=single, n_datasets=len(dsets)), open(os.path.join(TAB, "mn2_stats.json"), "w"), indent=1, default=float)
print(T.to_string(index=False, float_format="%.2f")); print(); print(S.to_string(index=False, float_format="%.3f")); print()
print(best.to_string(index=False, float_format="%.2f")); print("tek veri iddiası:", single); print("doğrulama:", chk)
