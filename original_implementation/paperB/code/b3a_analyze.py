# -*- coding: utf-8 -*-
"""B3a analizi — ön kayıt (00_onkayit.md, 12 Kasım 2026) karar kuralları H4a–c, mekanik.
Girdi: results/b3a_real/*_f*_{metrics,selection}.csv + R2/results/variants_real_full (ALL, μF+null2).
Çıktı: results/b3a_summary.md, results/b3a_stats.json
"""
import os, sys, glob, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "R2", "code"))
from exp_common import RESULTS as R2RES, PRETTY, MAIN9, HIGHDIM, nogueira  # noqa: E402
from stats_utils import wilcoxon_p, nb_corrected_t, bh, bayes_signed_rank, friedman_iman_davenport  # noqa: E402

NEIGH = os.environ.get("NEIGH", "N0"); SUF = "" if NEIGH == "N0" else "_" + NEIGH  # ikinci tur: seçilen komşuluk
RES = os.path.join(HERE, "..", "results"); IN = os.path.join(RES, "b3a_real" + SUF)
M = "muF+R7"; R0 = "CASPER-muF+null2"; CLASSIC = ["ANOVA", "MI", "LASSO", "RF", "ReliefF", "mRMR"]


def favg(df):  # kat başına 7 sınıflandırıcı ortalaması (HYBRID hariç), %
    return df[df.Classifier != "HYBRID"].groupby(["Dataset", "Fold", "Method"], as_index=False).ACCU.mean().assign(ACCU=lambda d: d.ACCU * 100)


A = favg(pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(IN, "*_metrics.csv"))))
S = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(IN, "*_selection.csv")))
done = A[A.Method == M].groupby("Dataset").Fold.nunique()
dsets = [d for d in MAIN9 + HIGHDIM if done.get(d, 0) == 10]  # yalnız 10 katı tamamlanan veri
ref = []
for ds in dsets:
    v = pd.read_csv(os.path.join(R2RES, "variants_real_full", f"{ds}_metrics.csv"))
    v = v[v.Method.isin(["ALL", R0])]
    ref.append(favg(v))
A = pd.concat([A] + ref)
W = A.pivot_table(index=["Dataset", "Fold"], columns="Method", values="ACCU")
SM = S[S.Method == M].set_index(["Dataset", "Fold"])
S0 = pd.concat(pd.read_csv(os.path.join(R2RES, "variants_real_full", f"{ds}_selection.csv")).query("Method == @R0") for ds in dsets).set_index(["Dataset", "Fold"])

rows = []
for ds in dsets:
    w = W.xs(ds); sm = SM.xs(ds); p = int(sm.p.iloc[0])
    sets = [set(json.loads(x)) for x in sm.Features]; cols_all = sorted(set().union(*sets)) if any(sets) else []
    r = {"Veri": PRETTY[ds], "p": p, "katlar": len(w), "K": sm.K.mean(), "K/p": sm.K.mean() / p, "boş": int((sm.K == 0).sum()),
         "K null2": S0.xs(ds).K.mean(), "ALL": w["ALL"].mean(), "R7": w[M].mean(), "null2": w[R0].mean(),
         "Random@K": w["Random@" + M].mean()}
    for c in CLASSIC:
        r[c] = w[c].mean()
    idx = {f: i for i, f in enumerate(cols_all)}
    r["Nogueira"] = nogueira([[idx[f] for f in s] for s in sets], max(p, 1)) if cols_all else np.nan
    r["sn (ort.)"] = sm.Seconds.mean()
    rows.append(r)
T = pd.DataFrame(rows)

# H4a
d_rand = T.R7 - T["Random@K"]
h4a_p = wilcoxon_p(d_rand.values); h4a = bool(h4a_p < 0.05 and np.median(d_rand) > 0)
# H4b
h4b = {}
for c in ("RF", "ReliefF", "mRMR"):
    pw, pr, pl = bayes_signed_rank(T.R7.values, T[c].values, rope=1.0)
    verdict = "geçer" if pw + pr >= 0.95 else ("kalır" if pl > 0.5 else "belirsiz")
    h4b[c] = dict(P_R7=pw, P_rope=pr, P_rakip=pl, karar=verdict, ort_fark=float((T.R7 - T[c]).mean()))
# H4c
h4c = {}
for ds in ("sonar", "ozone", "hillvalley", "philippine"):
    t = T[T.Veri == PRETTY[ds]]
    if t.empty:
        continue
    t = t.iloc[0]
    h4c[ds] = dict(Kp=float(t["K/p"]), kayip_R7=float(t.ALL - t.R7), kayip_null2=float(t.ALL - t.null2),
                   gecer=bool(t["K/p"] > 0.10 and (t.ALL - t.R7) < (t.ALL - t.null2)))
# ikincil: NB + BH (R7 vs her biri), Friedman
nb = []
for ds in dsets:
    w = W.xs(ds)
    for c in ["ALL", R0, "Random@" + M] + CLASSIC:
        d = (w[M] - w[c]).dropna().values
        nb.append(dict(Dataset=PRETTY[ds], vs=c, fark=d.mean(), p_NB=nb_corrected_t(d)[1]))
NB = pd.DataFrame(nb); NB["q_BH"] = bh(NB.p_NB.values)
fr = friedman_iman_davenport(T[["R7", "null2", "RF", "ReliefF", "mRMR", "ANOVA", "MI", "LASSO"]].values)

stats = dict(veri_sayisi=len(dsets), eksik_kat={d: int(10 - done.get(d, 0)) for d in MAIN9 + HIGHDIM if done.get(d, 0) < 10},
             H4a=dict(p=h4a_p, medyan_fark=float(np.median(d_rand)), gecer=h4a), H4b=h4b, H4c=h4c,
             friedman=dict(mean_ranks=dict(zip(["R7", "null2", "RF", "ReliefF", "mRMR", "ANOVA", "MI", "LASSO"], map(float, fr["mean_ranks"]))),
                           p_ID=float(fr["p_ID"]), CD=float(fr["CD"])))
T.to_csv(os.path.join(RES, "b3a_table" + SUF + ".csv"), index=False)
json.dump(stats, open(os.path.join(RES, "b3a_stats" + SUF + ".json"), "w"), indent=1, ensure_ascii=False, default=float)
with open(os.path.join(RES, "b3a_summary" + SUF + ".md"), "w") as f:
    f.write("# B3a özeti (ön kayıt 12 Kasım 2026)\n\n" + T.round(3).to_markdown(index=False) + "\n\n")
    f.write("## Kararlar\n\n```json\n" + json.dumps({k: stats[k] for k in ("H4a", "H4b", "H4c", "eksik_kat")}, indent=1, ensure_ascii=False, default=float) + "\n```\n\n")
    f.write("## Nadeau–Bengio (R7 − rakip), BH\n\n" + NB.round(4).to_markdown(index=False) + "\n")
print(T.round(2).to_string()); print(json.dumps({k: stats[k] for k in ("H4a", "H4b", "H4c")}, indent=1, ensure_ascii=False, default=float))
