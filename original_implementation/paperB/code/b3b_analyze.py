# -*- coding: utf-8 -*-
"""B3b analizi — ön kayıt (12 Kasım 2026) H4a-mc, H4b-mc. Çıktı: results/b3b_summary.md, b3b_stats.json"""
import os, sys, glob, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "R2", "code"))
from exp_common import nogueira  # noqa: E402
from stats_utils import wilcoxon_p, nb_corrected_t, bh, bayes_signed_rank  # noqa: E402
NEIGH = os.environ.get("NEIGH", "N0"); SUF = "" if NEIGH == "N0" else "_" + NEIGH  # ikinci tur: seçilen komşuluk
RES = os.path.join(HERE, "..", "results"); IN = os.path.join(RES, "b3b_multiclass" + SUF)
M = "muF+R7"; CLASSIC = ["ANOVA", "MI", "LASSO", "RF", "ReliefF", "mRMR"]
ORDER = ["vehicle", "segment", "satimage", "waveform", "mfeat10", "usps10"]
PRETTY = {"vehicle": "Vehicle", "segment": "Segment", "satimage": "Satimage", "waveform": "Waveform", "mfeat10": "MFeat-10", "usps10": "USPS-10"}
A = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(IN, "*_metrics.csv")))
A = A[A.Classifier != "HYBRID"].groupby(["Dataset", "Fold", "Method"], as_index=False)[["ACCU", "F1_S"]].mean()
A[["ACCU", "F1_S"]] *= 100
S = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(IN, "*_selection.csv")))
W = A.pivot_table(index=["Dataset", "Fold"], columns="Method", values="ACCU")
dsets = [d for d in ORDER if d in set(A.Dataset)]
rows, nb = [], []
for ds in dsets:
    w = W.xs(ds); sm = S[(S.Dataset == ds) & (S.Method == M)]; p = int(sm.p.iloc[0])
    sets = [set(json.loads(x)) for x in sm.Features]; allc = sorted(set().union(*sets)); ix = {c: i for i, c in enumerate(allc)}
    r = {"Veri": PRETTY[ds], "p": p, "katlar": len(w), "K": sm.K.mean(), "K/p": sm.K.mean() / p, "boş": int((sm.K == 0).sum()),
         "ALL": w["ALL"].mean(), "R7": w[M].mean(), "Random@K": w["Random@" + M].mean()}
    for c in CLASSIC: r[c] = w[c].mean()
    r["Nogueira"] = nogueira([[ix[c] for c in s] for s in sets], p) if allc else np.nan
    r["sn"] = sm.Seconds.mean(); rows.append(r)
    for c in ["ALL", "Random@" + M] + CLASSIC:
        d = (w[M] - w[c]).dropna().values; nb.append(dict(Veri=PRETTY[ds], vs=c, fark=d.mean(), p_NB=nb_corrected_t(d)[1]))
T = pd.DataFrame(rows); NB = pd.DataFrame(nb); NB["q_BH"] = bh(NB.p_NB.values)
d = T.R7 - T["Random@K"]; pw = wilcoxon_p(d.values)
st = dict(H4a_mc=dict(p=pw, medyan=float(np.median(d)), gecer=bool(pw < 0.05 and np.median(d) > 0)), H4b_mc={})
for c in ("RF", "ReliefF", "mRMR"):
    a, r_, b = bayes_signed_rank(T.R7.values, T[c].values, rope=1.0)
    st["H4b_mc"][c] = dict(P_R7=a, P_rope=r_, P_rakip=b, karar="geçer" if a + r_ >= 0.95 else ("kalır" if b > 0.5 else "belirsiz"), ort_fark=float((T.R7 - T[c]).mean()))
T.to_csv(os.path.join(RES, "b3b_table" + SUF + ".csv"), index=False); NB.to_csv(os.path.join(RES, "b3b_nb" + SUF + ".csv"), index=False)
json.dump(st, open(os.path.join(RES, "b3b_stats" + SUF + ".json"), "w"), indent=1, ensure_ascii=False, default=float)
open(os.path.join(RES, "b3b_summary" + SUF + ".md"), "w").write("# B3b özeti\n\n" + T.round(3).to_markdown(index=False) + "\n\n```json\n" + json.dumps(st, indent=1, ensure_ascii=False, default=float) + "\n```\n\n" + NB.round(4).to_markdown(index=False) + "\n")
print(T.round(2).to_string()); print(json.dumps(st, indent=1, ensure_ascii=False, default=float))
