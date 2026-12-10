# -*- coding: utf-8 -*-
"""
Varyant kıyası özetleri (DENEY V1 sentetik + V2 gerçek) → results/tables/T_var_*.md + variants_stats.json
  T_var_real_own      : her veri setinde kendi-K doğruluğu (sınıfl. ort.) + K/p — ALL, CASPER-t, μ, μF, F, μF+null, μF+null2
  T_var_real_matched  : CASPER-t'nin K'sında eşlenik doğruluk farkı (yalnız sıralama kalitesi) + NB p
  T_var_real_random   : kendi K'sında Rastgele@K'ya göre fark (kardinalite ötesi katkı) + NB p
  T_var_real_vsALL    : μF+null2 ve CASPER-t'nin ALL'a göre farkı (doğruluk / K/p) — önerilen yöntemin bedeli
  T_var_runtime       : medyan süre
  T_var_synth         : sentetik — sıralama AUC, F1, K (aile × yöntem)
Veri setleri arası: Wilcoxon (veri seti ortalamaları), kazanç/eşitlik/kayıp (±0.5 puan).
"""
import os, json, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from exp_common import RESULTS, PRETTY, MAIN9, HIGHDIM
from stats_utils import nb_corrected_t, bh

TAB = os.path.join(RESULTS, "tables"); os.makedirs(TAB, exist_ok=True)
ORDER = ["CASPER-t", "CASPER-mu", "CASPER-muF", "CASPER-F", "CASPER-muF+null", "CASPER-muF+null2"]


def md(df, name, ff=".2f"):
    open(os.path.join(TAB, name + ".md"), "w").write(df.to_markdown(index=False, floatfmt=ff))


def load(exp="variants_real"):
    M, S = [], []
    for ds in MAIN9 + HIGHDIM:
        f = os.path.join(RESULTS, exp, f"{ds}_metrics.csv")
        if os.path.exists(f):
            M.append(pd.read_csv(f)); S.append(pd.read_csv(os.path.join(RESULTS, exp, f"{ds}_selection.csv")))
    M, S = pd.concat(M), pd.concat(S)
    F = M[M.Classifier != "HYBRID"].groupby(["Dataset", "Fold", "Method", "Kind"], as_index=False)[["ACCU", "F1_S", "AUC", "K"]].mean()
    F[["ACCU", "F1_S", "AUC"]] *= 100
    return F, S


def wtl(d, tol=0.5):
    d = np.asarray(d); return f"{(d > tol).sum()}/{(np.abs(d) <= tol).sum()}/{(d < -tol).sum()}"


def wil(d):
    d = np.asarray(d); d = d[np.abs(d) > 1e-12]
    return np.nan if len(d) < 5 else wilcoxon(d).pvalue


def real():
    F, S = load()
    dsets = [d for d in MAIN9 + HIGHDIM if d in set(F.Dataset)]
    meths = [m for m in ORDER if m in set(F.Method)]
    own = F[F.Kind.isin(["own", "all"])].pivot_table(index="Dataset", columns="Method", values="ACCU")
    kp = S.assign(Kp=S.K / S.p).pivot_table(index="Dataset", columns="Method", values="Kp")
    out = {}
    # --- kendi K
    rows = []
    for ds in dsets:
        r = {"Veri": PRETTY.get(ds, ds), "p": int(S[S.Dataset == ds].p.iloc[0]), "ALL": own.loc[ds, "ALL"]}
        for m in meths:
            r[m.replace("CASPER-", "")] = own.loc[ds].get(m, np.nan)
            r["K/p " + m.replace("CASPER-", "")] = kp.loc[ds].get(m, np.nan) * 100
        rows.append(r)
    T = pd.DataFrame(rows)
    acc_cols = ["ALL"] + [m.replace("CASPER-", "") for m in meths]
    rk = T[acc_cols].rank(axis=1, ascending=False)
    T.loc[len(T)] = {"Veri": "Ortalama sıra", **rk.mean().to_dict()}
    md(T, "T_var_real_own")
    # --- eşlenik (CASPER-t K'sı)
    mt = F[F.Kind == "matched"]
    ref = mt[mt.Method == "CASPER-t"].set_index(["Dataset", "Fold"]).ACCU
    rows, ps = [], {}
    for m in [x for x in meths if x != "CASPER-t" and "null" not in x]:
        a = mt[mt.Method == m].set_index(["Dataset", "Fold"]).ACCU
        d = (a - ref.reindex(a.index)).dropna()
        per = d.groupby(level=0).mean()
        for ds, dd in d.groupby(level=0):
            ps[(m, ds)] = (per[ds], nb_corrected_t(dd.values)[1])
        rows.append({"Varyant": m, "ort. Δ": per.mean(), "medyan Δ": per.median(), "K/E/K (±0.5)": wtl(per),
                     "Wilcoxon p (veri)": wil(per), "n veri": len(per)})
    md(pd.DataFrame(rows), "T_var_real_matched", ".3f")
    det = pd.DataFrame([{"Varyant": m, "Veri": PRETTY.get(ds, ds), "Δ (puan)": v[0], "p_NB": v[1]} for (m, ds), v in ps.items()])
    if len(det):
        det["q_BH"] = bh(det.p_NB.values)
        md(det, "T_var_real_matched_detail", ".3f")
    # --- rastgele@kendi K
    rd = F[F.Kind == "random"]
    rows = []
    for m in meths:
        a = F[(F.Kind == "own") & (F.Method == m)].set_index(["Dataset", "Fold"]).ACCU
        b = rd[rd.Method == "Random@" + m].set_index(["Dataset", "Fold"]).ACCU
        d = (a - b.reindex(a.index)).dropna(); per = d.groupby(level=0).mean()
        sig = sum(1 for ds, dd in d.groupby(level=0) if nb_corrected_t(dd.values)[1] < 0.05 and dd.mean() > 0)
        rows.append({"Varyant": m, "ort. Δ vs Rastgele@K": per.mean(), "en kötü": per.min(), "pozitif veri": f"{(per > 0).sum()}/{len(per)}",
                     "NB-anlamlı kazanç (veri)": sig, "Wilcoxon p": wil(per)})
    md(pd.DataFrame(rows), "T_var_real_random", ".3f")
    # --- ALL'a göre bedel
    rows = []
    for m in meths:
        a = F[(F.Kind == "own") & (F.Method == m)].set_index(["Dataset", "Fold"]).ACCU
        b = F[F.Method == "ALL"].set_index(["Dataset", "Fold"]).ACCU
        d = (a - b.reindex(a.index)).dropna(); per = d.groupby(level=0).mean()
        sigl = sum(1 for ds, dd in d.groupby(level=0) if nb_corrected_t(dd.values)[1] < 0.05 and dd.mean() < 0)
        rows.append({"Varyant": m, "ort. ΔAcc vs ALL": per.mean(), "medyan": per.median(), "en kötü": per.min(),
                     "ort. K/p (%)": kp[m].reindex(per.index).mean() * 100, "NB-anlamlı kayıp (veri)": sigl, "n veri": len(per)})
    md(pd.DataFrame(rows), "T_var_real_vsALL", ".3f")
    # --- önerilen vs orijinal (kendi K'ları)
    a = own["CASPER-muF+null2"] if "CASPER-muF+null2" in own else None
    if a is not None:
        d = (a - own["CASPER-t"]).dropna()
        out["null2_vs_t_own"] = dict(mean=d.mean(), wtl=wtl(d), wilcoxon=wil(d), n=len(d),
                                     Kp_null2=float(kp["CASPER-muF+null2"].mean()), Kp_t=float(kp["CASPER-t"].mean()))
    # --- süre
    R = S.groupby(["Method"]).Seconds.median().reindex(meths).reset_index()
    R2 = S.pivot_table(index="Dataset", columns="Method", values="Seconds", aggfunc="median").reindex(columns=meths)
    R2.index = [PRETTY.get(i, i) for i in R2.index]
    md(R, "T_var_runtime", ".3f"); md(R2.reset_index().rename(columns={"index": "Veri"}), "T_var_runtime_by_dataset", ".2f")
    json.dump(out, open(os.path.join(TAB, "variants_stats.json"), "w"), indent=1, default=float)
    return T


def synth():
    f = os.path.join(RESULTS, "variants", "synthetic_variants.csv")
    if not os.path.exists(f):
        return
    D = pd.read_csv(f)
    g = D.groupby(["method"]).agg(AUC=("AUC", "mean"), F1=("F1", "mean"), K=("K", "mean"), prec=("precision", "mean"),
                                  rec=("recall", "mean"), acc_RF=("acc_RF", "mean"), sec=("seconds", "median")).reset_index()
    md(g.sort_values("F1", ascending=False), "T_var_synth", ".3f")
    for met in ("AUC", "F1"):
        p = D.pivot_table(index="method", columns=["family"], values=met, aggfunc="mean")
        md(p.reset_index(), f"T_var_synth_{met}_by_family", ".3f")
        p = D.pivot_table(index="method", columns=["p"], values=met, aggfunc="mean")
        md(p.reset_index(), f"T_var_synth_{met}_by_p", ".3f")
    f2 = os.path.join(RESULTS, "variants", "null_rules_synth.csv")
    if os.path.exists(f2):
        N = pd.read_csv(f2)
        md(N.groupby(["rule", "family"]).agg(F1=("F1", "mean"), K=("K", "mean"), prec=("precision", "mean"),
                                             rec=("recall", "mean"), sec=("seconds", "median")).reset_index(), "T_var_null_rules", ".3f")


if __name__ == "__main__":
    real(); print("real ok")
    synth(); print("synth ok")
