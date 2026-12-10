"""B5 analizi — ön kayıt (12 Kasım, ikinci tur) ölçütü, mekanik. Çıktı: results/b5_summary.md, b5_choice.json"""
import os, glob, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
D = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(RES, "b5_dev", "*.csv")))
sig, noi = D[D.family != "noise"], D[D.family == "noise"]
rng = np.random.RandomState(0)


def up95(v):
    v = np.asarray(v); return float(np.quantile([rng.choice(v, len(v)).mean() for _ in range(5000)], 0.975))


rows = []
for r in ["N0", "N1", "N2"]:
    c1 = True; fsr_max = up_max = fdp_max = 0
    for k in range(5):
        n = noi[(noi.rule == r) & (noi.null_seed == k)]; s = sig[(sig.rule == r) & (sig.null_seed == k)]
        fs = n.groupby("seed").FSR.mean().values; f_m, f_u = fs.mean(), up95(fs); fd = s.FDP.mean()
        fsr_max, up_max, fdp_max = max(fsr_max, f_m), max(up_max, f_u), max(fdp_max, fd)
        c1 &= bool(f_m <= 0.05 and f_u <= 0.07 and fd <= 0.10)
    worst = noi[noi.rule == r].groupby(["p", "n", "seed"]).FSR.mean().max()
    c2 = bool(worst <= 0.10)
    s = sig[sig.rule == r]
    sets = s.groupby(["family", "p", "n", "seed"]).sel.apply(lambda v: [set(json.loads(x)) for x in v])
    jac = np.mean([np.mean([len(a & b) / max(1, len(a | b)) for i, a in enumerate(L) for b in L[i + 1:]]) for L in sets])
    rows.append(dict(rule=r, crit1=c1, crit2=c2, FSR_max_seed=fsr_max, up95_max=up_max, FDP_max_seed=fdp_max, worst_noise_FSR=worst,
                     F1=s.F1.mean(), Jaccard=jac, sec_median=D[D.rule == r].seconds.median()))
T = pd.DataFrame(rows)
ok = T[T.crit1 & T.crit2].sort_values("F1", ascending=False)
choice = None
if len(ok):
    top = ok.iloc[0]; tied = ok[ok.F1 >= top.F1 - 0.01]
    choice = tied.sort_values(["Jaccard", "sec_median"], ascending=[False, True]).iloc[0].rule if len(tied) > 1 else top.rule
fam = sig.pivot_table(index="rule", columns="family", values="F1"); fdp = sig.pivot_table(index="rule", columns="family", values="FDP")
neg = sig.pivot_table(index="rule", columns="family", values="mu_neg_frac")
json.dump(dict(choice=choice), open(os.path.join(RES, "b5_choice.json"), "w"))
open(os.path.join(RES, "b5_summary.md"), "w").write(
    "# B5 özeti (ikinci tur, geliştirme seti)\n\n" + T.round(4).to_markdown(index=False) + f"\n\n**Seçilen:** {choice}\n\n## F1 (aile)\n\n"
    + fam.round(3).to_markdown() + "\n\n## FDP (aile)\n\n" + fdp.round(3).to_markdown() + "\n\n## Bilgili özniteliklerde μ̂≤0 oranı\n\n" + neg.round(3).to_markdown() + "\n")
print(T.round(4).to_string()); print("seçilen:", choice); print(fam.round(3).to_string())
