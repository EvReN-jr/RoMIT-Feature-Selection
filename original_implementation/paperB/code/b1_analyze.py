"""B1 analizi — ön kayıt §3 seçim ölçütünü mekanik olarak uygular (sonuçlar görülmeden yazıldı).
1) H1: saf gürültüde FSR ortalaması ≤ 0.05 ve tohum-bootstrap %95 üst sınır ≤ 0.07
2) H3: sinyal ailelerinde ortalama FDP ≤ 0.10
3) kalanlar: sinyal ailelerinde en yüksek ortalama F1; 4) F1 farkı ≤ 0.01 ise medyan süresi düşük olan.
Çıktı: paperB/results/b1_summary.md
"""
import os, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
files = glob.glob(os.path.join(RES, "b1_dev", "*.csv")) + glob.glob(os.path.join(RES, "b1_dev_new", "*.csv"))
D = pd.concat(pd.read_csv(f) for f in files)
D.to_csv(os.path.join(RES, "b1_dev_all.csv"), index=False)
noise = D[D.family == "noise"]; sig = D[D.family != "noise"]
rng = np.random.RandomState(0)


def boot_upper(df):
    per_seed = df.groupby("seed").FSR.mean().values
    bs = [rng.choice(per_seed, len(per_seed)).mean() for _ in range(2000)]
    return float(np.quantile(bs, 0.95))


rows = []
for r, g in D.groupby("rule"):
    gn, gs = noise[noise.rule == r], sig[sig.rule == r]
    rows.append(dict(rule=r, n_tasks=len(g), FSR_noise=gn.FSR.mean(), FSR_up95=boot_upper(gn),
                     nosignal_rate_noise=gn.no_signal.mean(), FDP_signal=gs.FDP.mean(), F1_signal=gs.F1.mean(),
                     recall_signal=gs.recall.mean(), K_signal=gs.K.mean(), sec_median=g.seconds.median()))
S = pd.DataFrame(rows).set_index("rule")
S["H1"] = (S.FSR_noise <= 0.05) & (S.FSR_up95 <= 0.07)
S["H3"] = S.FDP_signal <= 0.10
cand = S[S.H1 & S.H3].sort_values("F1_signal", ascending=False)
choice = None
if len(cand):
    top = cand.iloc[0]
    near = cand[cand.F1_signal >= top.F1_signal - 0.01]
    choice = near.sec_median.idxmin()
fam = sig.pivot_table(index="rule", columns="family", values="F1")
famfdp = sig.pivot_table(index="rule", columns="family", values="FDP")
byp = sig.pivot_table(index="rule", columns="p", values="F1")
fsr_np = noise.pivot_table(index="rule", columns=["p", "n"], values="FSR")
with open(os.path.join(RES, "b1_summary.md"), "w") as f:
    f.write("# B1 özeti (ön kayıt §3 ölçütü)\n\n")
    f.write(S.round(4).to_markdown() + "\n\n")
    f.write(f"**Ölçüte göre seçilen kural:** {choice}\n\n")
    f.write("## F1, aile bazında\n\n" + fam.round(3).to_markdown() + "\n\n")
    f.write("## FDP, aile bazında\n\n" + famfdp.round(3).to_markdown() + "\n\n")
    f.write("## F1, p bazında\n\n" + byp.round(3).to_markdown() + "\n\n")
    f.write("## Saf gürültü FSR, (p, n) bazında\n\n" + fsr_np.round(4).to_markdown() + "\n")
print(S.round(4).to_string()); print("SECIM:", choice)
