"""Sentetik test seti özeti (ön kayıt §5): sıralama AUC'si ve seçim ölçütleri, yöntem × aile."""
import os, glob
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
D = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(RES, "b4_synth_test", "*.csv")))
_mc = os.path.join(RES, "b4_synth_test_relief_mc.csv")  # çok sınıflı ReliefF tamamlaması (kod hatası)
if os.path.exists(_mc):
    D = pd.concat([D, pd.read_csv(_mc)])
sig, noise = D[D.family != "noise"], D[D.family == "noise"]
auc = sig.pivot_table(index="method", columns="family", values="AUC")
f1 = sig.pivot_table(index="method", columns="family", values="F1")
fdp = sig.pivot_table(index="method", columns="family", values="FDP")
summ = pd.DataFrame({"AUC": sig.groupby("method").AUC.mean(), "F1": sig.groupby("method").F1.mean(),
                     "FDP": sig.groupby("method").FDP.mean(), "FSR_noise": noise.groupby("method").FSR.mean(),
                     "FSR_noise_worst": noise.groupby(["method", "p", "n", "seed"]).FSR.mean().groupby("method").max(),
                     "sec_median": D.groupby("method").seconds.median()})
with open(os.path.join(RES, "b4_synth_test_summary.md"), "w") as f:
    f.write(f"# Sentetik test seti özeti ({D[['family','p','n','seed']].drop_duplicates().shape[0]} görev)\n\n")
    for name, t in (("Özet", summ), ("Sıralama AUC", auc), ("Seçim F1", f1), ("FDP", fdp)):
        f.write(f"## {name}\n\n" + t.round(3).to_markdown() + "\n\n")
print(summ.round(3).to_string())
